import base64
import binascii
import contextvars
import hmac
import ipaddress
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
import zipfile
from functools import lru_cache
from io import BytesIO
from typing import Annotated, Any, Literal
from xml.etree import ElementTree

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_ollama import ChatOllama
from langgraph.config import get_config, get_stream_writer
from langgraph.graph import START, MessagesState, StateGraph
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import chat_storage

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://140.238.231.213:3010").rstrip(
    "/"
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "600"))
OLLAMA_API_TIMEOUT = float(os.getenv("OLLAMA_API_TIMEOUT", "10"))
CHAT_API_KEY = os.getenv("CHAT_API_KEY", "")
CHAT_PERSIST_HISTORY = os.getenv("CHAT_PERSIST_HISTORY", "true").lower() not in {
    "false",
    "0",
    "no",
}
CHAT_SAVE_REASONING = os.getenv("CHAT_SAVE_REASONING", "true").lower() not in {
    "false",
    "0",
    "no",
}
MAX_REQUEST_BYTES = 25 * 1024 * 1024
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(",")
    if origin.strip()
]

SYSTEM_PROMPT = chat_storage.DEFAULT_SYSTEM_PROMPT
logger = logging.getLogger("localmind")
_active_generations: dict[str, threading.Event] = {}
_generation_lock = threading.Lock()
_request_id_context: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id",
    default="-",
)
_metrics_lock = threading.Lock()
_request_metrics = {
    "request_count": 0,
    "client_errors": 0,
    "server_errors": 0,
    "duration_ms_total": 0.0,
}


@lru_cache(maxsize=128)
def get_chat_graph(
    model_name: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repeat_penalty: float = 1.1,
    num_ctx: int = 4096,
    system_prompt: str = SYSTEM_PROMPT,
):
    model = ChatOllama(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        num_ctx=num_ctx,
        timeout=OLLAMA_TIMEOUT,  # type: ignore[call-arg]
        reasoning=True,
    )

    def respond(state: MessagesState) -> dict[str, list[AnyMessage]]:
        prompt = [SystemMessage(content=system_prompt), *state["messages"]]
        writer = get_stream_writer()
        configurable = get_config().get("configurable") or {}
        generation_id = configurable.get("generation_id")
        with _generation_lock:
            cancel_event = (
                _active_generations.get(generation_id)
                if isinstance(generation_id, str)
                else None
            )
        response: AIMessageChunk | None = None

        if cancel_event and cancel_event.is_set():
            writer({"type": "cancelled"})
            return {"messages": []}

        for chunk in model.stream(prompt, reasoning=True):
            if cancel_event and cancel_event.is_set():
                break
            reasoning = chunk.additional_kwargs.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                writer({"type": "reasoning", "content": reasoning})

            answer = content_as_text(chunk.content)
            if answer:
                writer({"type": "answer", "content": answer})

            response = chunk if response is None else response + chunk

        if cancel_event and cancel_event.is_set():
            writer({"type": "cancelled"})
        if response is None:
            if cancel_event and cancel_event.is_set():
                return {"messages": []}
            raise RuntimeError("Ollama ended the stream without returning a response.")
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("respond", respond)
    workflow.add_edge(START, "respond")
    return workflow.compile()


app = FastAPI(title="Localmind Chat API", version="1.0.0")


class RequestSizeLimitMiddleware:
    def __init__(self, application: ASGIApp, max_bytes: int) -> None:
        self.application = application
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return

        request_headers = dict(scope["headers"])
        content_length = request_headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                response = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
                await response(scope, receive, send)
                return
            if declared_size < 0:
                response = JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
                await response(scope, receive, send)
                return
            if declared_size > self.max_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body exceeds the configured size limit."
                    },
                )
                await response(scope, receive, send)
                return

        received_bytes = 0
        request_too_large = False

        async def limited_receive() -> Message:
            nonlocal received_bytes, request_too_large
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_bytes:
                    request_too_large = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def limited_send(message: Message) -> None:
            if not request_too_large:
                await send(message)

        await self.application(scope, limited_receive, limited_send)
        if request_too_large:
            response = JSONResponse(
                status_code=413,
                content={"detail": "Request body exceeds the configured size limit."},
            )
            await response(scope, receive, send)


app.add_middleware(RequestSizeLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)


@app.middleware("http")
async def authenticate_api_key(request: Request, call_next) -> Response:
    server = request.scope.get("server")
    server_host = server[0] if server else None
    if not CHAT_API_KEY and server_host:
        try:
            is_local_bind = ipaddress.ip_address(server_host).is_loopback
        except ValueError:
            is_local_bind = server_host.lower() in {"localhost", "testserver"}
        if not is_local_bind:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": "Set CHAT_API_KEY before binding the API beyond localhost."
                },
            )
    if CHAT_API_KEY and request.url.path != "/health" and request.method != "OPTIONS":
        provided_key = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(
            provided_key.encode("utf-8"),
            CHAT_API_KEY.encode("utf-8"),
        ):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized."})
    return await call_next(request)


@app.middleware("http")
async def request_telemetry(request: Request, call_next) -> Response:
    request_id = uuid.uuid4().hex
    token = _request_id_context.set(request_id)
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration_ms = (time.perf_counter() - started) * 1000
        with _metrics_lock:
            _request_metrics["request_count"] += 1
            _request_metrics["duration_ms_total"] += duration_ms
            if 400 <= status_code < 500:
                _request_metrics["client_errors"] += 1
            elif status_code >= 500:
                _request_metrics["server_errors"] += 1
        route = request.scope.get("route")
        route_template = getattr(route, "path", "unmatched")
        logger.info(
            "request_complete request_id=%s method=%s route=%s status_code=%d duration_ms=%.2f",
            request_id,
            request.method,
            route_template,
            status_code,
            duration_ms,
        )
        _request_id_context.reset(token)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


@app.exception_handler(RequestValidationError)
async def invalid_request_handler(
    _request: Request,
    _error: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request payload is invalid or exceeds an allowed field limit."
        },
    )


@app.exception_handler(sqlite3.Error)
@app.exception_handler(RuntimeError)
async def history_storage_error_handler(
    _request: Request,
    error: sqlite3.Error | RuntimeError,
) -> JSONResponse:
    error_id = uuid.uuid4().hex
    logger.error(
        "History storage operation failed; error_id=%s error_type=%s",
        error_id,
        type(error).__name__,
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"History storage is unavailable. Reference error ID: {error_id}."
        },
    )


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MessageAttachment(StrictModel):
    filename: Annotated[str, Field(min_length=1, max_length=200)]
    content_type: Annotated[str, Field(min_length=1, max_length=100)]
    data: Annotated[str, Field(max_length=7_000_000)]
    extracted_text: Annotated[str, Field(max_length=200_000)] = ""


class ArchiveMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, Field(max_length=5_000_000)]
    reasoning: Annotated[str, Field(max_length=5_000_000)] = ""
    attachments: Annotated[list[MessageAttachment], Field(max_length=3)] = Field(
        default_factory=list
    )


class ArchiveConversation(StrictModel):
    thread_id: Annotated[str, Field(min_length=1, max_length=128)]
    title: Annotated[str, Field(min_length=1, max_length=512)]
    model: Annotated[str, Field(min_length=1, max_length=256)]
    updated_at: Annotated[str, Field(min_length=1, max_length=64)]
    pinned: bool = False
    archived: bool = False
    workspace: Annotated[str, Field(min_length=1, max_length=128)] = "Inbox"
    tags: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=64)]],
        Field(max_length=20),
    ] = Field(default_factory=list)
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.7
    top_p: Annotated[float, Field(gt=0, le=1)] = 0.9
    repeat_penalty: Annotated[float, Field(gt=0, le=2.5)] = 1.1
    num_ctx: Annotated[int, Field(ge=512, le=131_072)] = 4096
    system_prompt: Annotated[str, Field(min_length=1, max_length=8_000)] = SYSTEM_PROMPT
    context_strategy: Literal["full", "recent_turns", "token_budget"] = "recent_turns"
    context_limit: Annotated[int, Field(ge=1, le=100_000)] = 20
    messages: Annotated[list[ArchiveMessage], Field(min_length=1, max_length=10_000)]


class HistoryArchive(StrictModel):
    format: Literal["localmind-chat-history"]
    version: Literal[1]
    conversations: Annotated[list[ArchiveConversation], Field(max_length=10_000)]


class HistoryImportRequest(StrictModel):
    archive: HistoryArchive
    mode: Literal["merge", "replace"] = "merge"


class ConversationUpdate(StrictModel):
    title: Annotated[str | None, Field(min_length=1, max_length=512)] = None
    pinned: bool | None = None
    archived: bool | None = None
    workspace: Annotated[str | None, Field(min_length=1, max_length=128)] = None
    tags: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=64)]] | None,
        Field(max_length=20),
    ] = None
    model: Annotated[str | None, Field(min_length=1, max_length=256)] = None
    temperature: Annotated[float | None, Field(ge=0, le=2)] = None
    top_p: Annotated[float | None, Field(gt=0, le=1)] = None
    repeat_penalty: Annotated[float | None, Field(gt=0, le=2.5)] = None
    num_ctx: Annotated[int | None, Field(ge=512, le=131_072)] = None
    system_prompt: Annotated[str | None, Field(min_length=1, max_length=8_000)] = None
    context_strategy: Literal["full", "recent_turns", "token_budget"] | None = None
    context_limit: Annotated[int | None, Field(ge=1, le=100_000)] = None


class ContextMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, Field(max_length=5_000_000)]
    attachments: Annotated[list[MessageAttachment], Field(max_length=3)] = Field(
        default_factory=list
    )


class ChatRequest(BaseModel):
    thread_id: Annotated[str, Field(min_length=1, max_length=128)]
    message: Annotated[str, Field(min_length=1, max_length=20_000)]
    model: Annotated[str | None, Field(min_length=1, max_length=256)] = None
    save_reasoning: bool | None = None
    history: Annotated[list[ContextMessage], Field(max_length=10_000)] = Field(
        default_factory=list
    )
    mode: Literal["normal", "retry", "edit"] = "normal"
    generation_id: Annotated[str | None, Field(min_length=1, max_length=128)] = None
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.7
    top_p: Annotated[float, Field(gt=0, le=1)] = 0.9
    repeat_penalty: Annotated[float, Field(gt=0, le=2.5)] = 1.1
    num_ctx: Annotated[int, Field(ge=512, le=131_072)] = 4096
    system_prompt: Annotated[str, Field(min_length=1, max_length=8_000)] = SYSTEM_PROMPT
    context_strategy: Literal["full", "recent_turns", "token_budget"] = "recent_turns"
    context_limit: Annotated[int, Field(ge=1, le=100_000)] = 20
    workspace: Annotated[str, Field(min_length=1, max_length=128)] = "Inbox"
    tags: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=64)]],
        Field(max_length=20),
    ] = Field(default_factory=list)
    attachments: Annotated[
        list[MessageAttachment] | None,
        Field(max_length=3),
    ] = None


class ChatComparisonRequest(StrictModel):
    message: Annotated[str, Field(min_length=1, max_length=20_000)]
    models: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=256)]],
        Field(min_length=2, max_length=3),
    ]
    history: Annotated[list[ContextMessage], Field(max_length=10_000)] = Field(
        default_factory=list
    )
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.7
    top_p: Annotated[float, Field(gt=0, le=1)] = 0.9
    repeat_penalty: Annotated[float, Field(gt=0, le=2.5)] = 1.1
    num_ctx: Annotated[int, Field(ge=512, le=131_072)] = 4096
    system_prompt: Annotated[str, Field(min_length=1, max_length=8_000)] = SYSTEM_PROMPT
    context_strategy: Literal["full", "recent_turns", "token_budget"] = "recent_turns"
    context_limit: Annotated[int, Field(ge=1, le=100_000)] = 20


def trim_context(
    messages: list[AnyMessage],
    strategy: Literal["full", "recent_turns", "token_budget"],
    limit: int,
) -> list[AnyMessage]:
    if strategy == "full":
        return messages
    if strategy == "recent_turns":
        return messages[-limit * 2 :]

    selected: list[AnyMessage] = []
    tokens_used = 0
    for message in reversed(messages):
        estimated_tokens = max(1, len(content_as_text(message.content)) // 4)
        if selected and tokens_used + estimated_tokens > limit:
            break
        selected.append(message)
        tokens_used += estimated_tokens
    return list(reversed(selected))


class ChatResponse(BaseModel):
    thread_id: str
    response: str
    reasoning: str = ""
    model: str


def content_as_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return ""


MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024
MAX_ATTACHMENT_TOTAL_BYTES = 12 * 1024 * 1024
MAX_EXTRACTED_DOCUMENT_CHARS = 200_000


def prepare_attachments(
    attachments: list[MessageAttachment],
) -> list[dict[str, str]]:
    if len(attachments) > 3:
        raise HTTPException(status_code=413, detail="Attach no more than three files.")

    total_bytes = 0
    prepared = []
    for attachment in attachments:
        filename = attachment.filename.strip()
        if (
            not filename
            or len(filename) > 200
            or "/" in filename
            or "\\" in filename
            or any(ord(character) < 32 for character in filename)
        ):
            raise HTTPException(
                status_code=422, detail="An attachment has an invalid filename."
            )
        try:
            content = base64.b64decode(attachment.data, validate=True)
        except (ValueError, binascii.Error) as error:
            raise HTTPException(
                status_code=422, detail="An attachment is not valid base64."
            ) from error
        total_bytes += len(content)
        if (
            len(content) > MAX_ATTACHMENT_BYTES
            or total_bytes > MAX_ATTACHMENT_TOTAL_BYTES
        ):
            raise HTTPException(
                status_code=413,
                detail="Each file must be at most 5 MiB; combined attachments must be at most 12 MiB.",
            )

        suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        content_type = ""
        extracted_text = ""
        if suffix in {"png", "jpg", "jpeg", "webp"}:
            signatures = {
                "png": content.startswith(b"\x89PNG\r\n\x1a\n"),
                "jpg": content.startswith(b"\xff\xd8\xff"),
                "jpeg": content.startswith(b"\xff\xd8\xff"),
                "webp": content.startswith(b"RIFF") and content[8:12] == b"WEBP",
            }
            if not signatures[suffix]:
                raise HTTPException(
                    status_code=422, detail="Image data does not match its file type."
                )
            content_type = {
                "png": "image/png",
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "webp": "image/webp",
            }[suffix]
        elif suffix == "pdf":
            if not content.startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=422, detail="PDF data does not match its file type."
                )
            try:
                reader = PdfReader(BytesIO(content), strict=False)
                if len(reader.pages) > 200:
                    raise HTTPException(
                        status_code=413, detail="PDFs are limited to 200 pages."
                    )
                extracted_text = "\n\n".join(
                    f"[Page {index}]\n{page.extract_text() or ''}"
                    for index, page in enumerate(reader.pages, start=1)
                )
            except HTTPException:
                raise
            except Exception as error:
                raise HTTPException(
                    status_code=422, detail="Could not read the attached PDF."
                ) from error
            content_type = "application/pdf"
        elif suffix in {"txt", "md"}:
            try:
                extracted_text = content.decode("utf-8")
            except UnicodeDecodeError as error:
                raise HTTPException(
                    status_code=422,
                    detail="Text and Markdown files must use UTF-8 encoding.",
                ) from error
            content_type = "text/markdown" if suffix == "md" else "text/plain"
        elif suffix == "docx":
            try:
                with zipfile.ZipFile(BytesIO(content)) as document:
                    if document.getinfo("word/document.xml").file_size > 1_000_000:
                        raise HTTPException(
                            status_code=413,
                            detail="DOCX document text exceeds the extraction limit.",
                        )
                    document_xml = document.read("word/document.xml")
                root = ElementTree.fromstring(document_xml)
                paragraphs = [
                    "".join(node.text or "" for node in paragraph.iter())
                    for paragraph in root.iter(
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
                    )
                ]
                extracted_text = "\n\n".join(paragraphs)
            except (KeyError, ValueError, OSError, zipfile.BadZipFile) as error:
                raise HTTPException(
                    status_code=422, detail="Could not read the attached DOCX."
                ) from error
            content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        else:
            raise HTTPException(
                status_code=422,
                detail="Supported files: PNG, JPEG, WEBP, TXT, Markdown, PDF, and DOCX.",
            )

        if len(extracted_text) > MAX_EXTRACTED_DOCUMENT_CHARS:
            raise HTTPException(
                status_code=413,
                detail="Extracted document text is limited to 200,000 characters per file.",
            )
        if suffix in {"txt", "md", "pdf", "docx"} and not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text was found; scanned PDFs require OCR and are unsupported.",
            )
        prepared.append(
            {
                "filename": filename,
                "content_type": content_type,
                "data": attachment.data,
                "extracted_text": extracted_text,
            }
        )
    return prepared


def human_message(
    content: str,
    attachments: list[dict[str, str]] | None = None,
) -> HumanMessage:
    blocks: list[str | dict[Any, Any]] = [{"type": "text", "text": content}]
    for attachment in attachments or []:
        if attachment["content_type"].startswith("image/"):
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": (
                        f"data:{attachment['content_type']};base64,{attachment['data']}"
                    ),
                }
            )
    if len(blocks) == 1:
        return HumanMessage(content=content)
    return HumanMessage(content=blocks)


def document_context(
    question: str,
    attachments: list[dict[str, str]],
) -> str:
    query_words = set(re.findall(r"[a-zA-Z0-9]{3,}", question.casefold()))
    excerpts = []
    for attachment in attachments:
        text = attachment.get("extracted_text", "")
        if not text:
            continue
        page_matches = list(
            re.finditer(r"\[Page (\d+)\]\s*(.*?)(?=\[Page \d+\]|\Z)", text, re.S)
        )
        if page_matches:
            chunks = [
                (int(match.group(1)), match.group(2).strip())
                for match in page_matches
                if match.group(2).strip()
            ]
        else:
            chunks = list(
                enumerate(
                    (
                        chunk.strip()
                        for chunk in re.split(r"\n\s*\n", text)
                        if chunk.strip()
                    ),
                    start=1,
                )
            )
        ranked = sorted(
            chunks,
            key=lambda item: sum(
                word in set(re.findall(r"[a-zA-Z0-9]{3,}", item[1].casefold()))
                for word in query_words
            ),
            reverse=True,
        )
        for section, chunk in ranked[:3]:
            citation = (
                f"{attachment['filename']}, Page {section}"
                if page_matches
                else (f"{attachment['filename']}, Section {section}")
            )
            excerpts.append(f"[{citation}]\n{chunk[:2000]}")
    if not excerpts:
        return ""
    return (
        "\n\nUse these excerpts from the user's local documents. Cite claims with "
        "the exact bracketed source label; do not invent citations.\n\n"
        + "\n\n".join(excerpts)
    )


def ensure_vision_model(
    model_name: str,
    attachments: list[dict[str, str]],
) -> None:
    if not any(item["content_type"].startswith("image/") for item in attachments):
        return
    try:
        response = httpx.post(
            f"{OLLAMA_BASE_URL}/api/show",
            json={"model": model_name},
            timeout=OLLAMA_API_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(
            status_code=502,
            detail="Could not verify image support for the selected Ollama model.",
        ) from error
    capabilities = payload.get("capabilities", []) if isinstance(payload, dict) else []
    if not isinstance(capabilities, list) or "vision" not in capabilities:
        raise HTTPException(
            status_code=422,
            detail="The selected Ollama model does not support image attachments.",
        )


def messages_for_thread(thread_id: str) -> list[AnyMessage]:
    if not CHAT_PERSIST_HISTORY:
        return []
    conversation = chat_storage.load_conversation(thread_id)
    if conversation is None:
        return []
    messages: list[AnyMessage] = []
    recent_attachment_positions = set()
    attachment_count = 0
    for index in range(len(conversation["messages"]) - 1, -1, -1):
        message = conversation["messages"][index]
        if message["role"] == "user" and message.get("attachments"):
            recent_attachment_positions.add(index)
            attachment_count += len(message["attachments"])
            if attachment_count >= 10:
                break
    for index, message in enumerate(conversation["messages"]):
        if message["role"] == "user":
            attachments = prepare_attachments(
                [
                    MessageAttachment.model_validate(item)
                    for item in (
                        message.get("attachments", [])
                        if index in recent_attachment_positions
                        else []
                    )
                ]
            )
            messages.append(human_message(message["content"], attachments))
        else:
            messages.append(AIMessage(content=message["content"]))
    return messages


def messages_for_request(request: ChatRequest) -> list[AnyMessage]:
    if CHAT_PERSIST_HISTORY:
        messages = messages_for_thread(request.thread_id)
    else:
        messages = [
            human_message(
                message.content,
                prepare_attachments(message.attachments),
            )
            if message.role == "user"
            else AIMessage(content=message.content)
            for message in request.history
        ]

    if request.mode == "retry":
        if not messages or messages[-1].type != "ai":
            raise HTTPException(
                status_code=409,
                detail="No completed response is available to retry.",
            )
        messages = messages[:-1]
        if not messages or messages[-1].type != "human":
            raise HTTPException(
                status_code=409, detail="No user message is available to retry."
            )
    elif request.mode == "edit":
        if messages and messages[-1].type == "ai":
            messages = messages[:-1]
        if not messages or messages[-1].type != "human":
            raise HTTPException(
                status_code=409, detail="No user message is available to edit."
            )
        messages = messages[:-1]
    return trim_context(messages, request.context_strategy, request.context_limit)


def attachments_for_request(
    request: ChatRequest,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    historical_messages = []
    if CHAT_PERSIST_HISTORY:
        conversation = chat_storage.load_conversation(request.thread_id)
        if conversation:
            historical_messages = conversation["messages"]
    else:
        historical_messages = [
            {
                "role": message.role,
                "attachments": [
                    attachment.model_dump() for attachment in message.attachments
                ],
            }
            for message in request.history
        ]

    current_attachments = prepare_attachments(request.attachments or [])
    if request.mode == "edit":
        last_user_index = next(
            (
                index
                for index in range(len(historical_messages) - 1, -1, -1)
                if historical_messages[index]["role"] == "user"
            ),
            None,
        )
        if last_user_index is not None:
            last_user_attachments = historical_messages[last_user_index].get(
                "attachments",
                [],
            )
            if request.attachments is None:
                current_attachments = prepare_attachments(
                    [
                        MessageAttachment.model_validate(item)
                        for item in last_user_attachments
                    ]
                )
            historical_messages = [
                message
                for index, message in enumerate(historical_messages)
                if index != last_user_index
            ]
    historical_raw_attachments = [
        attachment
        for message in historical_messages
        for attachment in message.get("attachments", [])
    ][-10:]
    historical_attachments = prepare_attachments(
        [
            MessageAttachment.model_validate(attachment)
            for attachment in historical_raw_attachments
        ]
    )
    return (
        current_attachments,
        historical_attachments,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.get("/ready")
async def ready(
    model: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
) -> dict[str, str]:
    model_name = model or OLLAMA_MODEL
    try:
        async with httpx.AsyncClient(timeout=OLLAMA_API_TIMEOUT) as client:
            tags_response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            tags_response.raise_for_status()
            tags_payload = tags_response.json()
            model_names = {
                entry.get("name")
                for entry in tags_payload.get("models", [])
                if isinstance(entry, dict) and isinstance(entry.get("name"), str)
            }
            if model_name not in model_names:
                raise HTTPException(
                    status_code=503,
                    detail="The selected model is not available on the Ollama server.",
                )
            show_response = await client.post(
                f"{OLLAMA_BASE_URL}/api/show",
                json={"model": model_name},
            )
            show_response.raise_for_status()
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise HTTPException(
            status_code=503,
            detail="The Ollama server is not ready.",
        ) from error
    return {"status": "ready", "ollama": "ready", "model": model_name}


@app.get("/metrics")
def metrics() -> dict[str, int | float]:
    with _metrics_lock:
        values = dict(_request_metrics)
    count = values["request_count"]
    return {
        **values,
        "duration_ms_average": (
            round(values["duration_ms_total"] / count, 2) if count else 0.0
        ),
        "chat_storage_bytes": chat_storage.storage_size_bytes(),
    }


@app.get("/settings")
def settings() -> dict[str, bool | int]:
    return {
        "history_enabled": CHAT_PERSIST_HISTORY,
        "reasoning_save_allowed": CHAT_SAVE_REASONING,
        "max_request_bytes": MAX_REQUEST_BYTES,
        "max_attachments_per_message": 3,
        "max_attachment_bytes": MAX_ATTACHMENT_BYTES,
        "max_attachment_total_bytes": MAX_ATTACHMENT_TOTAL_BYTES,
    }


def require_history_enabled() -> None:
    if not CHAT_PERSIST_HISTORY:
        raise HTTPException(
            status_code=409,
            detail="Chat history persistence is disabled by server configuration.",
        )


@app.get("/conversations")
def conversations(
    q: Annotated[str, Query(max_length=200)] = "",
    archived: bool = False,
    sort: Literal["recent", "oldest", "title"] = "recent",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
    workspace: Annotated[str | None, Query(max_length=128)] = None,
    tag: Annotated[str | None, Query(max_length=64)] = None,
) -> dict[str, object]:
    require_history_enabled()
    items, total = chat_storage.list_conversations(
        q,
        archived,
        sort,
        limit,
        offset,
        workspace,
        tag,
    )
    return {"conversations": items, "total": total}


@app.get("/workspaces")
def workspaces() -> dict[str, list[str]]:
    require_history_enabled()
    return {"workspaces": chat_storage.list_workspaces()}


@app.get("/tags")
def tags() -> dict[str, list[str]]:
    require_history_enabled()
    return {"tags": chat_storage.list_tags()}


@app.get("/conversations/{thread_id}")
def conversation(thread_id: str) -> dict[str, object]:
    require_history_enabled()
    saved_conversation = chat_storage.load_conversation(
        thread_id,
        include_attachment_data=False,
    )
    if saved_conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return saved_conversation


@app.get("/conversations/{thread_id}/export")
def export_conversation(
    thread_id: str,
    format: Literal["json", "markdown", "txt"] = "markdown",
) -> Response:
    require_history_enabled()
    saved_conversation = chat_storage.load_conversation(thread_id)
    if saved_conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", thread_id)[:128] or "conversation"
    if format == "json":
        content = json.dumps(saved_conversation, ensure_ascii=False, indent=2)
        media_type = "application/json; charset=utf-8"
        extension = "json"
    else:
        markdown = format == "markdown"
        lines = [
            f"# {saved_conversation['title']}"
            if markdown
            else saved_conversation["title"],
            f"Workspace: {saved_conversation['workspace']}",
            f"Model: {saved_conversation['model']}",
            f"Updated: {saved_conversation['updated_at']}",
            "",
        ]
        for message in saved_conversation["messages"]:
            label = "You" if message["role"] == "user" else "Assistant"
            lines.extend(
                [
                    f"## {label}" if markdown else f"{label}:",
                    message["content"],
                ]
            )
            if message.get("attachments"):
                files = ", ".join(
                    attachment["filename"] for attachment in message["attachments"]
                )
                lines.append(f"Attachments: {files}")
            lines.append("")
        content = "\n".join(lines)
        media_type = (
            "text/markdown; charset=utf-8" if markdown else "text/plain; charset=utf-8"
        )
        extension = "md" if markdown else "txt"
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}.{extension}"'
        },
    )


@app.patch("/conversations/{thread_id}")
def update_conversation(thread_id: str, request: ConversationUpdate) -> dict[str, str]:
    require_history_enabled()
    updates = {
        key: value
        for key, value in request.model_dump(exclude_unset=True).items()
        if value is not None
    }
    if not updates:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one conversation update.",
        )
    try:
        updated = chat_storage.update_conversation(thread_id, **updates)
    except ValueError as error:
        raise HTTPException(
            status_code=422, detail="Invalid conversation update."
        ) from error
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "updated"}


def request_generation_settings(request: ChatRequest) -> dict[str, object]:
    return {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "repeat_penalty": request.repeat_penalty,
        "num_ctx": request.num_ctx,
        "system_prompt": request.system_prompt,
        "context_strategy": request.context_strategy,
        "context_limit": request.context_limit,
        "workspace": request.workspace,
        "tags": request.tags,
    }


@app.delete("/conversations/{thread_id}")
def remove_conversation(thread_id: str) -> dict[str, str]:
    require_history_enabled()
    if not chat_storage.delete_conversation(thread_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"status": "deleted"}


@app.delete("/conversations")
def remove_all_conversations() -> dict[str, int]:
    require_history_enabled()
    return {"deleted": chat_storage.clear_history()}


@app.get("/history/export")
def export_history() -> JSONResponse:
    require_history_enabled()
    try:
        archive = chat_storage.export_history()
    except (OSError, RuntimeError) as error:
        logger.error("History export failed; error_type=%s", type(error).__name__)
        raise HTTPException(
            status_code=500, detail="Could not export chat history."
        ) from error
    return JSONResponse(
        content=archive,
        headers={
            "Content-Disposition": 'attachment; filename="localmind-chat-history.json"'
        },
    )


@app.post("/history/import")
def import_history(request: HistoryImportRequest) -> dict[str, int]:
    require_history_enabled()
    try:
        conversations = [
            item.model_dump() if hasattr(item, "model_dump") else item.dict()
            for item in request.archive.conversations
        ]
        return chat_storage.import_history(conversations, request.mode)
    except (OSError, RuntimeError, ValueError) as error:
        logger.error("History import failed; error_type=%s", type(error).__name__)
        raise HTTPException(
            status_code=400,
            detail="Could not import this chat-history backup.",
        ) from error
    except sqlite3.Error as error:
        error_id = uuid.uuid4().hex
        logger.error(
            "History import failed; error_id=%s error_type=%s",
            error_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Could not import chat history. Reference error ID: {error_id}.",
        ) from error


@app.get("/models")
async def list_models() -> dict[str, object]:
    try:
        async with httpx.AsyncClient(timeout=OLLAMA_API_TIMEOUT) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        logger.error("Ollama model list failed; error_type=%s", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="Could not load models from the configured Ollama server.",
        ) from error

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502, detail="Ollama returned an invalid model list."
        )
    models = payload.get("models")
    if not isinstance(models, list):
        raise HTTPException(
            status_code=502, detail="Ollama returned an invalid model list."
        )
    model_entries = [
        item
        for item in models
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    return {
        "models": [item["name"] for item in model_entries],
        "details": [
            {
                "name": item["name"],
                "size_bytes": item.get("size")
                if isinstance(item.get("size"), int)
                else None,
                "parameter_size": item.get("details", {}).get("parameter_size")
                if isinstance(item.get("details"), dict)
                else None,
                "quantization_level": item.get("details", {}).get("quantization_level")
                if isinstance(item.get("details"), dict)
                else None,
            }
            for item in model_entries
        ],
    }


@app.post("/chat/compare")
def compare_models(request: ChatComparisonRequest) -> dict[str, list[dict[str, str]]]:
    if len(set(request.models)) != len(request.models):
        raise HTTPException(
            status_code=422, detail="Choose distinct models to compare."
        )
    messages = trim_context(
        [
            HumanMessage(content=item.content)
            if item.role == "user"
            else AIMessage(content=item.content)
            for item in request.history
        ],
        request.context_strategy,
        request.context_limit,
    )
    prompt = [
        SystemMessage(content=request.system_prompt),
        *messages,
        HumanMessage(content=request.message),
    ]
    results = []
    for model_name in request.models:
        try:
            model = ChatOllama(
                model=model_name,
                base_url=OLLAMA_BASE_URL,
                temperature=request.temperature,
                top_p=request.top_p,
                repeat_penalty=request.repeat_penalty,
                num_ctx=request.num_ctx,
                timeout=OLLAMA_TIMEOUT,  # type: ignore[call-arg]
                reasoning=True,
            )
            response = model.invoke(prompt)
            content = content_as_text(response.content)
            if not content:
                results.append(
                    {"model": model_name, "error": "Model returned an empty response."}
                )
                continue
            reasoning = response.additional_kwargs.get("reasoning_content", "")
            results.append(
                {
                    "model": model_name,
                    "response": content,
                    "reasoning": reasoning if isinstance(reasoning, str) else "",
                }
            )
        except Exception as error:
            error_id = uuid.uuid4().hex
            logger.error(
                "Model comparison failed; error_id=%s model=%s error_type=%s",
                error_id,
                model_name,
                type(error).__name__,
            )
            results.append(
                {
                    "model": model_name,
                    "error": f"Model request failed. Reference error ID: {error_id}.",
                }
            )
    return {"results": results}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    model_name = request.model or OLLAMA_MODEL
    try:
        new_attachments, historical_attachments = attachments_for_request(request)
        ensure_vision_model(
            model_name,
            [*new_attachments, *historical_attachments],
        )
        source_context = document_context(
            request.message,
            [*historical_attachments, *new_attachments],
        )
        result = get_chat_graph(
            model_name,
            request.temperature,
            request.top_p,
            request.repeat_penalty,
            request.num_ctx,
            request.system_prompt,
        ).invoke(
            {
                "messages": [
                    *messages_for_request(request),
                    human_message(
                        request.message + source_context,
                        new_attachments,
                    ),
                ]
            }
        )
        message = result["messages"][-1]
        response = content_as_text(message.content)
        reasoning = message.additional_kwargs.get("reasoning_content", "")
    except HTTPException:
        raise
    except Exception as error:
        error_id = uuid.uuid4().hex
        logger.error(
            "Chat request failed; error_id=%s error_type=%s",
            error_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail=f"Chat request failed. Reference error ID: {error_id}.",
        ) from error

    if not response:
        raise HTTPException(
            status_code=502, detail="Ollama returned an empty response."
        )
    reasoning_text = reasoning if isinstance(reasoning, str) else ""
    reasoning_to_save = (
        reasoning_text
        if CHAT_SAVE_REASONING and request.save_reasoning is not False
        else ""
    )
    try:
        if CHAT_PERSIST_HISTORY:
            chat_storage.save_turn(
                request.thread_id,
                request.message,
                response,
                reasoning_to_save,
                model_name,
                generation_id=request.generation_id,
                generation_settings=request_generation_settings(request),
                attachments=(
                    new_attachments if request.attachments is not None else None
                ),
            )
    except (OSError, RuntimeError, sqlite3.Error) as error:
        error_id = uuid.uuid4().hex
        logger.error(
            "Chat history save failed; error_id=%s error_type=%s",
            error_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Could not save chat history. Reference error ID: {error_id}.",
        ) from error
    return ChatResponse(
        thread_id=request.thread_id,
        response=response,
        reasoning=reasoning_text,
        model=model_name,
    )


@app.post("/chat/stream")
def stream_chat(request: ChatRequest) -> StreamingResponse:
    model_name = request.model or OLLAMA_MODEL
    new_attachments, historical_attachments = attachments_for_request(request)
    ensure_vision_model(
        model_name,
        [*new_attachments, *historical_attachments],
    )
    generation_id = request.generation_id or uuid.uuid4().hex
    with _generation_lock:
        if generation_id in _active_generations:
            raise HTTPException(
                status_code=409, detail="Generation ID is already active."
            )
        cancel_event = threading.Event()
        _active_generations[generation_id] = cancel_event

    def generate_events():
        try:
            reasoning = ""
            answer = ""
            if CHAT_PERSIST_HISTORY:
                completed_generation = chat_storage.load_generation(
                    request.thread_id,
                    generation_id,
                )
                if completed_generation:
                    if completed_generation["reasoning"]:
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "type": "reasoning",
                                    "content": completed_generation["reasoning"],
                                },
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        )
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "type": "answer",
                                "content": completed_generation["content"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n\n"
                    )
                    yield 'data: {"type":"done"}\n\n'
                    return
            graph = get_chat_graph(
                model_name,
                request.temperature,
                request.top_p,
                request.repeat_penalty,
                request.num_ctx,
                request.system_prompt,
            )
            messages = messages_for_request(request)
            source_context = document_context(
                request.message,
                [*historical_attachments, *new_attachments],
            )
            if request.mode != "retry":
                messages.append(
                    human_message(
                        request.message + source_context,
                        new_attachments if request.attachments is not None else None,
                    )
                )
            elif source_context and messages:
                messages.insert(-1, SystemMessage(content=source_context))
            for event in graph.stream(
                {"messages": messages},
                config={"configurable": {"generation_id": generation_id}},
                stream_mode="custom",
            ):
                if event.get("type") == "reasoning":
                    reasoning += event.get("content", "")
                elif event.get("type") == "answer":
                    answer += event.get("content", "")
                elif event.get("type") == "cancelled":
                    yield f"data: {json.dumps(event)}\n\n"
                    return
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if cancel_event.is_set():
                yield 'data: {"type":"cancelled"}\n\n'
                return
            if not answer:
                raise RuntimeError("Ollama returned an empty response.")
            if CHAT_PERSIST_HISTORY:
                reasoning_to_save = (
                    reasoning
                    if CHAT_SAVE_REASONING and request.save_reasoning is not False
                    else ""
                )
                chat_storage.save_turn(
                    request.thread_id,
                    request.message,
                    answer,
                    reasoning_to_save,
                    model_name,
                    request.mode,
                    generation_id,
                    request_generation_settings(request),
                    new_attachments,
                )
            yield 'data: {"type":"done"}\n\n'
        except Exception as error:
            error_id = uuid.uuid4().hex
            logger.error(
                "Chat stream failed; error_id=%s error_type=%s",
                error_id,
                type(error).__name__,
            )
            event = {
                "type": "error",
                "message": f"Chat request failed. Reference error ID: {error_id}.",
            }
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            with _generation_lock:
                _active_generations.pop(generation_id, None)

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat/generations/{generation_id}/stop")
def stop_generation(generation_id: str) -> dict[str, str]:
    with _generation_lock:
        cancel_event = _active_generations.get(generation_id)
        if cancel_event is None:
            raise HTTPException(
                status_code=404, detail="Generation is no longer active."
            )
        cancel_event.set()
    return {"status": "stopping"}
