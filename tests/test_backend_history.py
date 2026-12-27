import asyncio
import base64
import io
import sqlite3
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from starlette.requests import Request

import backend
import chat_storage


class BackendHistoryTests(unittest.TestCase):
    def test_request_ids_metrics_and_model_readiness_are_privacy_safe(self) -> None:
        class StubResponse:
            def __init__(self, payload=None) -> None:
                self.payload = payload

            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict:
                return self.payload or {}

        class StubClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args) -> None:
                pass

            async def get(self, _url: str):
                return StubResponse({"models": [{"name": "ready-model"}]})

            async def post(self, _url: str, json: dict):
                assert json == {"model": "ready-model"}
                return StubResponse()

        with (
            patch.object(
                backend.httpx,
                "AsyncClient",
                return_value=StubClient(),
            ),
            TestClient(backend.app) as client,
        ):
            health = client.get("/health")
            ready = client.get("/ready", params={"model": "ready-model"})
            metrics = client.get("/metrics")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(len(health.headers["X-Request-ID"]), 32)
        self.assertEqual(ready.json()["status"], "ready")
        self.assertGreaterEqual(metrics.json()["request_count"], 3)
        self.assertIn("duration_ms_average", metrics.json())
        self.assertIn("chat_storage_bytes", metrics.json())

    def test_document_extraction_and_citations_stay_local(self) -> None:
        attachment = backend.MessageAttachment(
            filename="notes.md",
            content_type="text/plain",
            data=base64.b64encode(
                b"Apples contain fiber.\n\nOranges contain vitamin C."
            ).decode("ascii"),
        )
        prepared = backend.prepare_attachments([attachment])
        context = backend.document_context("What do apples contain?", prepared)

        self.assertIn("Apples contain fiber", prepared[0]["extracted_text"])
        self.assertIn("[notes.md, Section 1]", context)
        self.assertIn("Apples contain fiber", context)

        document_bytes = io.BytesIO()
        with zipfile.ZipFile(document_bytes, "w") as document:
            document.writestr(
                "word/document.xml",
                (
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                    'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
                    "Local DOCX content</w:t></w:r></w:p></w:body></w:document>"
                ),
            )
        docx = backend.MessageAttachment(
            filename="notes.docx",
            content_type="application/octet-stream",
            data=base64.b64encode(document_bytes.getvalue()).decode("ascii"),
        )
        self.assertIn(
            "Local DOCX content",
            backend.prepare_attachments([docx])[0]["extracted_text"],
        )

    def test_images_are_multimodal_and_require_vision_capability(self) -> None:
        image = backend.prepare_attachments(
            [
                backend.MessageAttachment(
                    filename="sample.png",
                    content_type="image/png",
                    data=base64.b64encode(b"\x89PNG\r\n\x1a\nimage-data").decode(
                        "ascii"
                    ),
                )
            ]
        )

        class VisionResponse:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict:
                return {"capabilities": ["completion", "vision"]}

        with patch.object(backend.httpx, "post", return_value=VisionResponse()):
            backend.ensure_vision_model("vision-model", image)
        message = backend.human_message("Describe this image.", image)

        self.assertEqual(message.content[0]["type"], "text")
        self.assertEqual(message.content[1]["type"], "image_url")
        self.assertIn("data:image/png;base64,", message.content[1]["image_url"])

    def test_attachment_turn_persists_private_file_and_exports_by_format(self) -> None:
        class StubGraph:
            def __init__(self) -> None:
                self.input_messages = []

            def stream(self, payload: dict, stream_mode: str, config: dict):
                self.input_messages = payload["messages"]
                yield {"type": "answer", "content": "See [notes.md, Section 1]."}

        graph = StubGraph()
        attachment = {
            "filename": "notes.md",
            "content_type": "text/markdown",
            "data": base64.b64encode(b"Local research text.").decode("ascii"),
            "extracted_text": "",
        }
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "get_chat_graph", return_value=graph),
                TestClient(backend.app) as client,
            ):
                response = client.post(
                    "/chat/stream",
                    json={
                        "thread_id": "attachment-chat",
                        "message": "Summarize the file",
                        "workspace": "Research",
                        "tags": ["local", "notes"],
                        "attachments": [attachment],
                    },
                )
                saved = client.get("/conversations/attachment-chat").json()
                markdown = client.get(
                    "/conversations/attachment-chat/export",
                    params={"format": "markdown"},
                )
                json_export = client.get(
                    "/conversations/attachment-chat/export",
                    params={"format": "json"},
                ).json()
                plain_text = client.get(
                    "/conversations/attachment-chat/export",
                    params={"format": "txt"},
                )

        self.assertIn('"type":"done"', response.text)
        self.assertIn("Local research text", graph.input_messages[-1].content)
        self.assertEqual(saved["workspace"], "Research")
        self.assertEqual(saved["tags"], ["local", "notes"])
        self.assertEqual(
            saved["messages"][0]["attachments"],
            [{"filename": "notes.md", "content_type": "text/markdown"}],
        )
        self.assertIn("Attachments: notes.md", markdown.text)
        self.assertIn("You:", plain_text.text)
        self.assertEqual(
            json_export["messages"][0]["attachments"][0]["data"],
            attachment["data"],
        )

    def test_model_catalog_includes_model_metadata(self) -> None:
        class StubResponse:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict:
                return {
                    "models": [
                        {
                            "name": "test-model",
                            "size": 1_500_000_000,
                            "details": {
                                "parameter_size": "2B",
                                "quantization_level": "Q4_K_M",
                            },
                        }
                    ]
                }

        class StubClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args) -> None:
                pass

            async def get(self, _url: str):
                return StubResponse()

        with patch.object(
            backend.httpx,
            "AsyncClient",
            return_value=StubClient(),
        ):
            result = asyncio.run(backend.list_models())

        self.assertEqual(result["models"], ["test-model"])
        self.assertEqual(
            result["details"],
            [
                {
                    "name": "test-model",
                    "size_bytes": 1_500_000_000,
                    "parameter_size": "2B",
                    "quantization_level": "Q4_K_M",
                }
            ],
        )

    def test_model_comparison_uses_selected_generation_and_context_settings(
        self,
    ) -> None:
        calls = []

        class StubModel:
            def __init__(self, **options) -> None:
                calls.append({"options": options})

            def invoke(self, prompt):
                calls[-1]["prompt"] = prompt
                return AIMessage(content="comparison answer")

        request = backend.ChatComparisonRequest(
            message="Compare this",
            models=["first", "second"],
            history=[
                backend.ContextMessage(role="user", content="Old question"),
                backend.ContextMessage(role="assistant", content="Old answer"),
                backend.ContextMessage(role="user", content="Recent question"),
            ],
            temperature=0.4,
            top_p=0.8,
            repeat_penalty=1.2,
            num_ctx=8192,
            system_prompt="Test system prompt",
            context_strategy="recent_turns",
            context_limit=1,
        )
        with patch.object(backend, "ChatOllama", StubModel):
            result = backend.compare_models(request)

        self.assertEqual(
            [item["model"] for item in result["results"]], ["first", "second"]
        )
        self.assertEqual(
            [item["response"] for item in result["results"]],
            ["comparison answer", "comparison answer"],
        )
        self.assertEqual(calls[0]["options"]["temperature"], 0.4)
        self.assertEqual(calls[0]["options"]["num_ctx"], 8192)
        self.assertEqual(
            [(message.type, message.content) for message in calls[0]["prompt"]],
            [
                ("system", "Test system prompt"),
                ("ai", "Old answer"),
                ("human", "Recent question"),
                ("human", "Compare this"),
            ],
        )

    def test_stream_saves_generation_settings_and_conversation_updates(self) -> None:
        class StubGraph:
            def stream(self, _payload: dict, stream_mode: str, config: dict):
                assert stream_mode == "custom"
                yield {"type": "answer", "content": "configured answer"}

        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "get_chat_graph", return_value=StubGraph()),
                TestClient(backend.app) as client,
            ):
                response = client.post(
                    "/chat/stream",
                    json={
                        "thread_id": "configured-chat",
                        "message": "Question",
                        "model": "test-model",
                        "temperature": 0.3,
                        "top_p": 0.75,
                        "repeat_penalty": 1.25,
                        "num_ctx": 8192,
                        "system_prompt": "Be brief.",
                        "context_strategy": "token_budget",
                        "context_limit": 4096,
                    },
                )
                self.assertIn('"type":"done"', response.text)
                saved = client.get("/conversations/configured-chat").json()
                updated = client.patch(
                    "/conversations/configured-chat",
                    json={
                        "model": "another-model",
                        "temperature": 0.5,
                        "context_strategy": "full",
                    },
                )
                reloaded = client.get("/conversations/configured-chat").json()

        self.assertEqual(saved["model"], "test-model")
        self.assertEqual(saved["temperature"], 0.3)
        self.assertEqual(saved["top_p"], 0.75)
        self.assertEqual(saved["repeat_penalty"], 1.25)
        self.assertEqual(saved["num_ctx"], 8192)
        self.assertEqual(saved["system_prompt"], "Be brief.")
        self.assertEqual(saved["context_strategy"], "token_budget")
        self.assertEqual(saved["context_limit"], 4096)
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(reloaded["model"], "another-model")
        self.assertEqual(reloaded["temperature"], 0.5)
        self.assertEqual(reloaded["context_strategy"], "full")

    def test_chat_reuses_persisted_messages_as_context(self) -> None:
        class StubGraph:
            def __init__(self) -> None:
                self.inputs = []

            def invoke(self, payload: dict[str, list]) -> dict[str, list]:
                self.inputs.append(payload["messages"])
                return {
                    "messages": [
                        *payload["messages"],
                        AIMessage(content=f"answer {len(self.inputs)}"),
                    ]
                }

        with tempfile.TemporaryDirectory() as data_dir:
            graph = StubGraph()
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "get_chat_graph", return_value=graph),
            ):
                first = backend.chat(
                    backend.ChatRequest(thread_id="thread-1", message="Question 1")
                )
                second = backend.chat(
                    backend.ChatRequest(thread_id="thread-1", message="Question 2")
                )

        self.assertEqual(first.response, "answer 1")
        self.assertEqual(second.response, "answer 2")
        self.assertEqual(
            [(message.type, message.content) for message in graph.inputs[1]],
            [
                ("human", "Question 1"),
                ("ai", "answer 1"),
                ("human", "Question 2"),
            ],
        )

    def test_history_api_backup_import_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                TestClient(backend.app) as client,
            ):
                archive = {
                    "format": "localmind-chat-history",
                    "version": chat_storage.ARCHIVE_VERSION,
                    "conversations": [
                        {
                            "thread_id": "restored",
                            "title": "Restored chat",
                            "model": "test-model",
                            "updated_at": "2026-01-01T00:00:00+00:00",
                            "messages": [
                                {"role": "user", "content": "Question"},
                                {"role": "assistant", "content": "Answer"},
                            ],
                        }
                    ],
                }
                imported = client.post(
                    "/history/import",
                    json={"archive": archive, "mode": "merge"},
                )
                self.assertEqual(imported.status_code, 200)
                self.assertEqual(imported.json(), {"imported": 1, "skipped": 0})
                self.assertEqual(
                    client.get("/conversations").json()["conversations"][0][
                        "thread_id"
                    ],
                    "restored",
                )
                self.assertEqual(
                    client.get("/history/export").json()["conversations"][0][
                        "thread_id"
                    ],
                    "restored",
                )
                self.assertEqual(client.get("/conversations/restored").status_code, 200)
                self.assertEqual(client.get("/conversations/missing").status_code, 404)
                renamed = client.patch(
                    "/conversations/restored",
                    json={"title": "A renamed chat", "pinned": True},
                )
                self.assertEqual(renamed.status_code, 200)
                listed = client.get(
                    "/conversations",
                    params={"q": "Question", "limit": 5},
                )
                self.assertEqual(listed.json()["total"], 1)
                self.assertEqual(
                    listed.json()["conversations"][0]["title"],
                    "A renamed chat",
                )
                self.assertTrue(listed.json()["conversations"][0]["pinned"])
                backup = client.get("/history/export").json()
                self.assertTrue(backup["conversations"][0]["pinned"])
                restored = client.post(
                    "/history/import",
                    json={"archive": backup, "mode": "replace"},
                )
                self.assertEqual(restored.status_code, 200)
                self.assertTrue(client.get("/conversations/restored").json()["pinned"])
                self.assertEqual(
                    client.delete("/conversations/restored").status_code,
                    200,
                )
                self.assertEqual(
                    client.get("/conversations").json()["conversations"], []
                )
                self.assertEqual(client.delete("/conversations").json(), {"deleted": 0})

    def test_stream_retry_and_edit_replace_last_turn_without_duplicates(self) -> None:
        class StubGraph:
            def stream(self, payload: dict[str, list], stream_mode: str, config: dict):
                yield {
                    "type": "answer",
                    "content": f"response {len(payload['messages'])}",
                }

        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "get_chat_graph", return_value=StubGraph()),
                TestClient(backend.app) as client,
            ):
                client.post(
                    "/chat/stream",
                    json={"thread_id": "thread", "message": "First question"},
                )
                client.post(
                    "/chat/stream",
                    json={"thread_id": "thread", "message": "Second question"},
                )
                retry = client.post(
                    "/chat/stream",
                    json={
                        "thread_id": "thread",
                        "message": "Second question",
                        "mode": "retry",
                    },
                )
                self.assertIn('"type":"done"', retry.text)
                edited = client.post(
                    "/chat/stream",
                    json={
                        "thread_id": "thread",
                        "message": "Edited question",
                        "mode": "edit",
                    },
                )
                self.assertIn('"type":"done"', edited.text)
                saved = client.get("/conversations/thread").json()

        self.assertEqual(
            [item["content"] for item in saved["messages"]],
            [
                "First question",
                "response 1",
                "Edited question",
                "response 3",
            ],
        )

    def test_stream_retry_after_lost_completion_does_not_duplicate_saved_turn(
        self,
    ) -> None:
        class StubGraph:
            def __init__(self) -> None:
                self.calls = 0

            def stream(self, payload: dict[str, list], stream_mode: str, config: dict):
                self.calls += 1
                yield {"type": "answer", "content": "saved answer"}

        with tempfile.TemporaryDirectory() as data_dir:
            graph = StubGraph()
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "get_chat_graph", return_value=graph),
                TestClient(backend.app) as client,
            ):
                payload = {
                    "thread_id": "thread",
                    "message": "Question",
                    "generation_id": "same-generation",
                }
                first = client.post("/chat/stream", json=payload)
                second = client.post("/chat/stream", json=payload)
                saved = client.get("/conversations/thread").json()

        self.assertIn('"type":"done"', first.text)
        self.assertIn('"type":"done"', second.text)
        self.assertEqual(graph.calls, 1)
        self.assertEqual(
            [item["content"] for item in saved["messages"]],
            ["Question", "saved answer"],
        )

    def test_stop_endpoint_signals_active_generation(self) -> None:
        generation_id = "generation-to-stop"
        cancellation = threading.Event()
        with (
            patch.dict(
                backend._active_generations,
                {generation_id: cancellation},
            ),
            TestClient(backend.app) as client,
        ):
            response = client.post(f"/chat/generations/{generation_id}/stop")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(cancellation.is_set())

    def test_cancel_signal_stops_model_graph_and_emits_event(self) -> None:
        class StubModel:
            def __init__(self, **kwargs) -> None:
                pass

            def stream(self, prompt, reasoning: bool):
                yield AIMessageChunk(content="not emitted")
                self.fail("The model should stop when cancellation is set.")

            def fail(self, message: str) -> None:
                raise AssertionError(message)

        generation_id = "cancel-this-generation"
        cancellation = threading.Event()
        cancellation.set()
        with (
            patch.object(backend, "ChatOllama", StubModel),
            patch.dict(
                backend._active_generations,
                {generation_id: cancellation},
            ),
        ):
            backend.get_chat_graph.cache_clear()
            graph = backend.get_chat_graph("test-model")
            events = list(
                graph.stream(
                    {"messages": [HumanMessage(content="question")]},
                    config={"configurable": {"generation_id": generation_id}},
                    stream_mode="custom",
                )
            )
            backend.get_chat_graph.cache_clear()

        self.assertEqual(events, [{"type": "cancelled"}])

    def test_api_key_protects_endpoints_but_allows_health_check(self) -> None:
        with (
            patch.object(backend, "CHAT_API_KEY", "test-secret"),
            TestClient(backend.app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/settings").status_code, 401)
            cors_rejected = client.get(
                "/settings",
                headers={"Origin": "http://localhost:8501"},
            )
            self.assertEqual(cors_rejected.status_code, 401)
            self.assertEqual(
                cors_rejected.headers["access-control-allow-origin"],
                "http://localhost:8501",
            )
            self.assertEqual(
                client.get(
                    "/settings",
                    headers={"X-API-Key": "test-secret"},
                ).status_code,
                200,
            )
            preflight = client.options(
                "/settings",
                headers={
                    "Origin": "http://localhost:8501",
                    "Access-Control-Request-Method": "PATCH",
                    "Access-Control-Request-Headers": "x-api-key",
                },
            )
            self.assertEqual(preflight.status_code, 200)
            self.assertIn(
                "x-api-key",
                preflight.headers["access-control-allow-headers"].lower(),
            )
            self.assertIn("PATCH", preflight.headers["access-control-allow-methods"])

    def test_public_api_bind_requires_an_api_key(self) -> None:
        request = Request(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/settings",
                "raw_path": b"/settings",
                "query_string": b"",
                "headers": [],
                "server": ("0.0.0.0", 8000),
                "client": ("127.0.0.1", 12345),
            }
        )

        async def next_handler(_request):
            return JSONResponse({"ok": True})

        with patch.object(backend, "CHAT_API_KEY", ""):
            response = asyncio.run(backend.authenticate_api_key(request, next_handler))
        self.assertEqual(response.status_code, 503)

    def test_request_size_limit_rejects_large_bodies(self) -> None:
        from fastapi import FastAPI

        size_limited_app = FastAPI()
        size_limited_app.add_middleware(
            backend.RequestSizeLimitMiddleware,
            max_bytes=8,
        )

        @size_limited_app.post("/echo")
        async def echo(payload: dict[str, str]) -> dict[str, str]:
            return payload

        with TestClient(size_limited_app) as client:
            response = client.post("/echo", json={"message": "too large"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(
            response.json()["detail"],
            "Request body exceeds the configured size limit.",
        )

    def test_request_size_limit_covers_chunked_bodies(self) -> None:
        messages = iter(
            [
                {"type": "http.request", "body": b"12345", "more_body": True},
                {"type": "http.request", "body": b"67890", "more_body": False},
            ]
        )
        responses = []

        async def receive():
            return next(messages)

        async def send(message):
            responses.append(message)

        async def application(scope, receive_request, send_response):
            while (await receive_request()).get("more_body"):
                pass
            await JSONResponse({"ok": True})(scope, receive_request, send_response)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "path": "/",
            "headers": [],
        }
        middleware = backend.RequestSizeLimitMiddleware(application, max_bytes=8)
        asyncio.run(middleware(scope, receive, send))

        self.assertEqual(
            next(
                message["status"]
                for message in responses
                if message["type"] == "http.response.start"
            ),
            413,
        )

    def test_validation_errors_do_not_echo_request_content(self) -> None:
        with TestClient(backend.app) as client:
            response = client.post(
                "/chat",
                json={"thread_id": "thread", "message": ""},
            )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json(),
            {"detail": "Request payload is invalid or exceeds an allowed field limit."},
        )

    def test_history_disabled_keeps_request_context_without_persisting(self) -> None:
        class StubGraph:
            def __init__(self) -> None:
                self.inputs = []

            def invoke(self, payload: dict[str, list]) -> dict[str, list]:
                self.inputs.append(payload["messages"])
                return {
                    "messages": [
                        *payload["messages"],
                        AIMessage(content="current answer"),
                    ]
                }

        with tempfile.TemporaryDirectory() as data_dir:
            graph = StubGraph()
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "CHAT_PERSIST_HISTORY", False),
                patch.object(backend, "get_chat_graph", return_value=graph),
            ):
                response = backend.chat(
                    backend.ChatRequest(
                        thread_id="ephemeral",
                        message="Next question",
                        history=[
                            backend.ContextMessage(
                                role="user", content="Earlier question"
                            ),
                            backend.ContextMessage(
                                role="assistant", content="Earlier answer"
                            ),
                        ],
                    )
                )
                self.assertEqual(response.response, "current answer")
                self.assertEqual(
                    [(item.type, item.content) for item in graph.inputs[0]],
                    [
                        ("human", "Earlier question"),
                        ("ai", "Earlier answer"),
                        ("human", "Next question"),
                    ],
                )
            self.assertFalse((Path(data_dir) / "chat_history.sqlite3").exists())

    def test_streaming_persists_answer_and_honors_reasoning_opt_out(self) -> None:
        class StubGraph:
            def stream(self, payload: dict[str, list], stream_mode: str, config: dict):
                yield {"type": "reasoning", "content": "private reasoning"}
                yield {"type": "answer", "content": "streamed answer"}

        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "get_chat_graph", return_value=StubGraph()),
                TestClient(backend.app) as client,
            ):
                response = client.post(
                    "/chat/stream",
                    json={
                        "thread_id": "streamed",
                        "message": "Question",
                        "save_reasoning": False,
                    },
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn('"type":"done"', response.text)
                saved = client.get("/conversations/streamed").json()
                self.assertEqual(saved["messages"][1]["content"], "streamed answer")
                self.assertEqual(saved["messages"][1]["reasoning"], "")

    def test_global_reasoning_opt_out_keeps_api_trace_but_does_not_store_it(
        self,
    ) -> None:
        class StubGraph:
            def invoke(self, payload: dict[str, list]) -> dict[str, list]:
                return {
                    "messages": [
                        *payload["messages"],
                        AIMessage(
                            content="answer",
                            additional_kwargs={"reasoning_content": "reasoning trace"},
                        ),
                    ]
                }

        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(
                    chat_storage,
                    "DATABASE_FILE",
                    Path(data_dir) / "chat_history.sqlite3",
                ),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                patch.object(backend, "CHAT_SAVE_REASONING", False),
                patch.object(backend, "get_chat_graph", return_value=StubGraph()),
            ):
                response = backend.chat(
                    backend.ChatRequest(thread_id="reasoning", message="Question")
                )
                saved = chat_storage.load_conversation("reasoning")

        self.assertEqual(response.reasoning, "reasoning trace")
        self.assertEqual(saved["messages"][1]["reasoning"], "")

    def test_storage_failure_returns_safe_error_without_logging_prompt(self) -> None:
        class StubGraph:
            def invoke(self, payload: dict[str, list]) -> dict[str, list]:
                return {
                    "messages": [
                        *payload["messages"],
                        AIMessage(content="answer"),
                    ]
                }

        with (
            patch.object(backend, "get_chat_graph", return_value=StubGraph()),
            patch.object(
                chat_storage,
                "save_turn",
                side_effect=OSError("private prompt should not be logged"),
            ),
            self.assertLogs("localmind", level="ERROR") as logs,
            TestClient(backend.app) as client,
        ):
            response = client.post(
                "/chat",
                json={"thread_id": "thread", "message": "sensitive prompt"},
            )
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("sensitive prompt", response.text)
        self.assertNotIn("private prompt", "\n".join(logs.output))

    def test_unsupported_history_schema_returns_sanitized_error(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            database_file = Path(data_dir) / "chat_history.sqlite3"
            with sqlite3.connect(database_file) as connection:
                connection.execute("PRAGMA user_version = 99")
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(chat_storage, "DATABASE_FILE", database_file),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
                TestClient(backend.app) as client,
            ):
                response = client.get("/conversations")
        self.assertEqual(response.status_code, 500)
        self.assertIn("History storage is unavailable.", response.json()["detail"])
        self.assertNotIn(data_dir, response.text)


if __name__ == "__main__":
    unittest.main()
