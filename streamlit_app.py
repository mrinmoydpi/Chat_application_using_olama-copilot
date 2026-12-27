import base64
import binascii
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.getenv("CHAT_API_URL", "http://127.0.0.1:8000").rstrip("/")
CHAT_API_KEY = os.getenv("CHAT_API_KEY", "")
API_HEADERS = {"X-API-Key": CHAT_API_KEY} if CHAT_API_KEY else {}
CHAT_API_TIMEOUT = float(os.getenv("CHAT_API_TIMEOUT", "12"))
CHAT_STREAM_TIMEOUT = float(os.getenv("CHAT_STREAM_TIMEOUT", "600"))
PAGE_SIZE = 20
SYSTEM_PROMPT_PROFILES = {
    "Helpful": "You are a helpful assistant. Provide a clear, accurate final answer.",
    "Concise": "Answer clearly and concisely. Avoid unnecessary detail.",
    "Coding": (
        "You are a careful programming assistant. Explain assumptions, prefer correct "
        "and maintainable solutions, and include concise examples when useful."
    ),
    "Creative": (
        "You are a creative collaborator. Offer original ideas and adapt your tone to "
        "the user's goals."
    ),
}
PROMPT_TEMPLATES = {
    "Explain a topic": "Explain this topic simply, then give a practical example.",
    "Brainstorm ideas": "Help me brainstorm ideas. Give me several distinct options.",
    "Review code": "Review this code for correctness, edge cases, and maintainability:",
    "Summarize": "Summarize the following clearly, preserving the important details:",
}
DEFAULT_GENERATION_SETTINGS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "num_ctx": 4096,
    "system_prompt": SYSTEM_PROMPT_PROFILES["Helpful"],
    "context_strategy": "recent_turns",
    "context_limit": 20,
}
BROWSER_VOICE = components.declare_component(
    "localmind_browser_voice",
    path=str(Path(__file__).resolve().parent / "voice_component"),
)

st.set_page_config(
    page_title="Localmind — Ollama Chat",
    page_icon="✳",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp { background: #101114; color: #eeece8; }
    [data-testid="stSidebar"] { background: #151619; }
    [data-testid="stChatInput"] { border-color: #45483c; }
    .hero { padding: 5vh 0 2vh; text-align: center; }
    .hero-mark { color: #d3f27a; font-size: 34px; }
    .hero h1 { font-size: clamp(2.3rem, 6vw, 3.5rem); letter-spacing: -0.06em; }
    .hero h1 span { color: #d3f27a; }
    .hero p, .caption { color: #99989a; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "model" not in st.session_state:
    st.session_state.model = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
if "selected_model" not in st.session_state:
    st.session_state.selected_model = st.session_state.model
if "conversation_saved" not in st.session_state:
    st.session_state.conversation_saved = False
for key, value in DEFAULT_GENERATION_SETTINGS.items():
    if key not in st.session_state:
        st.session_state[key] = value
if "system_prompt_profile" not in st.session_state:
    st.session_state.system_prompt_profile = "Helpful"
if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = []
if "workspace_name" not in st.session_state:
    st.session_state.workspace_name = "Inbox"
if "conversation_tags" not in st.session_state:
    st.session_state.conversation_tags = ""
if "voice_controls_enabled" not in st.session_state:
    st.session_state.voice_controls_enabled = False
if "last_voice_event_id" not in st.session_state:
    st.session_state.last_voice_event_id = ""
if "history_offset" not in st.session_state:
    st.session_state.history_offset = 0
if st.session_state.pop("reset_conversation_selector", False):
    st.session_state.pop("conversation_selector", None)
if st.session_state.pop("reset_history_confirmations", False):
    for key in (
        "confirm_history_replace",
        "confirm_delete_current",
        "confirm_clear_history",
    ):
        st.session_state.pop(key, None)
if st.session_state.pop("clear_chat_uploads", False):
    st.session_state.pop("chat_uploads", None)


def start_new_chat() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.conversation_saved = False
    st.session_state.comparison_results = []
    st.session_state.workspace_name = "Inbox"
    st.session_state.conversation_tags = ""
    st.session_state.pop("conversation_export", None)
    st.session_state.clear_chat_uploads = True
    st.session_state.pop("conversation_selector", None)
    st.session_state.pop("confirm_delete_current", None)
    st.session_state.pop("edited_last_message", None)
    st.session_state.show_edit_last_message = False


def apply_system_prompt_profile() -> None:
    profile = st.session_state.get("system_prompt_profile")
    if profile in SYSTEM_PROMPT_PROFILES:
        st.session_state.system_prompt = SYSTEM_PROMPT_PROFILES[profile]


def reset_replace_confirmation() -> None:
    st.session_state.confirm_history_replace = False


def reset_history_offset() -> None:
    st.session_state.history_offset = 0


def request_json(method: str, path: str, **kwargs: Any) -> Any:
    response = httpx.request(
        method,
        f"{API_BASE_URL}{path}",
        headers=API_HEADERS,
        timeout=kwargs.pop("timeout", CHAT_API_TIMEOUT),
        **kwargs,
    )
    response.raise_for_status()
    return response.json() if response.content else {}


def get_model_catalog() -> tuple[list[str], dict[str, dict[str, Any]]]:
    payload = request_json("GET", "/models")
    details = {
        item["name"]: item
        for item in payload.get("details", [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    return payload["models"], details


def generation_settings() -> dict[str, Any]:
    return {
        "temperature": st.session_state.temperature,
        "top_p": st.session_state.top_p,
        "repeat_penalty": st.session_state.repeat_penalty,
        "num_ctx": st.session_state.num_ctx,
        "system_prompt": st.session_state.system_prompt,
        "context_strategy": st.session_state.context_strategy,
        "context_limit": st.session_state.context_limit,
    }


def set_generation_settings(settings: dict[str, Any]) -> None:
    for key, value in DEFAULT_GENERATION_SETTINGS.items():
        st.session_state[key] = settings.get(key, value)
    st.session_state.system_prompt_profile = next(
        (
            name
            for name, prompt in SYSTEM_PROMPT_PROFILES.items()
            if prompt == st.session_state.system_prompt
        ),
        "Custom",
    )


def format_size(size_bytes: int | None) -> str:
    if not isinstance(size_bytes, int) or size_bytes < 0:
        return "size unavailable"
    if size_bytes >= 1024**3:
        return f"{size_bytes / 1024**3:.1f} GB"
    return f"{size_bytes / 1024**2:.0f} MB"


def get_conversations(
    query: str,
    archived: bool,
    sort: str,
    offset: int,
    workspace: str | None = None,
    tag: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    result = request_json(
        "GET",
        "/conversations",
        params={
            "q": query,
            "archived": str(archived).lower(),
            "sort": sort,
            "limit": PAGE_SIZE,
            "offset": offset,
            "workspace": workspace,
            "tag": tag,
        },
    )
    return result["conversations"], result["total"]


def render_message(message: dict[str, Any], model: str) -> None:
    role = message["role"]
    with st.chat_message(role):
        st.caption("You" if role == "user" else f"Assistant · {model}")
        if reasoning := message.get("reasoning"):
            with st.status("Model reasoning", state="complete", expanded=False):
                st.markdown(reasoning)
        for attachment in message.get("attachments", []):
            st.caption(f"Attachment · {attachment['filename']}")
            if attachment.get("data") and attachment.get("content_type", "").startswith(
                "image/"
            ):
                try:
                    st.image(base64.b64decode(attachment["data"], validate=True))
                except (ValueError, binascii.Error):
                    st.warning("This saved image attachment could not be displayed.")
        if role == "assistant":
            st.markdown(message["content"])
            if timing_summary := response_timing_summary(message):
                st.caption(timing_summary)
        else:
            st.text(message["content"])


def response_timing_summary(message: dict[str, Any]) -> str:
    timing_labels = []
    first_token_seconds = message.get("first_token_seconds")
    total_duration_seconds = message.get("total_duration_seconds")
    if isinstance(first_token_seconds, (int, float)):
        timing_labels.append(f"First token · {first_token_seconds:.2f}s")
    if isinstance(total_duration_seconds, (int, float)):
        timing_labels.append(f"Total response · {total_duration_seconds:.2f}s")
    return " · ".join(timing_labels)


def render_additional_options(
    models: list[str],
    history_enabled: bool,
    generation_active: bool,
) -> tuple[list[dict[str, str]], str | None]:
    with st.expander(
        "More options",
        expanded=(
            st.session_state.get("show_edit_last_message", False)
            or bool(st.session_state.get("chat_uploads"))
        ),
    ):
        if st.session_state.conversation_saved and history_enabled:
            with st.expander("Export this conversation"):
                export_format = st.selectbox(
                    "Export format",
                    ["Markdown", "Plain text", "JSON"],
                    key="conversation_export_format",
                )
                if st.button("Prepare export", key="prepare_conversation_export"):
                    format_value = {
                        "Markdown": "markdown",
                        "Plain text": "txt",
                        "JSON": "json",
                    }[export_format]
                    try:
                        response = httpx.get(
                            f"{API_BASE_URL}/conversations/"
                            f"{st.session_state.thread_id}/export",
                            params={"format": format_value},
                            headers=API_HEADERS,
                            timeout=30,
                        )
                        response.raise_for_status()
                        suffix = {
                            "markdown": "md",
                            "txt": "txt",
                            "json": "json",
                        }[format_value]
                        st.session_state.conversation_export = {
                            "thread_id": st.session_state.thread_id,
                            "format": format_value,
                            "data": response.content,
                            "filename": f"localmind-chat.{suffix}",
                        }
                    except httpx.HTTPError as error:
                        st.error(f"Could not export this conversation: {error}")
                if (
                    exported := st.session_state.get("conversation_export")
                ) and exported["thread_id"] == st.session_state.thread_id:
                    st.download_button(
                        "Download prepared export",
                        data=exported["data"],
                        file_name=exported["filename"],
                        mime={
                            "markdown": "text/markdown",
                            "txt": "text/plain",
                            "json": "application/json",
                        }[exported["format"]],
                        key="download_conversation_export",
                    )

        if len(models) >= 2:
            with st.expander("Compare model responses"):
                if "comparison_models" not in st.session_state or any(
                    model_name not in models
                    for model_name in st.session_state.comparison_models
                ):
                    st.session_state.comparison_models = models[: min(2, len(models))]
                with st.form("model_comparison_form"):
                    comparison_models = st.multiselect(
                        "Choose two or three models",
                        models,
                        max_selections=3,
                        key="comparison_models",
                        disabled=generation_active,
                    )
                    comparison_prompt = st.text_area(
                        "Prompt to compare",
                        max_chars=20_000,
                        key="comparison_prompt",
                        disabled=generation_active,
                    )
                    compare_submitted = st.form_submit_button(
                        "Compare responses",
                        disabled=generation_active,
                    )
                if compare_submitted:
                    if len(comparison_models) < 2:
                        st.warning("Select at least two models.")
                    elif not comparison_prompt.strip():
                        st.warning("Enter a prompt to compare.")
                    else:
                        try:
                            comparison = request_json(
                                "POST",
                                "/chat/compare",
                                json={
                                    "models": comparison_models,
                                    "message": comparison_prompt.strip(),
                                    "history": [
                                        {
                                            "role": item["role"],
                                            "content": item["content"],
                                        }
                                        for item in st.session_state.messages
                                    ],
                                    **generation_settings(),
                                },
                            )
                            st.session_state.comparison_results = comparison["results"]
                        except (httpx.HTTPError, KeyError, ValueError) as error:
                            st.error(f"Could not compare models: {error}")

                if st.session_state.comparison_results:
                    result_columns = st.columns(
                        len(st.session_state.comparison_results)
                    )
                    for column, result in zip(
                        result_columns,
                        st.session_state.comparison_results,
                    ):
                        with column:
                            st.markdown(f"**{result['model']}**")
                            if error_message := result.get("error"):
                                st.error(error_message)
                            else:
                                st.markdown(
                                    result.get("response", "No response returned.")
                                )
                                if result.get("reasoning"):
                                    with st.expander("Model reasoning"):
                                        st.write(result["reasoning"])

        with st.expander("Optional browser voice controls"):
            voice_enabled = st.toggle(
                "Enable voice input and read-aloud",
                key="voice_controls_enabled",
                disabled=generation_active,
            )
            st.caption(
                "Speech recognition is provided by your browser and may use its "
                "vendor's speech service. Voice audio is not sent to this app's API."
            )
            if voice_enabled:
                latest_answer = next(
                    (
                        item["content"]
                        for item in reversed(st.session_state.messages)
                        if item["role"] == "assistant"
                    ),
                    "",
                )
                voice_event = BROWSER_VOICE(
                    answer=latest_answer,
                    key="browser_voice_controls",
                )
                if (
                    isinstance(voice_event, dict)
                    and voice_event.get("type") == "transcript"
                    and isinstance(voice_event.get("transcript"), str)
                    and voice_event.get("id") != st.session_state.last_voice_event_id
                ):
                    transcript = voice_event["transcript"].strip()
                    st.session_state.last_voice_event_id = voice_event["id"]
                    if transcript:
                        st.session_state.pending_prompt = transcript
                        st.rerun()

        if st.session_state.messages:
            final_user_index = next(
                (
                    index
                    for index in range(
                        len(st.session_state.messages) - 1,
                        -1,
                        -1,
                    )
                    if st.session_state.messages[index]["role"] == "user"
                ),
                None,
            )
            if (
                final_user_index is not None
                and st.session_state.get("active_generation") is None
            ):
                is_completed = (
                    final_user_index + 1 < len(st.session_state.messages)
                    and st.session_state.messages[final_user_index + 1]["role"]
                    == "assistant"
                )
                if is_completed:
                    with st.expander(
                        "Response actions",
                        expanded=st.session_state.get(
                            "show_edit_last_message",
                            False,
                        ),
                    ):
                        action_col1, action_col2 = st.columns(2)
                        if action_col1.button(
                            "Regenerate last response",
                            key="regenerate_response",
                        ):
                            previous_messages = list(st.session_state.messages)
                            user_message = previous_messages[final_user_index][
                                "content"
                            ]
                            launch_generation(
                                user_message,
                                "retry",
                                previous_messages,
                                previous_messages,
                                append_user=False,
                            )
                            st.rerun()
                        if action_col2.button(
                            "Edit last message",
                            key="open_edit_message",
                        ):
                            st.session_state.show_edit_last_message = not (
                                st.session_state.get("show_edit_last_message", False)
                            )

                        if st.session_state.get("show_edit_last_message", False):
                            with st.form("edit_last_message_form"):
                                edited_message = st.text_area(
                                    "Edit your last message",
                                    value=st.session_state.messages[final_user_index][
                                        "content"
                                    ],
                                    max_chars=20_000,
                                    key="edited_last_message",
                                )
                                submit_edit = st.form_submit_button("Save and resend")
                            if submit_edit:
                                if not edited_message.strip():
                                    st.warning("Your message cannot be empty.")
                                else:
                                    previous_messages = list(st.session_state.messages)
                                    st.session_state.messages = previous_messages[
                                        :final_user_index
                                    ] + [
                                        {
                                            "role": "user",
                                            "content": edited_message.strip(),
                                        }
                                    ]
                                    st.session_state.show_edit_last_message = False
                                    launch_generation(
                                        edited_message.strip(),
                                        "edit",
                                        previous_messages,
                                        previous_messages,
                                        append_user=False,
                                        attachments=(
                                            [
                                                attachment
                                                for attachment in previous_messages[
                                                    final_user_index
                                                ].get(
                                                    "attachments",
                                                    [],
                                                )
                                                if attachment.get("data")
                                            ]
                                            or None
                                        ),
                                    )
                                    st.rerun()

        with st.expander(
            "Attach files",
            expanded=bool(st.session_state.get("chat_uploads")),
        ):
            uploaded_files_result = st.file_uploader(
                "Images and documents (up to 3 files; 5 MiB each, 12 MiB total)",
                type=["png", "jpg", "jpeg", "webp", "txt", "md", "pdf", "docx"],
                accept_multiple_files=True,
                key="chat_uploads",
            )
            st.caption(
                "Images need a vision-capable model. TXT, Markdown, PDF, and DOCX "
                "text is retrieved locally with citations; scanned PDFs are not "
                "OCR-processed. Files are saved with the conversation when history "
                "is enabled."
            )
        if uploaded_files_result is None:
            uploaded_files = []
        elif isinstance(uploaded_files_result, list):
            uploaded_files = uploaded_files_result
        else:
            uploaded_files = [uploaded_files_result]

        uploaded_attachments: list[dict[str, str]] = []
        upload_error = None
        upload_total = 0
        if len(uploaded_files) > 3:
            upload_error = "Attach no more than three files to a message."
        else:
            for uploaded_file in uploaded_files:
                data = uploaded_file.getvalue()
                upload_total += len(data)
                if len(data) > 5 * 1024 * 1024:
                    upload_error = "Each attachment must be at most 5 MiB."
                    break
                if upload_total > 12 * 1024 * 1024:
                    upload_error = "Combined attachments must be at most 12 MiB."
                    break
                uploaded_attachments.append(
                    {
                        "filename": uploaded_file.name,
                        "content_type": uploaded_file.type
                        or "application/octet-stream",
                        "data": base64.b64encode(data).decode("ascii"),
                        "extracted_text": "",
                    }
                )

    return uploaded_attachments, upload_error


def stream_worker(active: dict[str, Any]) -> None:
    started_at = active["started_at"]
    try:
        with httpx.stream(
            "POST",
            f"{API_BASE_URL}/chat/stream",
            json=active["payload"],
            headers=API_HEADERS,
            timeout=httpx.Timeout(
                connect=CHAT_API_TIMEOUT,
                read=CHAT_STREAM_TIMEOUT,
                write=CHAT_API_TIMEOUT,
                pool=CHAT_API_TIMEOUT,
            ),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                event_type = event.get("type")
                content = event.get("content")
                if (
                    event_type in {"reasoning", "answer"}
                    and isinstance(content, str)
                    and content
                    and active["first_token_seconds"] is None
                ):
                    active["first_token_seconds"] = time.perf_counter() - started_at
                if event_type == "done":
                    active["total_duration_seconds"] = time.perf_counter() - started_at
                active["events"].put(event)
                if event_type in {"done", "error", "cancelled"}:
                    break
    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        active["events"].put(
            {
                "type": "error",
                "message": detail
                if isinstance(detail, str)
                else "The request was rejected by the chat API.",
            }
        )
    except (httpx.HTTPError, json.JSONDecodeError, RuntimeError):
        active["events"].put(
            {
                "type": "error",
                "message": "The request failed. Check the API connection and retry.",
            }
        )
    finally:
        active["events"].put({"type": "worker_finished"})


def launch_generation(
    message: str,
    mode: str,
    history: list[dict[str, Any]],
    previous_messages: list[dict[str, Any]],
    append_user: bool,
    generation_id: str | None = None,
    attachments: list[dict[str, str]] | None = None,
) -> None:
    message_attachments = attachments or []
    if append_user:
        st.session_state.messages.append(
            {"role": "user", "content": message, "attachments": message_attachments}
        )
    elif mode == "retry" and st.session_state.messages[-1:]:
        if st.session_state.messages[-1]["role"] == "assistant":
            st.session_state.messages.pop()
    elif mode == "edit":
        st.session_state.messages = [
            {
                "role": item["role"],
                "content": item["content"],
                **({"reasoning": item["reasoning"]} if item.get("reasoning") else {}),
                **(
                    {"attachments": item["attachments"]}
                    if item.get("attachments")
                    else {}
                ),
            }
            for item in st.session_state.messages
        ]

    generation_id = generation_id or str(uuid.uuid4())
    st.session_state.model = st.session_state.selected_model
    payload = {
        "thread_id": st.session_state.thread_id,
        "message": message,
        "model": st.session_state.model,
        "save_reasoning": st.session_state.get("save_reasoning_toggle", True),
        "history": [
            {
                "role": item["role"],
                "content": item["content"],
                "attachments": item.get("attachments", []),
            }
            for item in history
        ]
        if not st.session_state.get("history_enabled", True)
        else [],
        "mode": mode,
        "generation_id": generation_id,
        "workspace": st.session_state.workspace_name.strip() or "Inbox",
        "tags": [
            tag.strip()
            for tag in st.session_state.conversation_tags.split(",")
            if tag.strip()
        ][:20],
        **generation_settings(),
    }
    if attachments is not None:
        payload["attachments"] = attachments
    active = {
        "generation_id": generation_id,
        "message": message,
        "mode": mode,
        "payload": payload,
        "events": queue.Queue(),
        "previous_messages": previous_messages,
        "reasoning": "",
        "answer": "",
        "cancel_requested": False,
        "done": False,
        "error": None,
        "started_at": time.perf_counter(),
        "first_token_seconds": None,
        "total_duration_seconds": None,
    }
    st.session_state.active_generation = active
    st.session_state.pop("failed_generation", None)
    thread = threading.Thread(target=stream_worker, args=(active,), daemon=True)
    thread.start()


def stop_generation() -> None:
    active = st.session_state.get("active_generation")
    if not active:
        return
    active["stop_requested"] = True
    try:
        request_json(
            "POST",
            f"/chat/generations/{active['generation_id']}/stop",
        )
    except httpx.HTTPError:
        active["error"] = "Could not send the stop request; the response may continue."


generation_poll_interval = (
    "0.25s" if st.session_state.get("active_generation") is not None else None
)


@st.fragment(run_every=generation_poll_interval)
def generation_panel() -> None:
    active = st.session_state.get("active_generation")
    if not active:
        return

    while True:
        try:
            event = active["events"].get_nowait()
        except queue.Empty:
            break
        event_type = event.get("type")
        if event_type == "reasoning":
            active["reasoning"] += event.get("content", "")
        elif event_type == "answer":
            active["answer"] += event.get("content", "")
        elif event_type == "done":
            active["done"] = True
        elif event_type == "cancelled":
            active["cancel_requested"] = True
            active["done"] = True
        elif event_type == "error":
            active["error"] = event.get("message", "Generation failed.")
            active["done"] = True

    st.markdown("---")
    with st.chat_message("assistant"):
        st.caption(f"Assistant · {st.session_state.model}")
        if not active["error"] and not active["cancel_requested"]:
            thinking_status = st.status(
                "Model is thinking…",
                state="running",
                expanded=True,
            )
            if active["reasoning"]:
                thinking_status.markdown(active["reasoning"])
            elif active["answer"]:
                thinking_status.caption("The model is writing its response…")
            else:
                thinking_status.caption("Waiting for the model to respond…")
        if active["answer"]:
            st.markdown(active["answer"])
        timing_summary = response_timing_summary(active)
        if (
            active.get("first_token_seconds") is not None
            and active.get("total_duration_seconds") is None
        ):
            timing_summary = " · ".join(
                filter(None, [timing_summary, "Receiving response…"])
            )
        if timing_summary:
            st.caption(timing_summary)
        st.button(
            "Stopping…" if active.get("stop_requested") else "Stop generation",
            key=f"stop_{active['generation_id']}",
            disabled=active["done"] or active.get("stop_requested", False),
            on_click=stop_generation,
            type="secondary",
        )

    if active["done"]:
        if active["answer"] and not active["error"] and not active["cancel_requested"]:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": active["answer"],
                    "reasoning": active["reasoning"],
                    "first_token_seconds": active["first_token_seconds"],
                    "total_duration_seconds": active["total_duration_seconds"],
                }
            )
            st.session_state.pop("failed_generation", None)
            if st.session_state.get("history_enabled", True):
                st.session_state.conversation_saved = True
                st.session_state.reset_conversation_selector = True
        else:
            st.session_state.failed_generation = {
                "mode": active["mode"],
                "message": active["message"],
                "history": active["payload"]["history"],
                "generation_id": active["generation_id"],
                "previous_messages": active["previous_messages"],
                "error": active["error"],
                "attachments": active["payload"].get("attachments", []),
            }
        st.session_state.active_generation = None
        st.rerun()


with st.sidebar:
    st.markdown("## ✳ localmind")
    st.caption("Chat powered by your configured Ollama server")
    st.divider()

    history_enabled = False
    reasoning_save_allowed = False
    settings_loaded = False
    try:
        settings = request_json("GET", "/settings")
        history_enabled = settings["history_enabled"]
        reasoning_save_allowed = settings["reasoning_save_allowed"]
        settings_loaded = True
        st.session_state.history_enabled = history_enabled
    except (httpx.HTTPError, KeyError, ValueError) as error:
        st.warning(f"Chat service is unavailable: {error}")
        history_enabled = st.session_state.get("history_enabled", True)

    generation_active = st.session_state.get("active_generation") is not None
    st.button(
        "＋  New chat",
        use_container_width=True,
        type="primary",
        on_click=start_new_chat,
        disabled=generation_active,
    )
    st.markdown("### Chats")
    conversations: list[dict[str, Any]] = []
    total_conversations = 0
    query = st.text_input(
        "Search saved chats",
        key="conversation_search",
        disabled=not history_enabled,
        on_change=reset_history_offset,
        help="Search conversation titles and message contents.",
    )
    history_sort = "Recent"
    show_archived = False
    workspace_filter = "All workspaces"
    tag_filter = "All tags"
    if history_enabled:
        try:
            available_workspaces = request_json("GET", "/workspaces")["workspaces"]
        except (httpx.HTTPError, KeyError, ValueError):
            available_workspaces = []
        try:
            available_tags = request_json("GET", "/tags")["tags"]
        except (httpx.HTTPError, KeyError, ValueError):
            available_tags = []
        with st.expander("Filters"):
            history_sort = st.selectbox(
                "Sort chats",
                ["Recent", "Oldest", "Title"],
                key="conversation_sort",
                on_change=reset_history_offset,
            )
            show_archived = st.checkbox(
                "Show archived chats",
                key="show_archived_chats",
                on_change=reset_history_offset,
            )
            workspace_options = ["All workspaces", *available_workspaces]
            if (
                st.session_state.get("workspace_filter", "All workspaces")
                not in workspace_options
            ):
                st.session_state.workspace_filter = "All workspaces"
            workspace_filter = st.selectbox(
                "Project workspace",
                workspace_options,
                key="workspace_filter",
                on_change=reset_history_offset,
            )
            tag_options = ["All tags", *available_tags]
            if st.session_state.get("tag_filter", "All tags") not in tag_options:
                st.session_state.tag_filter = "All tags"
            tag_filter = st.selectbox(
                "Filter by tag",
                tag_options,
                key="tag_filter",
                on_change=reset_history_offset,
            )
        sort_value = {"Recent": "recent", "Oldest": "oldest", "Title": "title"}[
            history_sort
        ]
        try:
            conversations, total_conversations = get_conversations(
                query,
                show_archived,
                sort_value,
                st.session_state.history_offset,
                None if workspace_filter == "All workspaces" else workspace_filter,
                None if tag_filter == "All tags" else tag_filter,
            )
            if conversations:
                titles = {
                    item["thread_id"]: (
                        f"{'★ ' if item['pinned'] else ''}{item['title']} · "
                        f"{item['updated_at'].replace('T', ' ')[:16]}"
                    )
                    for item in conversations
                }
                options = [item["thread_id"] for item in conversations]
                current_id = st.session_state.thread_id
                selected_index = (
                    options.index(current_id) + 1 if current_id in options else 0
                )
                selected_thread_id = st.selectbox(
                    f"Saved chats ({total_conversations})",
                    [None, *options],
                    index=selected_index,
                    format_func=lambda thread_id: (
                        "Choose a saved chat"
                        if thread_id is None
                        else titles[thread_id]
                    ),
                    key="conversation_selector",
                    disabled=generation_active,
                )
                if (
                    selected_thread_id
                    and selected_thread_id != st.session_state.thread_id
                ):
                    selected = request_json(
                        "GET",
                        f"/conversations/{selected_thread_id}",
                    )
                    st.session_state.thread_id = selected["thread_id"]
                    st.session_state.messages = selected["messages"]
                    st.session_state.model = selected["model"]
                    st.session_state.selected_model = selected["model"]
                    st.session_state.conversation_saved = True
                    st.session_state.comparison_results = []
                    st.session_state.pop("conversation_export", None)
                    set_generation_settings(selected)
                    st.session_state.workspace_name = selected.get("workspace", "Inbox")
                    st.session_state.conversation_tags = ", ".join(
                        selected.get("tags", [])
                    )
                    st.session_state.pop("confirm_delete_current", None)
                    st.session_state.pop("edited_last_message", None)
                    st.session_state.show_edit_last_message = False
                    st.rerun()

                selected_summary = next(
                    (
                        item
                        for item in conversations
                        if item["thread_id"] == selected_thread_id
                    ),
                    None,
                )
                if selected_summary:
                    st.caption(
                        f"Updated {selected_summary['updated_at'].replace('T', ' ')[:16]} · "
                        f"{selected_summary['model']}"
                    )
                    button_col1, button_col2 = st.columns(2)
                    if button_col1.button(
                        "Unpin" if selected_summary["pinned"] else "Pin",
                        key=f"pin_{selected_thread_id}",
                        use_container_width=True,
                        disabled=generation_active,
                    ):
                        request_json(
                            "PATCH",
                            f"/conversations/{selected_thread_id}",
                            json={"pinned": not selected_summary["pinned"]},
                        )
                        st.rerun()
                    if button_col2.button(
                        "Unarchive" if selected_summary["archived"] else "Archive",
                        key=f"archive_{selected_thread_id}",
                        use_container_width=True,
                        disabled=generation_active,
                    ):
                        request_json(
                            "PATCH",
                            f"/conversations/{selected_thread_id}",
                            json={"archived": not selected_summary["archived"]},
                        )
                        st.rerun()

                    with st.expander("Rename conversation"):
                        with st.form(f"rename_{selected_thread_id}"):
                            renamed_title = st.text_input(
                                "Conversation title",
                                value=selected_summary["title"],
                                max_chars=512,
                                disabled=generation_active,
                            )
                            if st.form_submit_button(
                                "Save title",
                                disabled=generation_active,
                            ):
                                request_json(
                                    "PATCH",
                                    f"/conversations/{selected_thread_id}",
                                    json={"title": renamed_title},
                                )
                                st.rerun()
            elif total_conversations == 0:
                st.caption("No matching saved chats.")

            page_count = max(1, (total_conversations + PAGE_SIZE - 1) // PAGE_SIZE)
            page_index = min(
                st.session_state.history_offset // PAGE_SIZE, page_count - 1
            )
            previous_col, page_col, next_col = st.columns([1, 2, 1])
            if previous_col.button(
                "←",
                key="history_previous",
                disabled=page_index == 0,
                help="Previous page",
            ):
                st.session_state.history_offset = max(
                    0, st.session_state.history_offset - PAGE_SIZE
                )
                st.rerun()
            page_col.caption(f"Page {page_index + 1} of {page_count}")
            if next_col.button(
                "→",
                key="history_next",
                disabled=page_index + 1 >= page_count,
                help="Next page",
            ):
                st.session_state.history_offset += PAGE_SIZE
                st.rerun()
        except (httpx.HTTPError, KeyError, ValueError) as error:
            st.warning(f"Could not load saved chats: {error}")
    elif settings_loaded:
        st.info("Chat-history persistence is disabled by server configuration.")

    if history_enabled:
        with st.expander("History backup and privacy"):
            try:
                backup_response = httpx.get(
                    f"{API_BASE_URL}/history/export",
                    headers=API_HEADERS,
                    timeout=30,
                )
                backup_response.raise_for_status()
                st.download_button(
                    "Download history backup",
                    data=backup_response.content,
                    file_name="localmind-chat-history.json",
                    mime="application/json",
                    use_container_width=True,
                )
            except httpx.HTTPError as error:
                st.error(f"Could not prepare a history backup: {error}")

            uploaded_backup = st.file_uploader(
                "Restore a history backup",
                type=["json"],
                key="history_backup_upload",
                on_change=reset_replace_confirmation,
            )
            restore_mode = st.radio(
                "Restore behavior",
                ["Merge with existing chats", "Replace all existing chats"],
                key="history_restore_mode",
                on_change=reset_replace_confirmation,
            )
            confirm_replace = True
            if restore_mode == "Replace all existing chats":
                confirm_replace = st.checkbox(
                    "I understand this deletes every saved chat first.",
                    key="confirm_history_replace",
                )
            if st.button(
                "Restore backup",
                disabled=(
                    uploaded_backup is None or not confirm_replace or generation_active
                ),
                use_container_width=True,
            ):
                try:
                    if uploaded_backup is None:
                        raise ValueError("Select a backup file before restoring.")
                    archive = json.loads(uploaded_backup.getvalue())
                    result = request_json(
                        "POST",
                        "/history/import",
                        json={
                            "archive": archive,
                            "mode": "replace"
                            if restore_mode == "Replace all existing chats"
                            else "merge",
                        },
                        timeout=60,
                    )
                    st.success(
                        f"Imported {result['imported']} chats; "
                        f"skipped {result['skipped']} existing chats."
                    )
                    if restore_mode == "Replace all existing chats":
                        st.session_state.thread_id = str(uuid.uuid4())
                        st.session_state.messages = []
                        st.session_state.conversation_saved = False
                        st.session_state.workspace_name = "Inbox"
                        st.session_state.conversation_tags = ""
                        st.session_state.pop("conversation_export", None)
                        st.session_state.clear_chat_uploads = True
                        st.session_state.reset_conversation_selector = True
                        st.session_state.reset_history_confirmations = True
                    st.rerun()
                except (
                    httpx.HTTPError,
                    json.JSONDecodeError,
                    KeyError,
                    ValueError,
                ) as error:
                    st.error(f"Could not restore that backup: {error}")

            if reasoning_save_allowed:
                st.checkbox(
                    "Save model reasoning in chat history",
                    value=True,
                    key="save_reasoning_toggle",
                    help="Applies to new responses only.",
                )
            else:
                st.checkbox(
                    "Save model reasoning in chat history",
                    value=False,
                    disabled=True,
                    help="Reasoning persistence is disabled by server configuration.",
                )

            if st.session_state.thread_id in {
                item["thread_id"] for item in conversations
            }:
                confirm_delete = st.checkbox(
                    "Confirm delete of the current conversation",
                    key="confirm_delete_current",
                )
                if st.button(
                    "Delete current conversation",
                    disabled=not confirm_delete or generation_active,
                    use_container_width=True,
                ):
                    try:
                        request_json(
                            "DELETE",
                            f"/conversations/{st.session_state.thread_id}",
                        )
                        st.session_state.thread_id = str(uuid.uuid4())
                        st.session_state.messages = []
                        st.session_state.conversation_saved = False
                        st.session_state.workspace_name = "Inbox"
                        st.session_state.conversation_tags = ""
                        st.session_state.pop("conversation_export", None)
                        st.session_state.clear_chat_uploads = True
                        st.session_state.reset_conversation_selector = True
                        st.session_state.reset_history_confirmations = True
                        st.rerun()
                    except httpx.HTTPError as error:
                        st.error(f"Could not delete that conversation: {error}")

            confirm_clear = st.checkbox(
                "Confirm delete of all saved conversations",
                key="confirm_clear_history",
            )
            if st.button(
                "Clear all history",
                disabled=not confirm_clear or generation_active,
                use_container_width=True,
            ):
                try:
                    request_json("DELETE", "/conversations")
                    st.session_state.thread_id = str(uuid.uuid4())
                    st.session_state.messages = []
                    st.session_state.conversation_saved = False
                    st.session_state.reset_conversation_selector = True
                    st.session_state.reset_history_confirmations = True
                    st.rerun()
                except httpx.HTTPError as error:
                    st.error(f"Could not clear chat history: {error}")

    st.divider()
    st.markdown("**MODEL**")
    models: list[str] = []
    model_details: dict[str, dict[str, Any]] = {}
    try:
        models, model_details = get_model_catalog()
        if models:
            if st.session_state.selected_model not in models:
                if st.session_state.selected_model != st.session_state.model:
                    st.warning(
                        f"Saved model {st.session_state.selected_model} is unavailable. "
                        "Choose an installed model."
                    )
                st.session_state.selected_model = (
                    st.session_state.model
                    if st.session_state.model in models
                    else models[0]
                )
            selected_model = st.selectbox(
                "Choose a model",
                models,
                key="selected_model",
                disabled=generation_active,
                help="Choose the Ollama model for new responses.",
            )
            st.session_state.model = selected_model
            detail = model_details.get(selected_model, {})
            model_metadata = [
                detail.get("parameter_size"),
                detail.get("quantization_level"),
                format_size(detail.get("size_bytes")),
            ]
            st.caption(" · ".join(str(value) for value in model_metadata if value))
        else:
            st.warning("No installed models are available on the Ollama server.")
    except (httpx.HTTPError, KeyError, ValueError) as error:
        st.warning(f"Could not reach Ollama: {error}")
        st.caption("Check the Ollama server connection and try again.")

    with st.expander("Generation settings and system prompt"):
        st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            step=0.1,
            key="temperature",
            disabled=generation_active,
            help="Lower values are more consistent; higher values are more varied.",
        )
        st.slider(
            "Top-p",
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="top_p",
            disabled=generation_active,
        )
        st.slider(
            "Repeat penalty",
            min_value=0.1,
            max_value=2.5,
            step=0.05,
            key="repeat_penalty",
            disabled=generation_active,
        )
        st.number_input(
            "Context window (tokens)",
            min_value=512,
            max_value=131_072,
            step=1024,
            key="num_ctx",
            disabled=generation_active,
            help="Maximum context window passed to Ollama. Large values require more memory.",
        )
        context_strategy_labels = {
            "recent_turns": "Most recent turns",
            "token_budget": "Approximate token budget",
            "full": "Full conversation",
        }
        st.selectbox(
            "Context history strategy",
            list(context_strategy_labels),
            format_func=lambda strategy: context_strategy_labels[strategy],
            key="context_strategy",
            disabled=generation_active,
        )
        st.number_input(
            "Context limit",
            min_value=1,
            max_value=100_000,
            step=1 if st.session_state.context_strategy == "recent_turns" else 512,
            key="context_limit",
            disabled=generation_active,
            help=(
                "Number of recent turns, or approximate token budget, according to "
                "the selected strategy."
            ),
        )
        profile_options = [*SYSTEM_PROMPT_PROFILES, "Custom"]
        if st.session_state.system_prompt_profile not in profile_options:
            st.session_state.system_prompt_profile = "Custom"
        st.selectbox(
            "System prompt profile",
            profile_options,
            key="system_prompt_profile",
            on_change=apply_system_prompt_profile,
            disabled=generation_active,
        )
        st.text_area(
            "System prompt",
            key="system_prompt",
            max_chars=8_000,
            disabled=generation_active,
            help="The system instructions used for responses in this conversation.",
        )
        if st.button(
            "Save settings for this conversation",
            disabled=(
                not history_enabled
                or not st.session_state.conversation_saved
                or generation_active
            ),
            use_container_width=True,
            help=(
                "Settings are saved with the first completed response in a new chat."
            ),
        ):
            try:
                request_json(
                    "PATCH",
                    f"/conversations/{st.session_state.thread_id}",
                    json={
                        "model": st.session_state.selected_model,
                        "workspace": st.session_state.workspace_name.strip() or "Inbox",
                        "tags": [
                            tag.strip()
                            for tag in st.session_state.conversation_tags.split(",")
                            if tag.strip()
                        ][:20],
                        **generation_settings(),
                    },
                )
                st.success("Settings saved for this conversation.")
            except httpx.HTTPError as error:
                st.error(f"Could not save conversation settings: {error}")

    with st.expander("Workspace and tags"):
        st.text_input(
            "Project workspace",
            key="workspace_name",
            max_chars=128,
            disabled=generation_active,
            help="Chats with the same workspace name are grouped as a project.",
        )
        st.text_input(
            "Tags (comma-separated)",
            key="conversation_tags",
            max_chars=1_300,
            disabled=generation_active,
            help="Use up to 20 tags to organize this conversation.",
        )

    with st.expander("Prompt templates"):
        template_name = st.selectbox(
            "Choose a prompt template",
            list(PROMPT_TEMPLATES),
            key="prompt_template",
            disabled=generation_active
            or st.session_state.get("failed_generation") is not None,
        )
        if st.button(
            "Use prompt template",
            use_container_width=True,
            disabled=generation_active
            or st.session_state.get("failed_generation") is not None,
        ):
            st.session_state.pending_prompt = PROMPT_TEMPLATES[template_name]
            st.rerun()

    st.divider()
    st.caption(f"Connected through FastAPI · {st.session_state.model}")
    st.caption("Live reasoning is shown when the selected model provides it.")

if not st.session_state.messages:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-mark">✳</div>
          <h1>Ideas, meet<br><span>intelligence.</span></h1>
          <p>A conversation with your chosen Ollama server.<br>Your chat history stays with your app.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Start a conversation or choose a saved chat from the sidebar.")
    suggestions = st.columns(3)
    prompts = [
        "Help me brainstorm a creative project",
        "Explain a complex idea simply",
        "Help me write a thoughtful message",
    ]
    for column, suggestion in zip(suggestions, prompts):
        if column.button(suggestion, use_container_width=True):
            st.session_state.pending_prompt = suggestion
            st.rerun()

for message in st.session_state.messages:
    render_message(message, st.session_state.model)

uploaded_attachments, upload_error = render_additional_options(
    models,
    history_enabled,
    generation_active,
)

if failed_generation := st.session_state.get("failed_generation"):
    st.warning(failed_generation.get("error") or "The response did not finish.")
    if st.button("Retry response", key="retry_failed_response"):
        retry_mode = failed_generation["mode"]
        retry_text = failed_generation["message"]
        old_messages = list(st.session_state.messages)
        if retry_mode == "normal":
            request_history = old_messages[:-1]
        elif retry_mode == "edit":
            request_history = failed_generation["history"]
        else:
            request_history = failed_generation["history"]
        launch_generation(
            retry_text,
            retry_mode,
            request_history,
            failed_generation["previous_messages"],
            append_user=False,
            generation_id=failed_generation["generation_id"],
            attachments=failed_generation.get("attachments", []),
        )
        st.rerun()

if upload_error:
    st.warning(upload_error)

prompt = st.chat_input(
    "Ask anything…",
    disabled=(
        st.session_state.get("active_generation") is not None
        or st.session_state.get("failed_generation") is not None
        or upload_error is not None
    ),
    max_chars=20_000,
)
if prompt:
    history = [
        {
            "role": item["role"],
            "content": item["content"],
            "attachments": item.get("attachments", []),
        }
        for item in st.session_state.messages
    ]
    launch_generation(
        prompt,
        "normal",
        history,
        list(st.session_state.messages),
        append_user=True,
        attachments=uploaded_attachments,
    )
    st.session_state.clear_chat_uploads = True
    st.rerun()
elif upload_error is None and (
    pending_prompt := st.session_state.pop("pending_prompt", None)
):
    history = [
        {
            "role": item["role"],
            "content": item["content"],
            "attachments": item.get("attachments", []),
        }
        for item in st.session_state.messages
    ]
    launch_generation(
        pending_prompt,
        "normal",
        history,
        list(st.session_state.messages),
        append_user=True,
        attachments=uploaded_attachments,
    )
    st.session_state.clear_chat_uploads = True
    st.rerun()

if st.session_state.get("active_generation"):
    generation_panel()
