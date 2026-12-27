import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATA_DIR = Path(os.getenv("CHAT_DATA_DIR", Path(__file__).resolve().parent / "data"))
HISTORY_FILE = DATA_DIR / "chat_history.json"
_storage_lock = threading.RLock()


def _read_conversations() -> dict[str, dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return {}

    try:
        with HISTORY_FILE.open(encoding="utf-8") as history_file:
            payload = json.load(history_file)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Chat history file is invalid JSON: {HISTORY_FILE}") from error

    conversations = payload.get("conversations") if isinstance(payload, dict) else None
    if not isinstance(conversations, dict):
        raise RuntimeError(f"Chat history file has an invalid structure: {HISTORY_FILE}")
    return conversations


def _write_conversations(conversations: dict[str, dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=DATA_DIR,
            prefix=".chat_history.",
            suffix=".tmp",
            delete=False,
        ) as history_file:
            temporary_path = history_file.name
            json.dump({"conversations": conversations}, history_file, ensure_ascii=False, indent=2)
            history_file.write("\n")
            history_file.flush()
            os.fsync(history_file.fileno())
        os.replace(temporary_path, HISTORY_FILE)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def list_conversations() -> list[dict[str, str]]:
    with _storage_lock:
        conversations = _read_conversations()
    return sorted(
        (
            {
                "thread_id": item["thread_id"],
                "title": item["title"],
                "model": item["model"],
                "updated_at": item["updated_at"],
            }
            for item in conversations.values()
        ),
        key=lambda item: item["updated_at"],
        reverse=True,
    )


def load_conversation(thread_id: str) -> dict[str, Any] | None:
    with _storage_lock:
        return _read_conversations().get(thread_id)


def save_turn(
    thread_id: str,
    user_message: str,
    assistant_message: str,
    reasoning: str,
    model: str,
) -> None:
    with _storage_lock:
        conversations = _read_conversations()
        conversation = conversations.get(thread_id)
        if conversation is None:
            conversation = {
                "thread_id": thread_id,
                "title": user_message[:42] or "New conversation",
                "model": model,
                "messages": [],
            }

        conversation["model"] = model
        conversation["messages"].extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message, "reasoning": reasoning},
            ]
        )
        conversation["updated_at"] = datetime.now(timezone.utc).isoformat()
        conversations[thread_id] = conversation
        _write_conversations(conversations)
