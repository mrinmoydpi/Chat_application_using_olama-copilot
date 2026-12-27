import json
import os
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

DATA_DIR = Path(os.getenv("CHAT_DATA_DIR", Path(__file__).resolve().parent / "data"))
DATABASE_FILE = DATA_DIR / "chat_history.sqlite3"
HISTORY_FILE = DATA_DIR / "chat_history.json"
SCHEMA_VERSION = 5
ARCHIVE_VERSION = 1
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Provide a clear, accurate final answer."
)
DEFAULT_GENERATION_SETTINGS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "num_ctx": 4096,
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
    "context_strategy": "recent_turns",
    "context_limit": 20,
}
_storage_lock = threading.RLock()


def storage_size_bytes() -> int:
    total = 0
    for path in (
        DATABASE_FILE,
        Path(f"{DATABASE_FILE}-wal"),
        Path(f"{DATABASE_FILE}-shm"),
    ):
        try:
            total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def _normalize_conversation(conversation: object) -> dict[str, Any]:
    if not isinstance(conversation, dict):
        raise RuntimeError("Chat history contains an invalid conversation.")

    thread_id = conversation.get("thread_id")
    title = conversation.get("title")
    model = conversation.get("model")
    updated_at = conversation.get("updated_at")
    messages = conversation.get("messages")
    if (
        not isinstance(thread_id, str)
        or not thread_id
        or not isinstance(title, str)
        or not title
        or not isinstance(model, str)
        or not model
        or not isinstance(updated_at, str)
        or not updated_at
    ):
        raise RuntimeError("Chat history contains invalid conversation metadata.")
    if (
        len(thread_id) > 128
        or len(title) > 512
        or len(model) > 256
        or len(updated_at) > 64
    ):
        raise RuntimeError(
            "Chat history contains conversation metadata that is too long."
        )
    try:
        parsed_updated_at = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise RuntimeError(
            "Chat history contains an invalid update timestamp."
        ) from error
    if parsed_updated_at.tzinfo is None:
        raise RuntimeError("Chat history timestamps must include a timezone.")
    updated_at = parsed_updated_at.astimezone(timezone.utc).isoformat()
    if not isinstance(messages, list) or not messages:
        raise RuntimeError("Chat history contains an invalid message list.")

    normalized_messages = []
    for message in messages:
        if not isinstance(message, dict):
            raise RuntimeError("Chat history contains an invalid message.")
        role = message.get("role")
        content = message.get("content")
        reasoning = message.get("reasoning", "")
        attachments = message.get("attachments", [])
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise RuntimeError("Chat history contains an invalid message.")
        if not isinstance(reasoning, str):
            raise RuntimeError("Chat history contains invalid reasoning content.")
        if (
            not isinstance(attachments, list)
            or len(attachments) > 3
            or any(
                not isinstance(attachment, dict)
                or not isinstance(attachment.get("filename"), str)
                or not isinstance(attachment.get("content_type"), str)
                or not isinstance(attachment.get("data"), str)
                or not isinstance(attachment.get("extracted_text", ""), str)
                for attachment in attachments
            )
        ):
            raise RuntimeError("Chat history contains invalid message attachments.")
        normalized_messages.append(
            {
                "role": role,
                "content": content,
                "reasoning": reasoning,
                "attachments": attachments,
            }
        )

    pinned = conversation.get("pinned", False)
    archived = conversation.get("archived", False)
    if not isinstance(pinned, bool) or not isinstance(archived, bool):
        raise RuntimeError("Chat history contains invalid conversation flags.")
    workspace = conversation.get("workspace", "Inbox")
    tags = conversation.get("tags", [])
    if (
        not isinstance(workspace, str)
        or not workspace.strip()
        or len(workspace) > 128
        or not isinstance(tags, list)
        or len(tags) > 20
        or any(
            not isinstance(tag, str) or not tag.strip() or len(tag) > 64 for tag in tags
        )
    ):
        raise RuntimeError("Chat history contains invalid workspace or tag metadata.")
    generation_settings = {
        **DEFAULT_GENERATION_SETTINGS,
        **{
            key: conversation[key]
            for key in DEFAULT_GENERATION_SETTINGS
            if key in conversation
        },
    }
    if (
        not isinstance(generation_settings["temperature"], (int, float))
        or not 0 <= generation_settings["temperature"] <= 2
        or not isinstance(generation_settings["top_p"], (int, float))
        or not 0 < generation_settings["top_p"] <= 1
        or not isinstance(generation_settings["repeat_penalty"], (int, float))
        or not 0 < generation_settings["repeat_penalty"] <= 2.5
        or not isinstance(generation_settings["num_ctx"], int)
        or not 512 <= generation_settings["num_ctx"] <= 131_072
        or not isinstance(generation_settings["system_prompt"], str)
        or len(generation_settings["system_prompt"]) > 8_000
        or generation_settings["context_strategy"]
        not in {"full", "recent_turns", "token_budget"}
        or not isinstance(generation_settings["context_limit"], int)
        or not 1 <= generation_settings["context_limit"] <= 100_000
    ):
        raise RuntimeError("Chat history contains invalid generation settings.")

    return {
        "thread_id": thread_id,
        "title": title,
        "model": model,
        "updated_at": updated_at,
        "pinned": pinned,
        "archived": archived,
        "workspace": workspace.strip(),
        "tags": list(dict.fromkeys(tag.strip() for tag in tags)),
        **generation_settings,
        "messages": normalized_messages,
    }


def _read_legacy_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []

    try:
        with HISTORY_FILE.open(encoding="utf-8") as history_file:
            payload = json.load(history_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read legacy chat history: {HISTORY_FILE}"
        ) from error

    raw_conversations = (
        payload.get("conversations") if isinstance(payload, dict) else None
    )
    if not isinstance(raw_conversations, dict):
        raise RuntimeError(
            f"Legacy chat history has an invalid structure: {HISTORY_FILE}"
        )
    return [
        _normalize_conversation(conversation)
        for conversation in raw_conversations.values()
    ]


def _insert_conversation(
    connection: sqlite3.Connection,
    conversation: dict[str, Any],
) -> None:
    connection.execute(
        """
        INSERT INTO conversations (
            thread_id, title, model, updated_at, pinned, archived, workspace, tags_json,
            temperature, top_p, repeat_penalty, num_ctx, system_prompt,
            context_strategy, context_limit
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            conversation["thread_id"],
            conversation["title"],
            conversation["model"],
            conversation["updated_at"],
            int(conversation.get("pinned", False)),
            int(conversation.get("archived", False)),
            conversation.get("workspace", "Inbox"),
            json.dumps(conversation.get("tags", []), ensure_ascii=False),
            conversation["temperature"],
            conversation["top_p"],
            conversation["repeat_penalty"],
            conversation["num_ctx"],
            conversation["system_prompt"],
            conversation["context_strategy"],
            conversation["context_limit"],
        ),
    )
    connection.executemany(
        """
        INSERT INTO messages (
            thread_id, position, role, content, reasoning, attachments_json
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                conversation["thread_id"],
                position,
                message["role"],
                message["content"],
                message["reasoning"],
                json.dumps(message.get("attachments", []), ensure_ascii=False),
            )
            for position, message in enumerate(conversation["messages"])
        ],
    )


def _initialize_database() -> None:
    with _storage_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(DATABASE_FILE, timeout=10)) as connection:
            os.chmod(DATABASE_FILE, 0o600)
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("BEGIN IMMEDIATE")
            try:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"Chat database schema version {version} is newer than supported "
                        f"version {SCHEMA_VERSION}."
                    )
                if version == 0:
                    connection.execute(
                        """
                        CREATE TABLE conversations (
                            thread_id TEXT PRIMARY KEY,
                            title TEXT NOT NULL,
                            model TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE messages (
                            id INTEGER PRIMARY KEY,
                            thread_id TEXT NOT NULL REFERENCES conversations(thread_id)
                                ON DELETE CASCADE,
                            position INTEGER NOT NULL,
                            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                            content TEXT NOT NULL,
                            reasoning TEXT NOT NULL DEFAULT '',
                            UNIQUE (thread_id, position)
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE app_metadata (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        )
                        """
                    )
                    version = 1
                    connection.execute("PRAGMA user_version = 1")

                if version < 2:
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"
                    )
                    connection.execute("PRAGMA user_version = 2")
                    version = 2

                if version < 3:
                    connection.execute(
                        "ALTER TABLE messages ADD COLUMN generation_id TEXT"
                    )
                    connection.execute(
                        """
                        CREATE UNIQUE INDEX messages_generation_id
                        ON messages (thread_id, generation_id)
                        WHERE generation_id IS NOT NULL
                        """
                    )
                    connection.execute("PRAGMA user_version = 3")
                    version = 3

                if version < 4:
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN temperature REAL NOT NULL DEFAULT 0.7"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN top_p REAL NOT NULL DEFAULT 0.9"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN repeat_penalty REAL NOT NULL DEFAULT 1.1"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN num_ctx INTEGER NOT NULL DEFAULT 4096"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN system_prompt TEXT NOT NULL DEFAULT 'You are a helpful assistant. Provide a clear, accurate final answer.'"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN context_strategy TEXT NOT NULL DEFAULT 'recent_turns'"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN context_limit INTEGER NOT NULL DEFAULT 20"
                    )
                    connection.execute("PRAGMA user_version = 4")
                    version = 4

                if version < 5:
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN workspace TEXT NOT NULL DEFAULT 'Inbox'"
                    )
                    connection.execute(
                        "ALTER TABLE conversations ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
                    )
                    connection.execute(
                        "ALTER TABLE messages ADD COLUMN attachments_json TEXT NOT NULL DEFAULT '[]'"
                    )
                    connection.execute("PRAGMA user_version = 5")

                migrated = connection.execute(
                    "SELECT value FROM app_metadata WHERE key = 'legacy_json_imported'"
                ).fetchone()
                if migrated is None:
                    legacy_conversations = _read_legacy_history()
                    for conversation in legacy_conversations:
                        _insert_conversation(connection, conversation)
                    connection.execute(
                        "INSERT INTO app_metadata (key, value) VALUES (?, ?)",
                        ("legacy_json_imported", "true"),
                    )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise


@contextmanager
def _transaction(immediate: bool = False):
    connection = _connect()
    try:
        connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _connect() -> sqlite3.Connection:
    _initialize_database()
    connection = sqlite3.connect(DATABASE_FILE, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    return connection


def _remove_legacy_history_file() -> None:
    try:
        HISTORY_FILE.unlink(missing_ok=True)
    except OSError as error:
        raise RuntimeError(
            "Could not remove the migrated legacy history file."
        ) from error


def list_conversations(
    query: str = "",
    archived: bool = False,
    sort: Literal["recent", "oldest", "title"] = "recent",
    limit: int = 20,
    offset: int = 0,
    workspace: str | None = None,
    tag: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    order_by = {
        "recent": "updated_at DESC",
        "oldest": "updated_at ASC",
        "title": "title COLLATE NOCASE ASC",
    }[sort]
    with _transaction() as connection:
        where = """
            WHERE archived = ?
              AND (? IS NULL OR workspace = ?)
              AND (
                  ? IS NULL
                  OR EXISTS (
                      SELECT 1 FROM json_each(conversations.tags_json)
                      WHERE json_each.value = ?
                  )
              )
              AND (
                  ? = ''
                  OR title LIKE ? ESCAPE '\\'
                  OR EXISTS (
                      SELECT 1 FROM messages
                      WHERE messages.thread_id = conversations.thread_id
                        AND messages.content LIKE ? ESCAPE '\\'
                  )
              )
            """
        escaped_search = (
            "%"
            + query.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
            + "%"
        )
        count = connection.execute(
            f"SELECT COUNT(*) FROM conversations {where}",
            (
                int(archived),
                workspace,
                workspace,
                tag,
                tag,
                query.strip(),
                escaped_search,
                escaped_search,
            ),
        ).fetchone()[0]
        rows = connection.execute(
            f"""
            SELECT thread_id, title, model, updated_at, pinned, archived,
                   workspace, tags_json,
                   temperature, top_p, repeat_penalty, num_ctx, system_prompt,
                   context_strategy, context_limit
            FROM conversations
            {where}
            ORDER BY pinned DESC, {order_by}, thread_id
            LIMIT ? OFFSET ?
            """,
            (
                int(archived),
                workspace,
                workspace,
                tag,
                tag,
                query.strip(),
                escaped_search,
                escaped_search,
                limit,
                offset,
            ),
        ).fetchall()
    conversations = []
    for row in rows:
        item = dict(row)
        item["tags"] = json.loads(item.pop("tags_json"))
        conversations.append(item)
    return conversations, count


def list_workspaces() -> list[str]:
    with _transaction() as connection:
        rows = connection.execute(
            "SELECT DISTINCT workspace FROM conversations ORDER BY workspace COLLATE NOCASE"
        ).fetchall()
    return [row["workspace"] for row in rows]


def list_tags() -> list[str]:
    with _transaction() as connection:
        rows = connection.execute("SELECT tags_json FROM conversations").fetchall()
    tags = {tag for row in rows for tag in json.loads(row["tags_json"])}
    return sorted(tags, key=str.casefold)


def update_conversation(
    thread_id: str,
    *,
    title: str | None = None,
    pinned: bool | None = None,
    archived: bool | None = None,
    workspace: str | None = None,
    tags: list[str] | None = None,
    model: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    repeat_penalty: float | None = None,
    num_ctx: int | None = None,
    system_prompt: str | None = None,
    context_strategy: Literal["full", "recent_turns", "token_budget"] | None = None,
    context_limit: int | None = None,
) -> bool:
    updates = []
    values: list[Any] = []
    if title is not None:
        cleaned_title = title.strip()
        if not cleaned_title or len(cleaned_title) > 512:
            raise ValueError("Conversation title must contain 1 to 512 characters.")
        updates.append("title = ?")
        values.append(cleaned_title)
    if pinned is not None:
        updates.append("pinned = ?")
        values.append(int(pinned))
    if archived is not None:
        updates.append("archived = ?")
        values.append(int(archived))
    if workspace is not None:
        cleaned_workspace = workspace.strip()
        if not cleaned_workspace or len(cleaned_workspace) > 128:
            raise ValueError("Workspace must contain 1 to 128 characters.")
        updates.append("workspace = ?")
        values.append(cleaned_workspace)
    if tags is not None:
        cleaned_tags = list(dict.fromkeys(tag.strip() for tag in tags))
        if len(cleaned_tags) > 20 or any(
            not tag or len(tag) > 64 for tag in cleaned_tags
        ):
            raise ValueError(
                "A conversation can have at most 20 tags of up to 64 characters."
            )
        updates.append("tags_json = ?")
        values.append(json.dumps(cleaned_tags, ensure_ascii=False))
    if model is not None:
        if not model.strip() or len(model) > 256:
            raise ValueError("Model name must contain 1 to 256 characters.")
        updates.append("model = ?")
        values.append(model)
    for name, value, minimum, maximum in (
        ("temperature", temperature, 0, 2),
        ("top_p", top_p, 0, 1),
        ("repeat_penalty", repeat_penalty, 0, 2.5),
    ):
        if value is not None:
            if not minimum <= value <= maximum or (
                name != "temperature" and value == 0
            ):
                raise ValueError(f"Invalid {name} value.")
            updates.append(f"{name} = ?")
            values.append(value)
    if num_ctx is not None:
        if not 512 <= num_ctx <= 131_072:
            raise ValueError("Context length must be between 512 and 131072.")
        updates.append("num_ctx = ?")
        values.append(num_ctx)
    if system_prompt is not None:
        if not system_prompt.strip() or len(system_prompt) > 8_000:
            raise ValueError("System prompt must contain 1 to 8000 characters.")
        updates.append("system_prompt = ?")
        values.append(system_prompt)
    if context_strategy is not None:
        if context_strategy not in {"full", "recent_turns", "token_budget"}:
            raise ValueError("Invalid context strategy.")
        updates.append("context_strategy = ?")
        values.append(context_strategy)
    if context_limit is not None:
        if not 1 <= context_limit <= 100_000:
            raise ValueError("Context limit must be between 1 and 100000.")
        updates.append("context_limit = ?")
        values.append(context_limit)
    if not updates:
        return False

    with _transaction(immediate=True) as connection:
        result = connection.execute(
            f"UPDATE conversations SET {', '.join(updates)} WHERE thread_id = ?",
            [*values, thread_id],
        )
        return result.rowcount > 0


def load_conversation(
    thread_id: str,
    include_attachment_data: bool = True,
) -> dict[str, Any] | None:
    with _transaction() as connection:
        row = connection.execute(
            """
            SELECT thread_id, title, model, updated_at, pinned, archived,
                   workspace, tags_json,
                   temperature, top_p, repeat_penalty, num_ctx, system_prompt,
                   context_strategy, context_limit
            FROM conversations
            WHERE thread_id = ?
            """,
            (thread_id,),
        ).fetchone()
        if row is None:
            return None
        conversation = dict(row)
        conversation["tags"] = json.loads(conversation.pop("tags_json"))
        messages = connection.execute(
            """
            SELECT role, content, reasoning, attachments_json
            FROM messages
            WHERE thread_id = ?
            ORDER BY position
            """,
            (thread_id,),
        ).fetchall()
    conversation_messages = []
    for message in messages:
        attachments = json.loads(message["attachments_json"])
        if not include_attachment_data:
            attachments = [
                {
                    "filename": attachment["filename"],
                    "content_type": attachment["content_type"],
                }
                for attachment in attachments
            ]
        conversation_messages.append(
            {
                "role": message["role"],
                "content": message["content"],
                "reasoning": message["reasoning"],
                "attachments": attachments,
            }
        )
    conversation["messages"] = conversation_messages
    return conversation


def load_generation(thread_id: str, generation_id: str) -> dict[str, str] | None:
    with _transaction() as connection:
        row = connection.execute(
            """
            SELECT content, reasoning
            FROM messages
            WHERE thread_id = ? AND generation_id = ?
            """,
            (thread_id, generation_id),
        ).fetchone()
    return dict(row) if row else None


def save_turn(
    thread_id: str,
    user_message: str,
    assistant_message: str,
    reasoning: str,
    model: str,
    mode: Literal["normal", "retry", "edit"] = "normal",
    generation_id: str | None = None,
    generation_settings: dict[str, Any] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> None:
    settings = {**DEFAULT_GENERATION_SETTINGS, **(generation_settings or {})}
    workspace = settings.get("workspace", "Inbox")
    tags = settings.get("tags", [])
    if (
        not isinstance(workspace, str)
        or not workspace.strip()
        or len(workspace) > 128
        or not isinstance(tags, list)
        or len(tags) > 20
        or any(
            not isinstance(tag, str) or not tag.strip() or len(tag) > 64 for tag in tags
        )
    ):
        raise ValueError("Invalid workspace or tag metadata.")
    tags_json = json.dumps(list(dict.fromkeys(tag.strip() for tag in tags)))
    updated_at = datetime.now(timezone.utc).isoformat()
    with _transaction(immediate=True) as connection:
        if (
            generation_id
            and connection.execute(
                "SELECT 1 FROM messages WHERE thread_id = ? AND generation_id = ?",
                (thread_id, generation_id),
            ).fetchone()
        ):
            return
        conversation = connection.execute(
            "SELECT title FROM conversations WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if mode in {"retry", "edit"} and conversation is None:
            raise ValueError("Cannot retry or edit a missing conversation.")
        if mode in {"retry", "edit"}:
            last_user = connection.execute(
                """
                SELECT position FROM messages
                WHERE thread_id = ? AND role = 'user'
                ORDER BY position DESC LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
            if last_user is None:
                raise ValueError("Conversation has no user message to retry or edit.")
            last_user_position = last_user["position"]
            connection.execute(
                "DELETE FROM messages WHERE thread_id = ? AND position > ?",
                (thread_id, last_user_position),
            )
            if mode == "edit":
                if attachments is None:
                    connection.execute(
                        "UPDATE messages SET content = ? WHERE thread_id = ? AND position = ?",
                        (user_message, thread_id, last_user_position),
                    )
                else:
                    connection.execute(
                        """
                        UPDATE messages
                        SET content = ?, attachments_json = ?
                        WHERE thread_id = ? AND position = ?
                        """,
                        (
                            user_message,
                            json.dumps(attachments, ensure_ascii=False),
                            thread_id,
                            last_user_position,
                        ),
                    )
            connection.execute(
                """
                INSERT INTO messages (
                    thread_id, position, role, content, reasoning, generation_id,
                    attachments_json
                )
                VALUES (?, ?, 'assistant', ?, ?, ?, '[]')
                """,
                (
                    thread_id,
                    last_user_position + 1,
                    assistant_message,
                    reasoning,
                    generation_id,
                ),
            )
            connection.execute(
                """
                UPDATE conversations
                SET model = ?, updated_at = ?, temperature = ?, top_p = ?,
                    repeat_penalty = ?, num_ctx = ?, system_prompt = ?,
                    context_strategy = ?, context_limit = ?, workspace = ?,
                    tags_json = ?, title = CASE
                    WHEN ? = 'edit' AND ? = 0 THEN ?
                    ELSE title
                END
                WHERE thread_id = ?
                """,
                (
                    model,
                    updated_at,
                    settings["temperature"],
                    settings["top_p"],
                    settings["repeat_penalty"],
                    settings["num_ctx"],
                    settings["system_prompt"],
                    settings["context_strategy"],
                    settings["context_limit"],
                    workspace.strip(),
                    tags_json,
                    mode,
                    last_user_position,
                    user_message[:42],
                    thread_id,
                ),
            )
            return
        if conversation is None:
            connection.execute(
                """
                INSERT INTO conversations (
                    thread_id, title, model, updated_at, temperature, top_p,
                    repeat_penalty, num_ctx, system_prompt, context_strategy,
                    context_limit, workspace, tags_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    user_message[:42] or "New conversation",
                    model,
                    updated_at,
                    settings["temperature"],
                    settings["top_p"],
                    settings["repeat_penalty"],
                    settings["num_ctx"],
                    settings["system_prompt"],
                    settings["context_strategy"],
                    settings["context_limit"],
                    workspace.strip(),
                    tags_json,
                ),
            )
            next_position = 0
        else:
            next_position = connection.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM messages WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()[0]
            connection.execute(
                """
                UPDATE conversations
                SET model = ?, updated_at = ?, temperature = ?, top_p = ?,
                    repeat_penalty = ?, num_ctx = ?, system_prompt = ?,
                    context_strategy = ?, context_limit = ?, workspace = ?,
                    tags_json = ?
                WHERE thread_id = ?
                """,
                (
                    model,
                    updated_at,
                    settings["temperature"],
                    settings["top_p"],
                    settings["repeat_penalty"],
                    settings["num_ctx"],
                    settings["system_prompt"],
                    settings["context_strategy"],
                    settings["context_limit"],
                    workspace.strip(),
                    tags_json,
                    thread_id,
                ),
            )

        connection.executemany(
            """
            INSERT INTO messages (
                thread_id, position, role, content, reasoning, generation_id
                , attachments_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    thread_id,
                    next_position,
                    "user",
                    user_message,
                    "",
                    None,
                    json.dumps(attachments or [], ensure_ascii=False),
                ),
                (
                    thread_id,
                    next_position + 1,
                    "assistant",
                    assistant_message,
                    reasoning,
                    generation_id,
                    "[]",
                ),
            ],
        )


def delete_conversation(thread_id: str) -> bool:
    with _transaction(immediate=True) as connection:
        result = connection.execute(
            "DELETE FROM conversations WHERE thread_id = ?",
            (thread_id,),
        )
        deleted = result.rowcount > 0
    if deleted:
        _remove_legacy_history_file()
    return deleted


def clear_history() -> int:
    with _transaction(immediate=True) as connection:
        count = connection.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        connection.execute("DELETE FROM conversations")
    _remove_legacy_history_file()
    return count


def export_history() -> dict[str, Any]:
    with _transaction() as connection:
        rows = connection.execute(
            """
            SELECT thread_id, title, model, updated_at, pinned, archived,
                   workspace, tags_json,
                   temperature, top_p, repeat_penalty, num_ctx, system_prompt,
                   context_strategy, context_limit
            FROM conversations
            ORDER BY updated_at DESC, thread_id
            """
        ).fetchall()
        conversations = []
        for row in rows:
            conversation = dict(row)
            conversation["tags"] = json.loads(conversation.pop("tags_json"))
            messages = connection.execute(
                """
                SELECT role, content, reasoning, attachments_json
                FROM messages
                WHERE thread_id = ?
                ORDER BY position
                """,
                (conversation["thread_id"],),
            ).fetchall()
            conversation["messages"] = [
                {
                    "role": message["role"],
                    "content": message["content"],
                    "reasoning": message["reasoning"],
                    "attachments": json.loads(message["attachments_json"]),
                }
                for message in messages
            ]
            conversations.append(conversation)
    return {
        "format": "localmind-chat-history",
        "version": ARCHIVE_VERSION,
        "conversations": conversations,
    }


def import_history(
    conversations: list[dict[str, Any]],
    mode: Literal["merge", "replace"],
) -> dict[str, int]:
    normalized = [_normalize_conversation(item) for item in conversations]
    thread_ids = [item["thread_id"] for item in normalized]
    if len(thread_ids) != len(set(thread_ids)):
        raise ValueError("The backup contains duplicate conversation IDs.")

    imported = 0
    skipped = 0
    with _transaction(immediate=True) as connection:
        if mode == "replace":
            connection.execute("DELETE FROM conversations")
        for conversation in normalized:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE thread_id = ?",
                (conversation["thread_id"],),
            ).fetchone()
            if exists:
                skipped += 1
                continue
            _insert_conversation(connection, conversation)
            imported += 1
    if mode == "replace":
        _remove_legacy_history_file()
    return {"imported": imported, "skipped": skipped}
