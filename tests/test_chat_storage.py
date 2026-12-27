import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import chat_storage


class ChatStorageTests(unittest.TestCase):
    def storage_paths(self, data_dir: str):
        path = Path(data_dir)
        return (
            patch.object(chat_storage, "DATA_DIR", path),
            patch.object(chat_storage, "DATABASE_FILE", path / "chat_history.sqlite3"),
            patch.object(chat_storage, "HISTORY_FILE", path / "chat_history.json"),
        )

    def test_saved_turn_can_be_listed_exported_and_reloaded(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.save_turn(
                    "thread-1",
                    "First question",
                    "First answer",
                    "Reasoning trace",
                    "test-model",
                )
                chat_storage.save_turn(
                    "thread-1",
                    "Follow-up",
                    "Follow-up answer",
                    "",
                    "test-model",
                )

                conversation = chat_storage.load_conversation("thread-1")
                self.assertEqual(conversation["title"], "First question")
                self.assertEqual(
                    [message["role"] for message in conversation["messages"]],
                    ["user", "assistant", "user", "assistant"],
                )
                self.assertEqual(
                    conversation["messages"][1]["reasoning"], "Reasoning trace"
                )
                self.assertEqual(
                    chat_storage.list_conversations()[0][0]["thread_id"],
                    "thread-1",
                )
                archive = chat_storage.export_history()
                self.assertEqual(archive["version"], chat_storage.ARCHIVE_VERSION)
                self.assertEqual(archive["conversations"][0]["thread_id"], "thread-1")
                self.assertEqual(
                    chat_storage.DATABASE_FILE.stat().st_mode & 0o777, 0o600
                )

    def test_generation_settings_persist_and_export_with_conversation(self) -> None:
        settings = {
            "temperature": 0.3,
            "top_p": 0.75,
            "repeat_penalty": 1.25,
            "num_ctx": 8192,
            "system_prompt": "Be brief.",
            "context_strategy": "token_budget",
            "context_limit": 4096,
        }
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.save_turn(
                    "configured",
                    "Question",
                    "Answer",
                    "",
                    "test-model",
                    generation_settings=settings,
                )

                saved = chat_storage.load_conversation("configured")
                exported = chat_storage.export_history()["conversations"][0]

        for key, value in settings.items():
            self.assertEqual(saved[key], value)
            self.assertEqual(exported[key], value)

    def test_workspace_tags_and_attachments_persist_and_can_be_redacted(self) -> None:
        attachment = {
            "filename": "image.png",
            "content_type": "image/png",
            "data": "cG5nLWJ5dGVz",
            "extracted_text": "",
        }
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.save_turn(
                    "workspace-chat",
                    "Review this",
                    "Looks good",
                    "",
                    "test-model",
                    generation_settings={
                        "workspace": "Engineering",
                        "tags": ["review", "image"],
                    },
                    attachments=[attachment],
                )
                full = chat_storage.load_conversation("workspace-chat")
                redacted = chat_storage.load_conversation(
                    "workspace-chat",
                    include_attachment_data=False,
                )
                listing = chat_storage.list_conversations()[0][0]
                workspace_listing, workspace_total = chat_storage.list_conversations(
                    workspace="Engineering"
                )
                tag_listing, tag_total = chat_storage.list_conversations(tag="image")
                workspaces = chat_storage.list_workspaces()
                tags = chat_storage.list_tags()
                archive = chat_storage.export_history()["conversations"][0]

        self.assertEqual(full["workspace"], "Engineering")
        self.assertEqual(full["tags"], ["review", "image"])
        self.assertEqual(full["messages"][0]["attachments"], [attachment])
        self.assertEqual(
            redacted["messages"][0]["attachments"],
            [{"filename": "image.png", "content_type": "image/png"}],
        )
        self.assertEqual(listing["workspace"], "Engineering")
        self.assertEqual(listing["tags"], ["review", "image"])
        self.assertEqual(workspace_total, 1)
        self.assertEqual(workspace_listing[0]["thread_id"], "workspace-chat")
        self.assertEqual(tag_total, 1)
        self.assertEqual(tag_listing[0]["thread_id"], "workspace-chat")
        self.assertEqual(workspaces, ["Engineering"])
        self.assertEqual(tags, ["image", "review"])
        self.assertEqual(archive["messages"][0]["attachments"], [attachment])

    def test_legacy_json_is_migrated_and_removed_when_history_is_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            legacy = {
                "conversations": {
                    "thread-1": {
                        "thread_id": "thread-1",
                        "title": "Old chat",
                        "model": "test-model",
                        "updated_at": "2026-01-01T00:00:00+00:00",
                        "messages": [
                            {"role": "user", "content": "Question"},
                            {
                                "role": "assistant",
                                "content": "Answer",
                                "reasoning": "Trace",
                            },
                        ],
                    }
                }
            }
            legacy_file = Path(data_dir) / "chat_history.json"
            legacy_file.write_text(json.dumps(legacy))
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                self.assertEqual(
                    chat_storage.load_conversation("thread-1")["messages"][1][
                        "reasoning"
                    ],
                    "Trace",
                )
                self.assertTrue(legacy_file.exists())
                self.assertTrue(chat_storage.delete_conversation("thread-1"))
                self.assertFalse(legacy_file.exists())
                self.assertEqual(chat_storage.list_conversations()[0], [])
                chat_storage.clear_history()

    def test_import_merge_replace_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.save_turn("local", "Local", "Answer", "", "model")
                archive_conversation = {
                    "thread_id": "backup",
                    "title": "Backup",
                    "model": "model",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "messages": [{"role": "user", "content": "Question"}],
                }

                merged = chat_storage.import_history([archive_conversation], "merge")
                self.assertEqual(merged, {"imported": 1, "skipped": 0})
                replace = chat_storage.import_history([archive_conversation], "replace")
                self.assertEqual(replace, {"imported": 1, "skipped": 0})
                self.assertEqual(
                    [
                        item["thread_id"]
                        for item in chat_storage.list_conversations()[0]
                    ],
                    ["backup"],
                )
                self.assertTrue(chat_storage.delete_conversation("backup"))
                self.assertFalse(chat_storage.delete_conversation("backup"))
                self.assertEqual(chat_storage.clear_history(), 0)

    def test_concurrent_writes_keep_every_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                with ThreadPoolExecutor(max_workers=8) as executor:
                    list(
                        executor.map(
                            lambda number: chat_storage.save_turn(
                                f"thread-{number}",
                                f"Question {number}",
                                f"Answer {number}",
                                "",
                                "test-model",
                            ),
                            range(20),
                        )
                    )
                self.assertEqual(len(chat_storage.list_conversations()[0]), 20)

    def test_search_sort_pin_archive_and_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                for name in ("Alpha", "Beta", "Gamma"):
                    chat_storage.save_turn(
                        name.lower(),
                        name,
                        f"Answer mentioning {name.lower()}",
                        "",
                        "test-model",
                    )
                chat_storage.update_conversation("beta", pinned=True)
                chat_storage.update_conversation("gamma", archived=True)

                page, total = chat_storage.list_conversations(
                    query="mentioning beta",
                    limit=1,
                )
                self.assertEqual(total, 1)
                self.assertEqual(page[0]["thread_id"], "beta")
                page, total = chat_storage.list_conversations(limit=1)
                self.assertEqual(total, 2)
                self.assertEqual(page[0]["thread_id"], "beta")
                archived, archived_total = chat_storage.list_conversations(
                    archived=True
                )
                self.assertEqual(archived_total, 1)
                self.assertEqual(archived[0]["thread_id"], "gamma")
                title_sorted, _ = chat_storage.list_conversations(sort="title")
                self.assertEqual(
                    [item["title"] for item in title_sorted],
                    ["Beta", "Alpha"],
                )

    def test_rename_edit_and_retry_last_turn_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.save_turn("thread", "First", "First answer", "", "model")
                chat_storage.save_turn("thread", "Last", "Old answer", "", "model")
                self.assertTrue(
                    chat_storage.update_conversation("thread", title="Renamed")
                )
                chat_storage.save_turn(
                    "thread",
                    "Edited question",
                    "Revised answer",
                    "",
                    "model",
                    mode="edit",
                )
                saved = chat_storage.load_conversation("thread")
                self.assertEqual(saved["title"], "Renamed")
                self.assertEqual(
                    [item["content"] for item in saved["messages"]],
                    ["First", "First answer", "Edited question", "Revised answer"],
                )
                chat_storage.save_turn(
                    "thread",
                    "Edited question",
                    "Regenerated answer",
                    "",
                    "model",
                    mode="retry",
                )
                saved = chat_storage.load_conversation("thread")
                self.assertEqual(
                    [item["content"] for item in saved["messages"][-2:]],
                    ["Edited question", "Regenerated answer"],
                )

    def test_generation_id_makes_saving_a_turn_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.save_turn(
                    "thread",
                    "Question",
                    "Answer",
                    "",
                    "model",
                    generation_id="generation-1",
                )
                chat_storage.save_turn(
                    "thread",
                    "Question",
                    "Answer",
                    "",
                    "model",
                    generation_id="generation-1",
                )
                self.assertEqual(
                    len(chat_storage.load_conversation("thread")["messages"]),
                    2,
                )
                self.assertEqual(
                    chat_storage.load_generation("thread", "generation-1")["content"],
                    "Answer",
                )

    def test_rejects_corrupt_legacy_history_and_newer_database_schema(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                chat_storage.HISTORY_FILE.write_text("{invalid")
                with self.assertRaisesRegex(RuntimeError, "Could not read legacy"):
                    chat_storage.list_conversations()

        with tempfile.TemporaryDirectory() as data_dir:
            with (
                self.storage_paths(data_dir)[0],
                self.storage_paths(data_dir)[1],
                self.storage_paths(data_dir)[2],
            ):
                with sqlite3.connect(chat_storage.DATABASE_FILE) as connection:
                    connection.execute("PRAGMA user_version = 99")
                with self.assertRaisesRegex(RuntimeError, "newer than supported"):
                    chat_storage.list_conversations()

    def test_migrates_existing_v1_database(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            database = Path(data_dir) / "chat_history.sqlite3"
            with sqlite3.connect(database) as connection:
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
                    "CREATE TABLE app_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                connection.execute(
                    "INSERT INTO app_metadata VALUES ('legacy_json_imported', 'true')"
                )
                connection.execute(
                    "INSERT INTO conversations VALUES (?, ?, ?, ?)",
                    ("legacy-v1", "Old chat", "model", "2026-01-01T00:00:00+00:00"),
                )
                connection.execute("PRAGMA user_version = 1")
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(chat_storage, "DATABASE_FILE", database),
                patch.object(
                    chat_storage,
                    "HISTORY_FILE",
                    Path(data_dir) / "chat_history.json",
                ),
            ):
                listed, total = chat_storage.list_conversations()
                self.assertEqual(total, 1)
                self.assertFalse(listed[0]["pinned"])
                self.assertFalse(listed[0]["archived"])
                self.assertEqual(listed[0]["temperature"], 0.7)
                self.assertEqual(listed[0]["context_strategy"], "recent_turns")
                with sqlite3.connect(database) as connection:
                    self.assertEqual(
                        connection.execute("PRAGMA user_version").fetchone()[0],
                        chat_storage.SCHEMA_VERSION,
                    )


if __name__ == "__main__":
    unittest.main()
