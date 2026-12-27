import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chat_storage


class ChatStorageTests(unittest.TestCase):
    def test_saved_turn_can_be_listed_and_reloaded(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            history_file = Path(data_dir) / "chat_history.json"
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(chat_storage, "HISTORY_FILE", history_file),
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
                self.assertEqual(conversation["messages"][1]["reasoning"], "Reasoning trace")
                self.assertEqual(chat_storage.list_conversations()[0]["thread_id"], "thread-1")
                stored_history = json.loads(history_file.read_text())
                self.assertEqual(
                    stored_history["conversations"]["thread-1"]["model"],
                    "test-model",
                )

    def test_missing_history_returns_empty_results(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            with (
                patch.object(chat_storage, "DATA_DIR", Path(data_dir)),
                patch.object(chat_storage, "HISTORY_FILE", Path(data_dir) / "chat_history.json"),
            ):
                self.assertEqual(chat_storage.list_conversations(), [])
                self.assertIsNone(chat_storage.load_conversation("missing"))


if __name__ == "__main__":
    unittest.main()
