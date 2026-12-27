import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

import backend
import chat_storage


class BackendHistoryTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
