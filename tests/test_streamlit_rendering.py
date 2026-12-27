import queue
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitRenderingTests(unittest.TestCase):
    def test_assistant_response_is_rendered_as_markdown(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "**Formatted response**",
                "reasoning": "",
                "first_token_seconds": 0.42,
                "total_duration_seconds": 2.75,
            }
        ]
        app.run(timeout=30)

        self.assertFalse(app.exception)
        self.assertIn(
            "**Formatted response**",
            [element.value for element in app.markdown],
        )
        self.assertFalse(
            any("Ideas, meet" in element.value for element in app.markdown)
        )
        self.assertIn(
            "First token · 0.42s · Total response · 2.75s",
            [element.value for element in app.caption],
        )
        self.assertNotIn(
            "**Formatted response**",
            [element.value for element in app.code],
        )

    def test_active_generation_has_one_expanded_running_status(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.session_state["active_generation"] = {
            "events": queue.Queue(),
            "reasoning": "Thinking through the request.",
            "answer": "",
            "first_token_seconds": 0.45,
            "total_duration_seconds": None,
            "done": False,
            "error": "",
            "cancel_requested": False,
            "generation_id": "test-generation",
            "mode": "normal",
            "message": "test prompt",
            "payload": {"history": [], "attachments": []},
            "previous_messages": [],
        }
        app.run(timeout=30)

        self.assertFalse(app.exception)
        self.assertEqual(len(app.status), 1)
        self.assertEqual(app.status[0].label, "Model is thinking…")
        self.assertEqual(app.status[0].state, "running")
        self.assertTrue(app.status[0].proto.expanded)
        self.assertIn(
            "First token · 0.45s · Receiving response…",
            [element.value for element in app.caption],
        )

    def test_chat_actions_are_optional_for_saved_conversations(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.session_state["messages"] = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello", "reasoning": ""},
        ]
        app.session_state["conversation_saved"] = True
        app.session_state["history_enabled"] = True
        app.run(timeout=30)

        self.assertFalse(app.exception)
        expanders = {element.label: element.proto.expanded for element in app.expander}
        for label in (
            "More options",
            "Export this conversation",
            "Compare model responses",
            "Optional browser voice controls",
            "Response actions",
            "Attach files",
        ):
            self.assertIn(label, expanders)
            self.assertFalse(expanders[label])


if __name__ == "__main__":
    unittest.main()
