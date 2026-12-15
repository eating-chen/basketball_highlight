from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import send_chatbot as chat


class ChatTests(unittest.TestCase):
    def setUp(self):
        settings = patch.object(chat, "SETTINGS")
        self.addCleanup(settings.stop)
        settings.start().read_text.return_value = '{"test_webhook_url":"test","links_list":["a","b","c"]}'

    def test_preview_is_local_and_uses_all_links(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(chat, "send_google_chat") as send:
            path = Path(folder) / "history.db"
            output = io.StringIO()
            with redirect_stdout(output):
                chat.run(3, path)
            send.assert_not_called()
            self.assertFalse(path.exists())
            self.assertEqual(output.getvalue().count("\n".join(["a", "b", "c"])), 3)

    def test_history_survives_restart_and_failed_send(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(chat, "send_google_chat") as send:
            path = Path(folder) / "history.db"
            with patch.object(chat.random, "choice", side_effect=lambda choices: choices[0]):
                send.side_effect = TimeoutError
                with self.assertRaises(TimeoutError):
                    chat.run(history=path)
                send.side_effect = None
                for _ in range(12):
                    chat.run(history=path)
            messages = [call.args[0] for call in send.call_args_list]
            self.assertEqual(messages[0], messages[1])
            self.assertEqual(len(set(messages)), 12)
            self.assertTrue(all(a != b for a, b in zip(messages[1].splitlines()[:3],
                                                       messages[2].splitlines()[:3])))

    def test_exhaustion_never_resends(self):
        with patch.object(chat, "OPENINGS", ()):
            with self.assertRaises(RuntimeError):
                chat.pick_message(set(), "", [])
