import unittest
from unittest.mock import patch

import requests

import send_chatbot as chat


class ChatTests(unittest.TestCase):
    def setUp(self):
        config = self.enterContext(patch.object(chat, "CHAT_CONFIG"))
        self.read = config.read_text
        self.read.return_value = '{"test_webhook_url":"test","prod_webhook_url":"prod"}'
        self.post = self.enterContext(patch.object(chat.requests, "post"))

    def test_send_to_test_group(self):
        chat.send_google_chat("精華")
        self.post.assert_called_once_with("test", json={"text": "精華"}, timeout=10)
        self.post.return_value.raise_for_status.assert_called_once_with()

    def test_missing_webhook_does_not_send(self):
        self.read.return_value = '{"prod_webhook_url":"prod"}'
        with self.assertRaisesRegex(ValueError, "test_webhook_url"):
            chat.send_google_chat("test")
        self.post.assert_not_called()

    def test_http_error_propagates(self):
        self.post.return_value.raise_for_status.side_effect = requests.HTTPError
        with self.assertRaises(requests.HTTPError):
            chat.send_google_chat("test")

    def test_timeout_does_not_retry(self):
        self.post.side_effect = requests.Timeout
        with self.assertRaises(requests.Timeout):
            chat.send_google_chat("test")
        self.post.assert_called_once()
