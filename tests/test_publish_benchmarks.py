"""CPU-only checks for the private benchmark publisher."""

import hashlib
import json
import unittest
from unittest.mock import patch

from scripts.publish_benchmarks import publish


class Publication(unittest.TestCase):
    def test_auth_only_does_not_write_or_download_data(self):
        with patch("scripts.publish_benchmarks.request", return_value=b'{"publisher":true}') as request:
            publish(None, "viewer", "uploader")
            request.assert_called_once()
            method, headers = request.call_args.args
            self.assertEqual(method, "POST")
            self.assertEqual(headers["X-VTC-Publish-Key"], "uploader")
            self.assertEqual(headers["OAI-Sites-Authorization"], "Bearer viewer")
            request.return_value = b"{}"
            with self.assertRaises(RuntimeError):
                publish(None, "viewer", "uploader")
        with self.assertRaises(RuntimeError):
            publish(None, "viewer", "")

    def test_private_publisher_verifies_the_readback(self):
        data = b"[]"
        receipt = json.dumps({"digest": hashlib.sha256(data).hexdigest(), "runs": 1})
        with patch("scripts.publish_benchmarks.request", side_effect=[receipt, data]) as request:
            publish(data, "access", "write")
            put, get = request.call_args_list
            self.assertEqual(put.args[0], "PUT")
            self.assertEqual(put.args[2], data)
            self.assertEqual(get.args[0], "GET")
            self.assertNotIn("X-VTC-Publish-Key", get.args[1])
        with patch("scripts.publish_benchmarks.request", side_effect=[receipt, b"other"]), self.assertRaises(RuntimeError):
            publish(data, "access", "write")
