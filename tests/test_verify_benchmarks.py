"""Public verification must catch redirects, stale content and failed deployments."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

from scripts.verify_benchmarks import fetch, verify


class Publication(unittest.TestCase):
    def test_anonymous_requests_never_follow_redirects(self):
        with patch("scripts.verify_benchmarks.http.client.HTTPSConnection") as connect:
            connection = connect.return_value
            connection.getresponse.return_value.status = 302
            with self.assertRaisesRegex(RuntimeError, "302"):
                fetch("/vtc/benchmarks/")
            connect.assert_called_once_with("enzymead.github.io", timeout=12)
            connection.request.assert_called_once_with("GET", "/vtc/benchmarks/")
            connection.close.assert_called_once()

    def test_pages_must_match_the_complete_deployment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, body in zip(("state.json", "index.html", "speedups.png"), (b"[]", b"html", b"png")):
                (root / name).write_bytes(body)
            with (
                patch("scripts.verify_benchmarks.fetch") as get,
                patch("scripts.verify_benchmarks.time.sleep") as pause,
            ):
                get.side_effect = [OSError(), b"stale", b"[]", b"html", b"png"]
                verify(root, attempts=3)
                self.assertEqual(pause.call_args_list, [call(4), call(4)])
                paths = [c.args[0].split("?")[0] for c in get.call_args_list[-3:]]
                self.assertEqual(
                    paths,
                    ["/vtc/benchmarks/state.json", "/vtc/benchmarks/", "/vtc/benchmarks/speedups.png"],
                )
                get.side_effect = [b"[]", b"html", b"wrong image"]
                with self.assertRaisesRegex(RuntimeError, "speedups.png"):
                    verify(root, attempts=1)
