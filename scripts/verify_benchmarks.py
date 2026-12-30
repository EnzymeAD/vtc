"""Check the anonymous GitHub Pages response against the deployed artifact."""

import hashlib
import http.client
import time
from pathlib import Path

HOST = "enzymead.github.io"
PREFIX = "/vtc/benchmarks/"


def fetch(path):
    connection = http.client.HTTPSConnection(HOST, timeout=12)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"GitHub Pages returned HTTP {response.status} for {path}")
        return response.read()
    finally:
        connection.close()


def verify(root, attempts=10):
    # A deployment can reach different edges a few seconds apart. A query
    # specific to this content avoids comparing an old cached copy.
    for name in ("state.json", "index.html", "speedups.png"):
        data = (root / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        path = PREFIX + ("" if name == "index.html" else name)
        for attempt in range(attempts):
            try:
                if fetch(f"{path}?v={digest}") != data:
                    raise RuntimeError(f"Unexpected content at {path}")
                print(f"Verified https://{HOST}{path} ({len(data)} bytes)", flush=True)
                break
            except (RuntimeError, OSError, http.client.HTTPException):
                if attempt + 1 == attempts:
                    raise
                time.sleep(4)


if __name__ == "__main__":
    verify(Path("site/docs/benchmarks"))
