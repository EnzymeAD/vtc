"""Upload measurements to the private dashboard and verify the stored bytes."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path

HOST = "vtc-bench.modal-2150.chatgpt.site"
PATH = "/api/benchmarks"


def request(method, headers, body=None):
    # Keep both credentials on this host. In particular, never follow redirects.
    connection = http.client.HTTPSConnection(HOST, timeout=45)
    try:
        connection.request(method, PATH, headers=headers, body=body)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Dashboard {method} returned HTTP {response.status}")
        return response.read()
    finally:
        connection.close()


def publish(data, token, key):
    if not token or not key:
        raise RuntimeError("Expected the private site's access token and publish key")
    access = {"OAI-Sites-Authorization": f"Bearer {token}"}
    write = {**access, "X-VTC-Publish-Key": key, "Content-Type": "application/json"}
    if data is None:
        if json.loads(request("POST", write)) != {"publisher": True}:
            raise RuntimeError("Unexpected response from the dashboard authentication check")
        print(f"Verified publisher credentials for https://{HOST}")
        return
    saved = json.loads(request("PUT", write, data))
    if saved["digest"] != hashlib.sha256(data).hexdigest() or request("GET", access) != data:
        raise RuntimeError("The hosted measurements differ from the local report")
    print(f"Verified {saved['runs']} runs at https://{HOST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth-only", action="store_true", help="check both credentials without writing data")
    args = parser.parse_args()
    publish(
        None if args.auth_only else Path("site/state.json").read_bytes(),
        os.environ["VTC_SITE_TOKEN"],
        os.environ["VTC_PUBLISH_KEY"],
    )
