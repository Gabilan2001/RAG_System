"""Ping the RAG API so Render free tier does not sleep after 15 minutes."""

import os
import sys
import urllib.error
import urllib.request

APP_URL = os.getenv("APP_URL", "http://localhost:5003").rstrip("/")
TIMEOUT_SECONDS = 30


def main() -> int:
    ping_url = f"{APP_URL}/"

    try:
        with urllib.request.urlopen(ping_url, timeout=TIMEOUT_SECONDS) as response:
            print(f"Keep-alive OK: {ping_url} (status {response.status})")
            return 0
    except urllib.error.URLError as exc:
        print(f"Keep-alive failed: {ping_url} ({exc})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
