"""Local web server with HTTP Range support for smooth MP4 streaming and scrubbing."""

from __future__ import annotations

import mimetypes
import os
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
OUTPUT_DIR = ROOT / "output"
HOST = "127.0.0.1"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        print(f"[{self.address_string()}] {format % args}", flush=True)

    def _resolve_file(self, raw_path: str) -> Path | None:
        rel = unquote(urlparse(raw_path).path)
        if rel in ("/", "/index.html"):
            return WEB_DIR / "index.html"
        if rel.startswith("/output/"):
            name = rel[len("/output/") :]
            target = (OUTPUT_DIR / name).resolve()
            if OUTPUT_DIR.resolve() in target.parents and target.is_file():
                return target
        return None

    def do_HEAD(self) -> None:
        self._serve(head_only=True)

    def do_GET(self) -> None:
        self._serve(head_only=False)

    def _serve(self, head_only: bool) -> None:
        path = self._resolve_file(self.path)
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        size = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix.lower() == ".mp4":
            ctype = "video/mp4"

        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = HTTPStatus.OK

        if range_header:
            m = RANGE_RE.match(range_header.strip())
            if m:
                s_str, e_str = m.groups()
                if s_str:
                    start = int(s_str)
                    end = min(int(e_str), size - 1) if e_str else size - 1
                elif e_str:
                    # suffix range bytes=-N
                    start = max(0, size - int(e_str))
                    end = size - 1
                else:
                    start, end = 0, size - 1
                if start >= size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        if head_only:
            return

        try:
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                chunk = 256 * 1024
                while remaining > 0:
                    data = f.read(min(chunk, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), RangeHandler)
    print(f"TARIKA ASCII gallery running at http://localhost:{PORT}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
