"""Upload page + JSON API for the detection service, on the standard library's HTTP server.

  GET  /              the upload page
  GET  /api/health    {"status": "ok", "model": ...}
  POST /api/predict   body = raw image bytes (PNG/JPEG/...); returns DetectionResult.to_dict()
                      plus "heatmap", a PNG data URL to lay over the image

Binds to 127.0.0.1 by default, so only this machine can reach it.
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Protocol

from ..inference import DetectionResult, InvalidImageError, data_url, heatmap_png

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class Detector(Protocol):
    model_name: str

    def detect(self, source: bytes | str | Path) -> DetectionResult: ...


def index_html() -> bytes:
    return (resources.files(__package__) / "static" / "index.html").read_bytes()


def make_handler(detector: Detector,
                 max_upload_bytes: int = MAX_UPLOAD_BYTES) -> type[BaseHTTPRequestHandler]:
    """A request-handler class bound to `detector`."""
    # Grad-CAM hooks the shared model, so concurrent requests must not interleave inside it
    lock = threading.Lock()
    page = index_html()

    class Handler(BaseHTTPRequestHandler):
        server_version = "PneumoniaDetector/1.0"

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, payload: dict[str, object]) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _error(self, status: HTTPStatus, message: str) -> None:
            self._json(status, {"error": message})

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self._json(HTTPStatus.OK, {"status": "ok", "model": detector.model_name})
            else:
                self._error(HTTPStatus.NOT_FOUND, "not found")

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            length_header = self.headers.get("Content-Length")
            if length_header is None or not length_header.isdigit():
                return self._error(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
            length = int(length_header)
            if length == 0:
                return self._error(HTTPStatus.BAD_REQUEST, "the request body is empty; send "
                                   "the image bytes")
            if length > max_upload_bytes:
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                   f"image larger than {max_upload_bytes // (1024 * 1024)} MB")
            body = self.rfile.read(length)
            try:
                with lock:
                    result = detector.detect(body)
            except InvalidImageError as e:
                return self._error(HTTPStatus.BAD_REQUEST, str(e))
            payload = result.to_dict()
            payload["heatmap"] = data_url(heatmap_png(result.evidence, result.lung_field))
            self._json(HTTPStatus.OK, payload)

        def log_message(self, format: str, *args: object) -> None:
            print(f"[server] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")

    return Handler


def create_server(detector: Detector, host: str = "127.0.0.1",
                  port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(detector))


def serve(detector: Detector, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = create_server(detector, host, port)
    print(f"Pneumonia detector ({detector.model_name}) at http://{host}:{server.server_port}  "
          "(Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
