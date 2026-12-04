"""Flask app serving the upload page and a JSON API for the detection service.

  GET  /              the upload page
  GET  /api/health    {"status": "ok", "model": ...}
  POST /api/predict   the image as the raw request body, or as a multipart form file field
                      named "image"; returns DetectionResult.to_dict() plus "heatmap", a PNG
                      data URL to lay over the image

  curl --data-binary @xray.png -H "Content-Type: image/png" localhost:8000/api/predict
  curl -F image=@xray.png localhost:8000/api/predict

`serve` runs Flask's built-in server bound to 127.0.0.1 by default, so only this machine can
reach it. For anything beyond local use, run `create_app(...)` under a production WSGI server.
"""

from __future__ import annotations

import threading
from importlib import resources
from pathlib import Path
from typing import Protocol

from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException

from ..inference import DetectionResult, InvalidImageError, data_url, heatmap_png

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_FIELD = "image"


class Detector(Protocol):
    model_name: str

    def detect(self, source: bytes | str | Path) -> DetectionResult: ...


def index_html() -> bytes:
    return (resources.files(__package__) / "static" / "index.html").read_bytes()


def _error(status: int, message: str) -> tuple[Response, int]:
    return jsonify(error=message), status


def _uploaded_bytes() -> bytes:
    """The image from a multipart form field, or else the raw request body."""
    upload = request.files.get(UPLOAD_FIELD)
    return upload.read() if upload is not None else request.get_data()


def create_app(detector: Detector, max_upload_bytes: int = MAX_UPLOAD_BYTES) -> Flask:
    """A Flask app bound to `detector` (application factory)."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max_upload_bytes
    # Grad-CAM hooks the shared model, so concurrent requests must not interleave inside it
    lock = threading.Lock()
    page = index_html()

    @app.get("/")
    @app.get("/index.html")
    def index() -> Response:
        return Response(page, mimetype="text/html")

    @app.get("/api/health")
    def health() -> Response:
        return jsonify(status="ok", model=detector.model_name)

    @app.post("/api/predict")
    def predict() -> Response | tuple[Response, int]:
        body = _uploaded_bytes()
        if not body:
            return _error(400, f"no image received; send the image bytes as the request body "
                               f"or as a form file field named {UPLOAD_FIELD!r}")
        try:
            with lock:
                result = detector.detect(body)
        except InvalidImageError as e:
            return _error(400, str(e))
        payload = result.to_dict()
        payload["heatmap"] = data_url(heatmap_png(result.evidence, result.lung_field))
        return jsonify(payload)

    @app.errorhandler(HTTPException)
    def http_error(e: HTTPException) -> tuple[Response, int]:
        if e.code == 413:
            return _error(413, f"image larger than {max_upload_bytes // (1024 * 1024)} MB")
        return _error(e.code or 500, (e.name or "error").lower())

    @app.after_request
    def no_sniff(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    return app


def serve(detector: Detector, host: str = "127.0.0.1", port: int = 8000) -> None:
    app = create_app(detector)
    print(f"Pneumonia detector ({detector.model_name}) at http://{host}:{port}  (Ctrl+C to stop)")
    app.run(host=host, port=port, threaded=True)
