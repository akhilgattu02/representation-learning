import io

import numpy as np
import pytest
from flask import Flask

from simclr_cxr.domain import Region
from simclr_cxr.inference import DetectionResult, InvalidImageError
from simclr_cxr.web import create_app, serve
from simclr_cxr.web import server as server_module


def _result() -> DetectionResult:
    lungs = np.zeros((64, 64), dtype=bool)
    lungs[10:50, 5:25] = True
    cam = np.zeros((64, 64), dtype=np.float32)
    cam[30:40, 8:18] = 1.0
    region = Region("right lower zone", (8, 30, 18, 40), 0.02, 1.0,
                    contours=(((8.0, 30.0), (18.0, 30.0), (18.0, 40.0), (8.0, 30.0)),))
    return DetectionResult(probability=0.87, threshold=0.5, probabilities=np.array([0.13, 0.87]),
                           regions=(region,), lung_field=lungs, evidence=cam,
                           evidence_in_lungs=1.0, warnings=("check me",), model="fake",
                           grid_size=64, model_image=np.zeros((64, 64), np.uint8))


class FakeDetector:
    model_name = "fake"

    def __init__(self):
        self.seen: list[bytes] = []

    def detect(self, source):
        self.seen.append(source)
        if source == b"bad":
            raise InvalidImageError("not a readable image file (PNG, JPEG, ...)")
        return _result()


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def client(detector):
    return create_app(detector, max_upload_bytes=1000).test_client()


def test_index_page_and_health(client):
    page = client.get("/")
    assert page.status_code == 200 and page.mimetype == "text/html"
    assert b"pneumonia" in page.data and page.headers["X-Content-Type-Options"] == "nosniff"
    assert client.get("/index.html").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200 and health.get_json() == {"status": "ok", "model": "fake"}


def test_predict_from_raw_body(client, detector):
    response = client.post("/api/predict", data=b"img-bytes", content_type="image/png")
    payload = response.get_json()
    assert response.status_code == 200 and response.mimetype == "application/json"
    assert detector.seen == [b"img-bytes"]
    assert payload["probability_pneumonia"] == 0.87 and payload["label"] == "pneumonia"
    assert payload["warnings"] == ["check me"] and payload["grid_size"] == 64
    assert payload["heatmap"].startswith("data:image/png;base64,")


def test_predict_from_multipart_form(client, detector):
    response = client.post("/api/predict", data={"image": (io.BytesIO(b"form-bytes"), "x.png")},
                           content_type="multipart/form-data")
    assert response.status_code == 200 and detector.seen == [b"form-bytes"]


@pytest.mark.parametrize("method, path, body, status, message", [
    ("get", "/nope", None, 404, "not found"),
    ("post", "/api/other", b"x", 404, "not found"),
    ("get", "/api/predict", None, 405, "method not allowed"),
    ("post", "/api/predict", b"", 400, "no image received"),
    ("post", "/api/predict", b"x" * 1001, 413, "larger than"),
    ("post", "/api/predict", b"bad", 400, "not a readable image"),
])
def test_errors_are_json(client, method, path, body, status, message):
    response = getattr(client, method)(path, data=body)
    assert response.status_code == status and message in response.get_json()["error"]


def test_serve_runs_flask_on_localhost(monkeypatch, capsys):
    calls = {}
    monkeypatch.setattr(Flask, "run", lambda self, **kw: calls.update(kw))
    serve(FakeDetector(), port=8123)
    assert calls == {"host": "127.0.0.1", "port": 8123, "threaded": True}
    assert "Pneumonia detector (fake) at http://127.0.0.1:8123" in capsys.readouterr().out


def test_index_html_is_packaged():
    page = server_module.index_html().decode()
    assert "/api/predict" in page and "textContent" in page and "innerHTML" not in page
