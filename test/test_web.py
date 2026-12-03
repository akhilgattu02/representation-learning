import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from simclr_cxr.domain import Region
from simclr_cxr.inference import DetectionResult, InvalidImageError
from simclr_cxr.web import create_server, make_handler, serve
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
            raise InvalidImageError("not a readable image: bad")
        return _result()


@pytest.fixture
def running():
    detector = FakeDetector()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(detector, max_upload_bytes=1000))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield detector, server.server_port
    server.shutdown()
    server.server_close()


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, response.getheader("Content-Type"), data


def test_index_page_and_health(running):
    _, port = running
    status, ctype, body = _request(port, "GET", "/")
    assert status == 200 and ctype.startswith("text/html") and b"pneumonia" in body
    assert _request(port, "GET", "/index.html")[0] == 200
    status, _, body = _request(port, "GET", "/api/health")
    assert status == 200 and json.loads(body) == {"status": "ok", "model": "fake"}
    assert _request(port, "GET", "/nope")[0] == 404


def test_predict_returns_result_and_heatmap(running):
    detector, port = running
    status, ctype, body = _request(port, "POST", "/api/predict", body=b"img-bytes",
                                   headers={"Content-Type": "image/png"})
    payload = json.loads(body)
    assert status == 200 and ctype == "application/json"
    assert detector.seen == [b"img-bytes"]
    assert payload["probability_pneumonia"] == 0.87 and payload["label"] == "pneumonia"
    assert payload["warnings"] == ["check me"] and payload["grid_size"] == 64
    assert payload["heatmap"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("path, body, headers, status, message", [
    ("/api/other", b"x", {}, 404, "not found"),
    ("/api/predict", b"", {}, 400, "empty"),
    ("/api/predict", b"x" * 1001, {}, 413, "larger than"),
    ("/api/predict", b"bad", {}, 400, "not a readable image"),
])
def test_predict_errors(running, path, body, headers, status, message):
    _, port = running
    got, _, data = _request(port, "POST", path, body=body, headers=headers)
    assert got == status and message in json.loads(data)["error"]


def test_predict_requires_content_length(running):
    _, port = running
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/api/predict")
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 411 and "Content-Length" in json.loads(response.read())["error"]
    conn.close()


def test_create_server_and_serve_stop_cleanly(monkeypatch, capsys):
    server = create_server(FakeDetector(), port=0)
    assert server.server_address[0] == "127.0.0.1"
    server.server_close()

    def interrupted(self, poll_interval=0.5):
        raise KeyboardInterrupt

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", interrupted)
    serve(FakeDetector(), port=0)
    assert "Pneumonia detector (fake) at http://127.0.0.1:" in capsys.readouterr().out


def test_index_html_is_packaged():
    page = server_module.index_html().decode()
    assert "/api/predict" in page and "textContent" in page and "innerHTML" not in page
