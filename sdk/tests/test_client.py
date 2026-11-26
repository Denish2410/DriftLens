import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from driftlens_sdk import DriftLensClient


class _Handler(BaseHTTPRequestHandler):
    received: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.received.append((self.path, self.headers["X-API-Key"], body))
        self.send_response(202)
        self.end_headers()
        self.wfile.write(b'{"accepted": 1}')

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.received = []
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_batches_and_excludes_features(server):
    c = DriftLensClient(server, "dlk_test", 7, batch_size=2, exclude_features=["email"])
    c.log_prediction({"amount": 3, "email": "a@b.c"}, 1, probabilities=0.9)
    assert _Handler.received == []
    c.log_prediction({"amount": 4}, 0)
    path, key, body = _Handler.received[0]
    assert path == "/ingest/predictions" and key == "dlk_test"
    assert len(body["events"]) == 2 and "email" not in body["events"][0]["features"]


def test_label_and_context_manager_flush(server):
    with DriftLensClient(server, "k", 1) as c:
        pid = c.log_prediction({"x": 1}, 1)
    assert _Handler.received[0][2]["events"][0]["prediction_id"] == pid
    assert c.log_label(pid, 1)
    assert _Handler.received[1][0] == "/ingest/labels"


def test_failures_never_raise_by_default():
    c = DriftLensClient("http://127.0.0.1:9", "k", 1, timeout=0.2)
    c.log_prediction({"x": 1}, 1)
    assert c.flush() is None and c.dropped_events == 1
    strict = DriftLensClient("http://127.0.0.1:9", "k", 1, timeout=0.2, fail_silently=False)
    strict.log_prediction({"x": 1}, 1)
    with pytest.raises(OSError):
        strict.flush()


def test_rejects_non_http_urls():
    with pytest.raises(ValueError):
        DriftLensClient("file:///etc/passwd", "k", 1)
