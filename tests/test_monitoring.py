"""Tests of the monitoring of the API (Milestone 6): Prometheus metrics and the drift reports.

The API runs with a fake model, as in `test_api.py`. The drift service has its own tests, in its
own environment (`monitoring/drift/tests`).
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
from typing import ClassVar
from unittest.mock import create_autospec

from fastapi.testclient import TestClient
import numpy as np
from prometheus_client import REGISTRY
import pytest

from mlops_vera.api import app as api
from mlops_vera.api import monitoring
from mlops_vera.modeling.predict import Prediction, Predictor
from tests.test_api import DECISION, _file, _ready_once_loaded

FEATURES = np.arange(4, dtype=np.float32)


def _metric(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture(name="predictor")
def fixture_predictor(monkeypatch):
    """Fake model whose predictions carry backbone features, as the real ones do."""
    predictor = create_autospec(Predictor, instance=True)
    predictor.predict.return_value = Prediction(**DECISION, features=FEATURES)
    monkeypatch.setattr(api, "load_predictor", lambda: predictor)
    return predictor


@pytest.fixture(name="client")
def fixture_client(predictor, monkeypatch):  # pylint: disable=unused-argument
    monkeypatch.delenv("DRIFT_URL", raising=False)
    with TestClient(api.app) as client:
        assert _ready_once_loaded(client).status_code == 200
        yield client


def test_metrics_count_requests_by_endpoint_and_status(client):
    before = {
        status: _metric(
            "vera_http_requests_total", handler="/predict", method="POST", status=status
        )
        for status in ("200", "415")
    }
    client.post("/predict", content=_file("PNG"))
    client.post("/predict", content=b"not an image")
    client.get("/no/such/page")

    assert _metric(
        "vera_http_requests_total", handler="/predict", method="POST", status="200"
    ) == (before["200"] + 1)
    assert _metric(
        "vera_http_requests_total", handler="/predict", method="POST", status="415"
    ) == (before["415"] + 1)
    # Unknown URLs share one label, so they cannot create a time series each
    assert _metric("vera_http_requests_total", handler="other", method="GET", status="404") >= 1
    assert _metric("vera_http_request_duration_seconds_count", handler="/predict") >= 2


def test_metrics_describe_the_decisions_and_the_model(client):
    before = _metric("vera_predictions_total", label=DECISION["label"])
    client.post("/predict", content=_file("JPEG"))
    text = client.get("/metrics").text

    assert _metric("vera_predictions_total", label=DECISION["label"]) == before + 1
    assert _metric("vera_prediction_score_bucket", le="0.9") >= 1  # the fake score is 0.9
    assert _metric("vera_inference_duration_seconds_count") >= 1
    assert _metric("vera_model_ready") == 1
    assert _metric("vera_model_info", version=api.app.version) == 1
    assert "vera_http_requests_in_progress" in text


def test_metrics_are_not_in_the_documentation(client):
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_model_is_not_ready_until_it_loads(predictor, monkeypatch):
    loaded = threading.Event()
    monkeypatch.setattr(api, "load_predictor", lambda: loaded.wait(10) and predictor)
    with TestClient(api.app) as client:
        assert _metric("vera_model_ready") == 0
        loaded.set()
        _ready_once_loaded(client)
    assert _metric("vera_model_ready") == 1


class _Receiver(BaseHTTPRequestHandler):
    """Stands in for the drift service: keeps the bodies it receives."""

    bodies: ClassVar[list[dict]] = []

    def do_POST(self):  # pylint: disable=invalid-name  # name required by BaseHTTPRequestHandler
        """Keep the body and answer 202, as the drift service does."""
        length = int(self.headers["Content-Length"])
        self.bodies.append(json.loads(self.rfile.read(length)))
        self.send_response(202)
        self.end_headers()

    def log_message(self, *args):  # pylint: disable=arguments-differ
        """Quiet."""


@pytest.fixture(name="drift_service")
def fixture_drift_service():
    """URL of a fake drift service, and the bodies it received."""
    _Receiver.bodies = []
    server = HTTPServer(("127.0.0.1", 0), _Receiver)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/observations", _Receiver.bodies
    server.shutdown()


def test_predictions_are_sent_to_the_drift_service(predictor, drift_service, monkeypatch):  # pylint: disable=unused-argument
    url, bodies = drift_service
    monkeypatch.setenv("DRIFT_URL", url)
    before = _metric("vera_drift_reports_total", outcome="sent")
    with TestClient(api.app) as client:
        _ready_once_loaded(client)
        answer = client.post("/predict", content=_file("PNG"))

    assert answer.json() == DECISION | {"model_version": api.app.version}  # no features
    assert bodies == [{"features": FEATURES.tolist(), "score": DECISION["score"]}]
    assert _metric("vera_drift_reports_total", outcome="sent") == before + 1


def test_an_unreachable_drift_service_does_not_fail_the_prediction(predictor, monkeypatch):  # pylint: disable=unused-argument
    monkeypatch.setenv("DRIFT_URL", "http://127.0.0.1:9/observations")  # nothing listens
    before = _metric("vera_drift_reports_total", outcome="failed")
    with TestClient(api.app) as client:
        _ready_once_loaded(client)
        answer = client.post("/predict", content=_file("PNG"))

    assert answer.status_code == 200
    assert _metric("vera_drift_reports_total", outcome="failed") == before + 1


@pytest.mark.parametrize(
    ("url", "features"), [("", FEATURES), ("http://127.0.0.1:9/observations", None)]
)
def test_nothing_is_sent_without_a_url_or_features(url, features):
    before = sum(
        _metric("vera_drift_reports_total", outcome=outcome) for outcome in ("sent", "failed")
    )
    monitoring.DriftReporter(url).report(Prediction(**DECISION, features=features))
    after = sum(
        _metric("vera_drift_reports_total", outcome=outcome) for outcome in ("sent", "failed")
    )
    assert after == before
