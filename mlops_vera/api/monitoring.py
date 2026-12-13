"""Monitoring of the API (Milestone 6): Prometheus metrics and the reports to the drift service.

`GET /metrics` gives Prometheus, besides the memory and CPU of the process:

- the requests per endpoint and status, and their duration (NFR-8: 300 ms for 95% of them);
- whether the model is loaded (NFR-9) and which version is served (NFR-10);
- the decisions: how many of each label, the distribution of the scores and the inference time.

The drift service (`monitoring/drift/`) compares the images with the training images. The API
sends it the backbone features and the score of every prediction, after answering the client: if
the drift service is slow or down, the API is not. The image itself is never sent (NFR-7).
"""

import json
import os
import time
from typing import TYPE_CHECKING
import urllib.error
import urllib.request

from loguru import logger
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING:  # importing it imports PyTorch, which the API only loads in the background
    from mlops_vera.modeling.predict import Prediction

# 0.3 s is the target of NFR-8, so the share of requests under it can be read from the buckets
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)

REQUESTS = Counter("vera_http_requests", "HTTP requests answered", ["handler", "method", "status"])
LATENCY = Histogram(
    "vera_http_request_duration_seconds",
    "Time to answer an HTTP request, upload included",
    ["handler"],
    buckets=LATENCY_BUCKETS,
)
IN_PROGRESS = Gauge("vera_http_requests_in_progress", "HTTP requests being answered")
MODEL_READY = Gauge("vera_model_ready", "1 once the model is loaded and the API can predict")
MODEL_INFO = Gauge("vera_model_info", "Version (Git commit) of the served model", ["version"])
PREDICTIONS = Counter("vera_predictions", "Images classified", ["label"])
SCORES = Histogram(
    "vera_prediction_score",
    "Probability that the image is AI-generated",
    buckets=[i / 20 for i in range(1, 21)],
)
INFERENCE = Histogram(
    "vera_inference_duration_seconds",
    "Time to decode and classify an image",
    buckets=LATENCY_BUCKETS,
)
DRIFT_REPORTS = Counter("vera_drift_reports", "Predictions sent to the drift service", ["outcome"])


class MetricsMiddleware:  # pylint: disable=too-few-public-methods  # an ASGI middleware
    """Count every request and time it, labelled by the endpoint that answered it.

    A request is timed until the client has the whole answer. The background tasks that run after
    it, such as the report to the drift service, are not part of it: a slow drift service must not
    look like a slow API (NFR-8).

    The endpoint is its path template, not the URL, so unknown URLs (404) count as `other` and
    cannot create a label each. A plain ASGI middleware, so the uploads still arrive as a stream.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        status = 500  # if the app fails before answering
        recorded = False

        def finish() -> None:
            nonlocal recorded
            if recorded:
                return
            recorded = True
            IN_PROGRESS.dec()
            handler = getattr(scope.get("route"), "path", "other")
            REQUESTS.labels(handler, scope["method"], str(status)).inc()
            LATENCY.labels(handler).observe(time.perf_counter() - start)

        async def send_and_record(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finish()  # the client has the whole answer

        IN_PROGRESS.inc()
        try:
            await self.app(scope, receive, send_and_record)
        finally:
            finish()  # if the app failed before answering


def metrics_response() -> Response:
    """Every metric, in the text format that Prometheus reads."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def record(prediction: "Prediction", seconds: float) -> None:
    """Count a prediction, with its score and the time it took."""
    PREDICTIONS.labels(prediction.label).inc()
    SCORES.observe(prediction.score)
    INFERENCE.observe(seconds)


class DriftReporter:  # pylint: disable=too-few-public-methods
    """Sends the features and the score of each prediction to the drift service.

    `DRIFT_URL` is the address of its `/observations` endpoint; without it, nothing is sent.
    """

    def __init__(self, url: str | None = None, timeout: float = 2.0):
        self.url = url if url is not None else os.getenv("DRIFT_URL", "")
        self.timeout = timeout

    def report(self, prediction: "Prediction") -> None:
        """Send one prediction. A failure is counted and logged, never raised."""
        if not self.url or prediction.features is None:
            return
        body = {"features": prediction.features.tolist(), "score": prediction.score}
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout):
                pass
        except (urllib.error.URLError, OSError) as err:  # HTTPError is a URLError too
            DRIFT_REPORTS.labels("failed").inc()
            logger.warning(f"The drift service did not get a prediction: {err}")
            return
        DRIFT_REPORTS.labels("sent").inc()
