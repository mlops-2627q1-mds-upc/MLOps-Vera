"""Drift service (Milestone 6): Alibi Detect on the images that the API classifies.

For every prediction, the API sends the backbone features of the image and its score to
`POST /observations` (never the image). The service keeps the last `window` of them, in memory
only, and every `check_every` new ones compares the window with the reference that the DVC stage
`drift_reference` built (`models/drift_reference.npz`):

- **feature drift**: are the images different from the training images? A Kolmogorov-Smirnov
  test on each principal component of the features (`KSDrift`, with a Bonferroni correction);
- **prediction drift**: does the model answer differently? A KS test on the scores, against the
  scores of the validation split.

The results are Prometheus metrics, at `GET /metrics` (see `monitoring/prometheus/alerts.yml`),
and the last check is also at `GET /status`. A separate service, because Alibi Detect needs
numpy < 2 and the package of the API numpy >= 2; it also means that a failure here never stops
the API from answering.

Settings come from the reference (that is, from `params.yaml`); the environment variables
`DRIFT_REFERENCE`, `DRIFT_WINDOW`, `DRIFT_CHECK_EVERY` and `DRIFT_P_VAL` override them.
"""

from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
import os
import threading
import time

from alibi_detect.cd import KSDrift
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field
from starlette.responses import Response

DEFAULT_REFERENCE = "/app/drift_reference.npz"
TESTS = ("features", "scores")

OBSERVATIONS = Counter("vera_drift_observations", "Predictions received from the API")
CHECKS = Counter("vera_drift_checks", "Drift checks run")
WINDOW = Gauge("vera_drift_window_observations", "Predictions in the window that is checked")
DETECTED = Gauge("vera_drift_detected", "1 if the last check found drift", ["test"])
P_VALUE = Gauge("vera_drift_p_value", "Smallest p-value of the last check", ["test"])
THRESHOLD = Gauge(
    "vera_drift_threshold", "p-value under which a test finds drift (Bonferroni)", ["test"]
)
DISTANCE = Gauge("vera_drift_distance", "Largest KS distance of the last check", ["test"])
DRIFTED = Gauge(
    "vera_drift_drifted_components", "Principal components with drift in the last check"
)
AI_SHARE = Gauge(
    "vera_drift_ai_share", "Share of AI-generated decisions", ["sample"]
)  # sample: window or reference
LAST_CHECK = Gauge("vera_drift_last_check_timestamp_seconds", "Time of the last check")


@dataclass(frozen=True)
class Settings:
    """How much is checked, how often, and how strictly."""

    window: int
    check_every: int
    p_val: float


def load_reference(path: str) -> dict[str, np.ndarray]:
    """Arrays written by the DVC stage `drift_reference`."""
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def settings_from(reference: dict[str, np.ndarray]) -> Settings:
    """Settings of the reference, unless an environment variable overrides them."""
    return Settings(
        window=int(os.getenv("DRIFT_WINDOW", reference["window"])),
        check_every=int(os.getenv("DRIFT_CHECK_EVERY", reference["check_every"])),
        p_val=float(os.getenv("DRIFT_P_VAL", reference["p_val"])),
    )


class DriftMonitor:
    """Window of the last predictions, and the two KS detectors that check it."""

    def __init__(self, reference: dict[str, np.ndarray], settings: Settings):
        self.settings = settings
        self.mean = reference["pca_mean"]
        self.components = reference["pca_components"]
        self.threshold = float(reference["threshold"])
        self.detectors = {
            "features": KSDrift(reference["x_ref"], p_val=settings.p_val, correction="bonferroni"),
            "scores": KSDrift(reference["score_ref"].reshape(-1, 1), p_val=settings.p_val),
        }
        self.features: deque[np.ndarray] = deque(maxlen=settings.window)
        self.scores: deque[float] = deque(maxlen=settings.window)
        self.since_check = 0
        self.last: dict | None = None
        self.lock = threading.Lock()
        AI_SHARE.labels("reference").set(float(np.mean(reference["score_ref"] >= self.threshold)))
        for test in TESTS:
            THRESHOLD.labels(test).set(
                settings.p_val / (len(self.components) if test == "features" else 1)
            )

    @property
    def n_features(self) -> int:
        """Number of backbone features that the API must send."""
        return len(self.mean)

    def project(self, features: np.ndarray) -> np.ndarray:
        """Backbone features -> principal components, as in the reference."""
        return ((features - self.mean) @ self.components.T).astype(np.float32)

    def add(self, features: list[float], score: float) -> dict | None:
        """Add one prediction; check the window if it is time, and return that check."""
        with self.lock:
            self.features.append(self.project(np.asarray(features, dtype=np.float32)))
            self.scores.append(score)
            self.since_check += 1
            OBSERVATIONS.inc()
            WINDOW.set(len(self.scores))
            full = len(self.scores) == self.settings.window
            if not full or self.since_check < self.settings.check_every:
                return None
            self.since_check = 0
            window = np.stack(self.features), np.asarray(self.scores, dtype=np.float32)
        return self.check(*window)

    def check(self, features: np.ndarray, scores: np.ndarray) -> dict:
        """Run both tests on a window and publish the results."""
        results = {
            "features": self.detectors["features"].predict(features)["data"],
            "scores": self.detectors["scores"].predict(scores.reshape(-1, 1))["data"],
        }
        summary = {"time": time.time(), "window": len(scores)}
        for test, data in results.items():
            p_values = np.atleast_1d(data["p_val"])
            summary[test] = {
                "drift": bool(data["is_drift"]),
                "p_value": float(p_values.min()),
                "threshold": float(data["threshold"]),
                "distance": float(np.atleast_1d(data["distance"]).max()),
            }
            DETECTED.labels(test).set(summary[test]["drift"])
            P_VALUE.labels(test).set(summary[test]["p_value"])
            DISTANCE.labels(test).set(summary[test]["distance"])
        drifted = int(
            np.sum(np.atleast_1d(results["features"]["p_val"]) < results["features"]["threshold"])
        )
        summary["features"]["drifted_components"] = drifted
        summary["ai_share"] = float(np.mean(scores >= self.threshold))
        DRIFTED.set(drifted)
        AI_SHARE.labels("window").set(summary["ai_share"])
        CHECKS.inc()
        LAST_CHECK.set(summary["time"])
        self.last = summary
        return summary


class Observation(BaseModel):
    """One prediction of the API: what it saw, and what it answered."""

    features: list[float] = Field(description="Backbone features of the image")
    score: float = Field(ge=0, le=1, description="Probability that the image is AI-generated")


@asynccontextmanager
async def lifespan(api: FastAPI):
    """Load the reference once, at start-up."""
    reference = load_reference(os.getenv("DRIFT_REFERENCE", DEFAULT_REFERENCE))
    api.state.monitor = DriftMonitor(reference, settings_from(reference))
    yield


app = FastAPI(title="MLOps-Vera drift service", lifespan=lifespan)


@app.post("/observations", status_code=202)
def observe(observation: Observation, request: Request) -> dict:
    """Add one prediction of the API to the window."""
    monitor: DriftMonitor = request.app.state.monitor
    if len(observation.features) != monitor.n_features:
        raise HTTPException(422, f"Expected {monitor.n_features} features")
    checked = monitor.add(observation.features, observation.score)
    return {"checked": checked is not None}


@app.get("/status")
def status(request: Request) -> dict:
    """Settings, size of the window and the last check (null before the window is full)."""
    monitor: DriftMonitor = request.app.state.monitor
    return {
        "settings": vars(monitor.settings),
        "window": len(monitor.scores),
        "last_check": monitor.last,
    }


@app.get("/health")
def health() -> dict:
    """The service is running and has its reference."""
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Metrics in the format of Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
