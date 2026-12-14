"""End-to-end tests of the API: the real server with the trained model, called over HTTP.

Like the tests of `test_model.py`, they need the DVC artefacts and the CLIP weights, so they are
also marked `model`. They check that the API

- answers 503 from the start until the model is loaded (NFR-9);
- gives an uploaded image the same score as the training pipeline (FR-5), with the threshold and
  the version of the model (NFR-10);
- describes the model it serves with its results on the test split (NFR-10);
- answers invalid uploads with an error and keeps running (NFR-6), without logging them (NFR-7).
"""

import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import httpx2
import joblib
import numpy as np
import pandas as pd
import pytest

from mlops_vera.config import (
    CLASSIFIER_PATH,
    EMBEDDINGS_DIR,
    METRICS_DIR,
    RAW_DEFACTIFY_DIR,
    SPLITS_DIR,
)
from mlops_vera.modeling.predict import LABELS
from mlops_vera.modeling.train import load_split

ARTEFACTS = [CLASSIFIER_PATH, EMBEDDINGS_DIR / "val.npz", RAW_DEFACTIFY_DIR / "metadata.csv"]
pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        not all(p.exists() for p in ARTEFACTS), reason="model artefacts missing: dvc pull"
    ),
]

VERSION = "e2e-test"
START_TIMEOUT = 300  # seconds; about 10 are enough unless the CLIP weights must be downloaded


def _start_up(client: httpx2.Client, server: subprocess.Popen) -> list[tuple[int, int]]:
    """Wait for the API to be ready; returns the (/health, /ready) statuses it went through."""
    statuses = []
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline and server.poll() is None:
        time.sleep(0.05)
        try:
            health, ready = client.get("/health"), client.get("/ready")
        except httpx2.ConnectError:  # the server is not listening yet
            continue
        if (health.status_code, ready.status_code) not in statuses:
            statuses.append((health.status_code, ready.status_code))
        if ready.status_code == 200 or "could not be loaded" in ready.text:
            break
    return statuses


@pytest.fixture(name="api", scope="module")
def fixture_api(tmp_path_factory):
    """The API as `make api` starts it, on a free port: its HTTP client, start-up and log."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = tmp_path_factory.mktemp("api") / "server.log"
    command = [sys.executable, "-m", "uvicorn", "mlops_vera.api.app:app", "--port", str(port)]
    env = os.environ | {"MODEL_VERSION": VERSION}
    with (
        open(log, "wb") as output,
        subprocess.Popen(command, stdout=output, stderr=output, env=env) as server,
        httpx2.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client,
    ):
        try:
            yield SimpleNamespace(client=client, start_up=_start_up(client, server), log=log)
        finally:
            server.terminate()


def test_answers_503_until_the_model_is_loaded(api):
    assert api.start_up == [(200, 503), (200, 200)], api.log.read_text(encoding="utf-8")


def test_predictions_match_the_training_pipeline(api):
    val = pd.read_csv(SPLITS_DIR / "val.csv")
    rows = val.groupby("label_b").head(3).index  # 3 real photos and 3 images of each generator
    X, _, _ = load_split(EMBEDDINGS_DIR, "val")
    bundle = joblib.load(CLASSIFIER_PATH)
    scores = bundle["model"].predict_proba(X)[rows, 1]

    uploads = [(RAW_DEFACTIFY_DIR / file).read_bytes() for file in val["file"][rows]]
    answers = [api.client.post("/predict", content=upload).json() for upload in uploads]

    np.testing.assert_allclose([a["score"] for a in answers], scores, atol=1e-4)
    assert [a["label"] for a in answers] == [LABELS[int(s >= bundle["threshold"])] for s in scores]
    assert {a["threshold"] for a in answers} == {bundle["threshold"]}
    assert {a["model_version"] for a in answers} == {VERSION}


def test_describes_the_model_with_its_results_on_the_test_split(api):
    published = json.loads((METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    answer = api.client.get("/model")

    assert answer.status_code == 200
    assert answer.json() == {"model_version": VERSION} | published
    assert published["threshold"] == joblib.load(CLASSIFIER_PATH)["threshold"]


def test_invalid_uploads_get_an_error_and_the_service_keeps_running(api):
    photo = (RAW_DEFACTIFY_DIR / pd.read_csv(SPLITS_DIR / "val.csv")["file"][0]).read_bytes()
    invalid = {
        400: photo[: len(photo) // 2] + b"upload content",
        413: photo + bytes(10 * 1024**2),
        415: b"upload content",
    }
    for status, upload in invalid.items():
        answer = api.client.post("/predict", content=upload)
        assert (answer.status_code, list(answer.json())) == (status, ["detail"])

    assert api.client.get("/ready").status_code == 200
    assert api.client.post("/predict", content=photo).status_code == 200
    log = api.log.read_text(encoding="utf-8")
    assert "upload content" not in log and "Traceback" not in log
