"""Tests of the REST API with a fake model, so they need neither CLIP weights nor DVC data.

`test_api_e2e.py` tests the real server with the real model.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import itertools
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from unittest.mock import Mock, create_autospec
import zlib

from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from mlops_vera.api import app as api
from mlops_vera.api.schemas import PredictionResponse
from mlops_vera.api.validation import FORMATS, read_upload
from mlops_vera.modeling.predict import LABELS, Prediction, Predictor

MB = 1024**2
DECISION = {"label": "ai_generated", "score": 0.9, "threshold": 0.57}


def _fake_predictor() -> Mock:
    """Model with the interface of `Predictor` that always takes the same decision."""
    predictor = create_autospec(Predictor, instance=True)
    predictor.predict.return_value = Prediction(**DECISION)
    return predictor


def _file(fmt: str) -> bytes:
    """Image file of noise, so every part of it is needed to decode it."""
    pixels = np.random.default_rng(0).integers(0, 256, (40, 48, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format=fmt)
    return buf.getvalue()


def _ready_once_loaded(client: TestClient):
    """Answer of `/ready` when the API has finished loading the model, successfully or not."""
    deadline = time.monotonic() + 10
    while "still loading" in (answer := client.get("/ready")).text and time.monotonic() < deadline:
        time.sleep(0.01)
    return answer


@pytest.fixture(name="predictor")
def fixture_predictor(monkeypatch) -> Mock:
    """Fake model, which the API loads instead of the real one."""
    predictor = _fake_predictor()
    monkeypatch.setattr(api, "load_predictor", lambda: predictor)
    return predictor


@pytest.fixture(name="client")
def fixture_client(predictor):  # pylint: disable=unused-argument  # it must be in place first
    """Client of an API that has loaded the fake model."""
    with TestClient(api.app) as client:
        assert _ready_once_loaded(client).status_code == 200
        yield client


# ------------------------------------------------------------------ starting up (NFR-9)


def test_answers_503_while_the_model_loads(predictor, monkeypatch):
    loaded = threading.Event()
    monkeypatch.setattr(api, "load_predictor", lambda: loaded.wait(10) and predictor)
    with TestClient(api.app) as client:
        health = client.get("/health")
        early = [client.get("/ready"), client.post("/predict", content=b"not even an image")]
        loaded.set()
        late = [_ready_once_loaded(client), client.post("/predict", content=_file("PNG"))]

    assert (health.status_code, health.json()) == (200, {"status": "ok"})
    assert [answer.status_code for answer in early] == [503, 503]
    assert all("still loading" in answer.json()["detail"] for answer in early)
    assert [answer.status_code for answer in late] == [200, 200]


def _missing_model():
    raise FileNotFoundError("no models/classifier.joblib")


def _broken_model():
    predictor = _fake_predictor()
    predictor.predict.side_effect = RuntimeError("cannot classify")
    return predictor


@pytest.mark.parametrize(
    ("load", "cause"),
    [(_missing_model, "no models/classifier.joblib"), (_broken_model, "cannot classify")],
)
def test_answers_503_if_the_model_does_not_work(monkeypatch, capsys, load, cause):
    monkeypatch.setattr(Predictor, "load", load)
    with TestClient(api.app) as client:
        answers = [_ready_once_loaded(client), client.post("/predict", content=_file("PNG"))]
        health = client.get("/health")

    assert [answer.status_code for answer in answers] == [503, 503]
    assert all(a.json() == {"detail": "The model could not be loaded"} for a in answers)
    assert health.status_code == 200
    assert cause in capsys.readouterr().out  # the log has the cause, which clients do not see


def test_load_predictor_tries_the_model_before_serving_it(monkeypatch):
    predictor = _fake_predictor()
    monkeypatch.setattr(Predictor, "load", lambda: predictor)
    assert api.load_predictor() is predictor
    predictor.predict.assert_called_once()


def test_api_starts_without_waiting_for_pytorch():
    # Otherwise clients could not even connect during the seconds that importing it takes
    code = "import sys, mlops_vera.api.app; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# ------------------------------------------------------------------ predictions


@pytest.mark.parametrize("fmt", FORMATS)
def test_predict_returns_the_decision_and_what_it_depends_on(client, predictor, fmt):
    answer = client.post("/predict", content=_file(fmt))
    assert answer.status_code == 200
    assert answer.json() == DECISION | {"model_version": api.app.version}
    with Image.open(io.BytesIO(_file(fmt))) as image:
        np.testing.assert_array_equal(predictor.predict.call_args.args[0], image)


def test_predicts_one_image_at_a_time_without_blocking_the_health_check(client, predictor):
    running, started, finish = [], threading.Event(), threading.Event()

    def slow_predict(image: Image.Image) -> Prediction:
        running.append(image)
        started.set()
        assert finish.wait(5), "the health check had to wait for the prediction"
        running.pop()
        return Prediction(**DECISION)

    predictor.predict.side_effect = slow_predict
    with ThreadPoolExecutor() as pool:
        answers = [pool.submit(client.post, "/predict", content=_file("PNG")) for _ in range(3)]
        assert started.wait(5)
        assert client.get("/health").status_code == 200
        time.sleep(0.2)  # enough for the other two to start as well, if they could
        at_once = len(running)
        finish.set()
        assert [answer.result().status_code for answer in answers] == [200] * 3
    assert at_once == 1


def test_uploads_are_never_written_to_disk(client, monkeypatch):
    def refuse(path, *_args, **_kwargs):
        raise AssertionError(f"opened {path}")

    upload = _file("PNG") + bytes(5 * MB)  # web frameworks often put large uploads in temp files
    monkeypatch.setattr("builtins.open", refuse)
    monkeypatch.setattr(os, "open", refuse)  # what `tempfile` uses
    assert client.post("/predict", content=upload).status_code == 200


# ------------------------------------------------------------------ invalid uploads (FR-4, NFR-6)


@pytest.mark.parametrize(
    ("upload", "status", "reason"),
    [
        pytest.param(b"", 415, "JPEG, PNG or WEBP", id="empty"),
        pytest.param(b"not an image", 415, "JPEG, PNG or WEBP", id="text"),
        pytest.param(_file("GIF"), 415, "JPEG, PNG or WEBP", id="other image format"),
        *(
            pytest.param(_file(fmt)[:size], 400, "damaged or incomplete", id=f"{fmt} {name}")
            for fmt in FORMATS
            for name, size in (("cut in its header", 14), ("cut in its pixels", -500))
        ),
    ],
)
def test_invalid_uploads_get_a_clear_error(client, predictor, upload, status, reason):
    answer = client.post("/predict", content=upload)
    assert answer.status_code == status
    assert reason in answer.json()["detail"]
    predictor.predict.assert_not_called()
    assert client.post("/predict", content=_file("PNG")).status_code == 200  # still working


def test_type_is_read_from_the_file_not_from_what_the_client_says(client):
    png = client.post("/predict", content=_file("PNG"), headers={"Content-Type": "text/plain"})
    gif = client.post("/predict", content=_file("GIF"), headers={"Content-Type": "image/png"})
    assert (png.status_code, gif.status_code) == (200, 415)


def test_form_uploads_are_explained(client):
    answer = client.post("/predict", files={"file": ("photo.png", _file("PNG"), "image/png")})
    assert answer.status_code == 415
    assert "not a form" in answer.json()["detail"]


def test_files_up_to_10_mb_are_accepted(client):
    upload = _file("PNG")
    upload += bytes(10 * MB - len(upload))  # decoders ignore what follows the image
    assert client.post("/predict", content=upload).status_code == 200
    answer = client.post("/predict", content=upload + b"\0")
    assert answer.status_code == 413
    assert "larger than 10 MB" in answer.json()["detail"]


@pytest.mark.parametrize("size", [(8_192, 6_144), (10_000, 5_200)], ids=["50 MP phone", "limit"])
def test_images_up_to_52_megapixels_are_accepted(client, predictor, size):
    buf = io.BytesIO()
    Image.new("1", size).save(buf, format="PNG")
    assert client.post("/predict", content=buf.getvalue()).status_code == 200
    assert predictor.predict.call_args.args[0].size == size


@pytest.mark.parametrize("size", [(10_000, 5_201), (60_000, 60_000)])
def test_larger_images_are_refused_before_decoding(client, size):
    # A PNG file that ends where its pixels should start: trying to decode it would give a 400
    header = b"IHDR" + struct.pack(">IIBBBBB", *size, 8, 2, 0, 0, 0)
    upload = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + header
    upload += struct.pack(">I", zlib.crc32(header)) + struct.pack(">I", 1000) + b"IDAT"
    answer = client.post("/predict", content=upload)
    assert answer.status_code == 413
    assert "more than 52 megapixels" in answer.json()["detail"]


def _error_while_reading(messages) -> HTTPException:
    """Error of `read_upload` on a request whose body arrives in these ASGI messages."""

    async def receive():
        return next(messages)

    with pytest.raises(HTTPException) as error:
        asyncio.run(read_upload(Request({"type": "http"}, receive)))
    return error.value


def test_a_too_large_upload_is_not_read_to_the_end():
    chunks = itertools.repeat({"type": "http.request", "body": bytes(MB), "more_body": True}, 100)
    assert _error_while_reading(chunks).status_code == 413
    assert len(list(chunks)) == 100 - 11


def test_an_interrupted_upload_is_not_a_server_error():
    start = {"type": "http.request", "body": _file("PNG")[:100], "more_body": True}
    assert _error_while_reading(iter([start, {"type": "http.disconnect"}])).status_code == 400


# ------------------------------------------------------------------ documentation and version


def test_docs_describe_every_endpoint_and_its_errors(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths["/health"]["get"]["responses"]) == {"200"}
    assert set(paths["/ready"]["get"]["responses"]) == {"200", "503"}
    predict = paths["/predict"]["post"]
    assert set(predict["responses"]) == {"200", "400", "413", "415", "503"}
    assert set(predict["requestBody"]["content"]) == {"image/jpeg", "image/png", "image/webp"}


def test_documented_example_and_labels_match_the_model():
    fields = PredictionResponse.model_json_schema()["properties"]
    PredictionResponse(**{name: field["examples"][0] for name, field in fields.items()})
    assert tuple(fields["label"]["enum"]) == LABELS


@pytest.fixture(name="project")
def fixture_project(tmp_path, monkeypatch) -> Path:
    """Empty folder in the place of the project, without the Git settings of the developer."""
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)  # in a Git hook, they make every command act on this repository
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "none"))
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    monkeypatch.setattr(api, "PROJ_ROOT", tmp_path)
    return tmp_path


def test_model_version_is_the_git_commit(project):
    def git(*args: str) -> str:
        command = ["git", "-c", "user.name=Vera", "-c", "user.email=vera@example.com", *args]
        result = subprocess.run(command, cwd=project, check=True, capture_output=True, text=True)
        return result.stdout.strip()

    git("init")
    (project / "code.py").write_text("release")
    git("add", "code.py")
    git("commit", "-m", "release")
    git("tag", "-a", "v1", "-m", "v1")

    commit = git("rev-parse", "--short", "HEAD")
    assert api.model_version() == commit
    (project / "code.py").write_text("changed")
    assert api.model_version() == f"{commit}-dirty"


def test_model_version_without_a_git_repository(project, monkeypatch):
    assert api.model_version() == "unknown"
    monkeypatch.setenv("PATH", str(project))  # nor Git itself
    assert api.model_version() == "unknown"
    monkeypatch.setenv("MODEL_VERSION", "b818d14")
    assert api.model_version() == "b818d14"
