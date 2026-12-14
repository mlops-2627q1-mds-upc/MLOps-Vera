"""REST API of the detector (FR-3): `POST /predict`, `GET /model`, `GET /health` and `GET /ready`.

`GET /metrics` is for Prometheus (Milestone 6, see `monitoring.py`).

Start it with `make api` and try it at http://localhost:8080/docs.

Importing PyTorch and loading CLIP take several seconds, so the model is loaded once, in the
background, while the API already answers: with a 503 error until it can predict (NFR-9). The
results of the model on the test split, which `GET /model` gives, are loaded with it. If either
cannot be loaded, the API keeps answering 503 and logs the cause.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import os
import subprocess
import time
import traceback
from typing import TYPE_CHECKING, Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from loguru import logger
from PIL import Image

from mlops_vera.api import monitoring
from mlops_vera.api.schemas import (
    ErrorResponse,
    ModelResponse,
    PredictionResponse,
    StatusResponse,
)
from mlops_vera.api.validation import (
    FORMATS,
    MAX_MEGABYTES,
    MAX_MEGAPIXELS,
    decode_image,
    read_upload,
)
from mlops_vera.config import METRICS_DIR, PROJ_ROOT

if TYPE_CHECKING:
    from mlops_vera.modeling.predict import Prediction, Predictor

DESCRIPTION = """Tells whether an image is a real photo or AI-generated.

Images are only processed in memory and never stored. The answer is an estimate, not a proof:
`GET /model` gives the results of the model on images it never saw, and the
[model card](https://github.com/mlops-2627q1-mds-upc/MLOps-Vera/blob/main/docs/model_card.md)
describes how often the model is right and its known limitations."""

# Results of the model on the held-out test split, written by the DVC stage `evaluate`
TEST_RESULTS_PATH = METRICS_DIR / "test_metrics.json"

# Errors of the endpoints, as documented at /docs
NOT_READY = {503: "The model is still loading, or it could not be loaded"}
BAD_UPLOAD = {
    400: "The image is damaged or incomplete",
    413: f"The file exceeds {MAX_MEGABYTES} MB, or the image exceeds {MAX_MEGAPIXELS} megapixels",
    415: "The file is not a JPEG, PNG or WEBP image",
}


def model_version() -> str:
    """Git commit of the release (NFR-10), with `-dirty` if the code has uncommitted changes.

    A Docker image does not contain the Git repository: there, `MODEL_VERSION` gives the commit.
    """
    if version := os.getenv("MODEL_VERSION"):
        return version
    command = ["git", "describe", "--always", "--dirty", "--exclude=*"]  # the commit, not a tag
    try:
        result = subprocess.run(command, cwd=PROJ_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):  # no Git, or not a repository
        return "unknown"
    return result.stdout.strip()


def load_predictor() -> "Predictor":
    """Load the trained model and check that it can classify an image."""
    # Not imported at the top: it takes seconds, and the API must already answer meanwhile
    from mlops_vera.modeling.predict import Predictor  # pylint: disable=import-outside-toplevel

    predictor = Predictor.load()
    predictor.predict(Image.new("RGB", (224, 224)))  # the first prediction is also the slowest
    return predictor


def describe_model(predictor: "Predictor", version: str) -> ModelResponse:
    """Answer of `GET /model`: the version and the threshold of the loaded model, and its results
    on the test split (NFR-10).

    The results must have been computed at the threshold of this model: otherwise they describe
    another one, e.g. after a training without `dvc repro` of the stage `evaluate`."""
    results = json.loads(TEST_RESULTS_PATH.read_text(encoding="utf-8"))
    description = ModelResponse(model_version=version, **results)
    if description.threshold != predictor.threshold:
        raise ValueError(
            f"{TEST_RESULTS_PATH.name} has the results of a model with the threshold "
            f"{description.threshold}, not {predictor.threshold}: run `dvc repro evaluate`"
        )
    return description


async def load_in_background(api: FastAPI) -> "Predictor":
    """Load the model in a thread, so the API can answer meanwhile, then its description, and log
    the result."""
    try:
        predictor = await run_in_threadpool(load_predictor)
        api.state.description = describe_model(predictor, api.version)
    except Exception:
        # Not logger.exception: it also prints the values of variables, such as access tokens
        logger.error(f"The model could not be loaded: answering 503\n{traceback.format_exc()}")
        raise
    logger.success("The model is loaded: ready to predict")
    monitoring.MODEL_READY.set(1)
    return predictor


@asynccontextmanager
async def lifespan(api: FastAPI):
    """Start loading the model when the API starts."""
    monitoring.MODEL_READY.set(0)
    api.state.drift = monitoring.DriftReporter()
    api.state.loading = asyncio.create_task(load_in_background(api))
    api.state.one_at_a_time = asyncio.Lock()
    yield
    # If it stops while loading: a thread cannot be interrupted, so let it finish
    await asyncio.gather(api.state.loading, return_exceptions=True)


async def get_predictor(request: Request) -> "Predictor":
    """The loaded model, or a 503 error if there is none (NFR-9)."""
    loading = request.app.state.loading
    if not loading.done():
        raise HTTPException(503, "The model is still loading: try again in a few seconds")
    if loading.exception():
        raise HTTPException(503, "The model could not be loaded")
    return loading.result()


def classify(predictor: "Predictor", upload: bytes) -> "Prediction":
    """Decode an upload and classify it."""
    start = time.perf_counter()
    prediction = predictor.predict(decode_image(upload))
    monitoring.record(prediction, time.perf_counter() - start)
    return prediction


def errors(descriptions: dict[int, str]) -> dict:
    """OpenAPI description of the errors of an endpoint."""
    return {
        code: {"model": ErrorResponse, "description": text} for code, text in descriptions.items()
    }


app = FastAPI(
    title="MLOps-Vera", description=DESCRIPTION, version=model_version(), lifespan=lifespan
)
app.add_middleware(monitoring.MetricsMiddleware)
monitoring.MODEL_INFO.labels(app.version).set(1)


@app.get("/health", summary="Is the service running?")
async def health() -> StatusResponse:
    """Liveness check: the service is running, even if it cannot predict yet."""
    return StatusResponse()


@app.get(
    "/ready",
    summary="Can it predict?",
    dependencies=[Depends(get_predictor)],
    responses=errors(NOT_READY),
)
async def ready() -> StatusResponse:
    """Readiness check: the model is loaded, so the service can predict."""
    return StatusResponse()


@app.get(
    "/model",
    summary="Which model answers, and how good is it?",
    dependencies=[Depends(get_predictor)],
    responses=errors(NOT_READY),
)
async def deployed_model(request: Request) -> ModelResponse:
    """The model that answers: its version and its threshold, as in every prediction, and how it
    did on the held-out test split, whose images it never saw (NFR-10). Each metric comes with
    its 95% confidence interval; the targets are those of the model card."""
    return request.app.state.description


@app.post(
    "/predict",
    summary="Is this image real or AI-generated?",
    responses=errors(BAD_UPLOAD | NOT_READY),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                f"image/{fmt.lower()}": {"schema": {"type": "string", "format": "binary"}}
                for fmt in FORMATS
            },
        }
    },
)
async def predict(
    request: Request,
    predictor: Annotated["Predictor", Depends(get_predictor)],
    background: BackgroundTasks,
) -> PredictionResponse:
    """Classify an image: the request body is the JPEG, PNG or WEBP file itself, not a form."""
    upload = await read_upload(request)
    # One image at a time: several large ones decoded together could fill the memory of the server
    async with request.app.state.one_at_a_time:
        prediction = await run_in_threadpool(classify, predictor, upload)
    # Sent to the drift service once the client has its answer
    background.add_task(request.app.state.drift.report, prediction)
    return PredictionResponse(**prediction.decision(), model_version=request.app.version)


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Metrics of the service, in the format of Prometheus (see `monitoring.py`)."""
    return monitoring.metrics_response()
