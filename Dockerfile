# syntax=docker/dockerfile:1
#
# Image of the prediction service (FR-3): the REST API, with the trained classifier, its results on
# the test split and the CLIP weights inside, so a container answers without reaching GitHub,
# DagsHub or the Hugging Face Hub.
#
# Build it from the repository root, after `dvc pull models/classifier.joblib`:
#
#   docker build --build-arg MODEL_VERSION=$(git rev-parse --short HEAD) -t mlops-vera .
#   docker run -p 8080:8080 mlops-vera        # then http://localhost:8080/docs
#
# or with `make docker-build` and `make docker-up`, which use docker-compose.yml.

ARG PYTHON_VERSION=3.12

# ---- 1. The virtual environment, installed with uv from uv.lock -------------------------------
FROM python:${PYTHON_VERSION}-slim AS venv

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Only the package's own dependencies, at the versions of uv.lock: not the `dev` and `pipeline`
# groups (pytest, DVC, Great Expectations...). This layer only reads the two lock files, so it
# is rebuilt only when the dependencies change, not on every change of the code.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups --no-install-project


# ---- 2. The weights of the frozen CLIP encoder, from the Hugging Face Hub ---------------------
FROM venv AS weights

# The open_clip model of `clip_vit_b_32` (CLIP_BACKBONES in mlops_vera/modeling/embed.py). If
# they ever differ, the check of the last stage fails, as the container cannot download weights.
ARG CLIP_ARCH=ViT-B-32-quickgelu
ARG CLIP_PRETRAINED=openai
ENV HF_HOME=/opt/huggingface
RUN /app/.venv/bin/python -c \
    "import open_clip; open_clip.create_model('${CLIP_ARCH}', pretrained='${CLIP_PRETRAINED}')"


# ---- 3. The service: the environment, the weights, the code and the model --------------------
FROM python:${PYTHON_VERSION}-slim AS service

# Runs as a user without privileges, which can read the application but not change it
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin vera

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/huggingface \
    HF_HUB_OFFLINE=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app

# From the least to the most often changed, so a change of the code reuses the layers above it
COPY --from=venv /app/.venv /app/.venv
COPY --from=weights /opt/huggingface /opt/huggingface
COPY params.yaml ./
COPY mlops_vera ./mlops_vera
COPY models/classifier.joblib ./models/
COPY reports/metrics/test_metrics.json ./reports/metrics/

# Fail the build, rather than the start of a container, if the model cannot be loaded offline or
# if the test results that GET /model serves are not those of this model
RUN python -c "from mlops_vera.api.app import describe_model, load_predictor; describe_model(load_predictor(), 'build')"

# The Git commit of the release, which every answer reports (NFR-10). Set last: it changes with
# every commit, and the layers after it are rebuilt whenever it changes.
ARG MODEL_VERSION=unknown
ENV MODEL_VERSION=${MODEL_VERSION}
LABEL org.opencontainers.image.title="MLOps-Vera" \
      org.opencontainers.image.description="Tells whether an image is a real photo or AI-generated" \
      org.opencontainers.image.source="https://github.com/mlops-2627q1-mds-upc/MLOps-Vera" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${MODEL_VERSION}"

USER vera
EXPOSE 8080

# Healthy once the model is loaded and the service can predict (NFR-9), not only when it runs.
# Checked every 2 s while it starts (it must be ready within 60 s, NFR-8), then every 30 s.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ready', timeout=4)"]

# One process: the model is loaded once, and the API classifies one image at a time anyway
CMD ["uvicorn", "mlops_vera.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
