# syntax=docker/dockerfile:1
#
# Image of the drift service (Milestone 6), with the reference of the DVC stage `drift_reference`
# inside. Build it from the repository root, after `dvc pull models/drift_reference.npz`:
#
#   docker build -f monitoring/drift/Dockerfile -t mlops-vera-drift .
#
# docker-compose.yml builds it and runs it next to the API.

ARG PYTHON_VERSION=3.12

# ---- 1. The virtual environment: Alibi Detect needs numpy < 2, so it is not the one of the API
FROM python:${PYTHON_VERSION}-slim AS venv

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=monitoring/drift/uv.lock,target=uv.lock \
    --mount=type=bind,source=monitoring/drift/pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev


# ---- 2. The service ----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS service

RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin vera
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DRIFT_REFERENCE=/app/drift_reference.npz \
    TRANSFORMERS_VERBOSITY=error \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app

COPY --from=venv /app/.venv /app/.venv
COPY monitoring/drift/drift_service.py ./
COPY models/drift_reference.npz ./

USER vera
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "drift_service:app", "--host", "0.0.0.0", "--port", "8000"]
