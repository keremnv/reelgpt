FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
COPY --from=uv /uv /usr/local/bin/
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 UV_PYTHON_DOWNLOADS=never
ARG BACKEND=cuda
ARG SOURCE_REVISION=local
ENV REELGPT_SOURCE_REVISION=$SOURCE_REVISION
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra "$BACKEND"
COPY reelgpt/ reelgpt/
COPY infra/worker.sh /usr/local/bin/reelgpt-worker
CMD ["python", "-m", "reelgpt.run", "--help"]
