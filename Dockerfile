# syntax=docker/dockerfile:1
# Research image for the trader CLI. No secrets are baked in: pass Alpaca keys at
# run time with --env-file (paper by default; see .env.example).
#
#   docker build -t ai-stock-trader .
#   docker build --build-arg REQUIREMENTS=requirements-alpaca.txt -t ai-stock-trader:alpaca .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" \
#     -v "$PWD/mlruns:/app/mlruns" ai-stock-trader evaluate

# Base image pinned by digest, written out in both FROM lines so Dependabot can bump it.

# --- build the project wheel (the build backend never reaches the runtime image)
FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

# --- runtime
FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# Locked, hash-checked dependencies first so this layer caches across code changes.
# The default research lock has no broker SDK; build with
# --build-arg REQUIREMENTS=requirements-alpaca.txt for `data.source: alpaca`.
ARG REQUIREMENTS=requirements.txt
COPY ${REQUIREMENTS} /tmp/requirements.txt
RUN python -m pip install --require-hashes -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY --from=build /wheels /tmp/wheels
RUN python -m pip install --no-deps /tmp/wheels/*.whl && rm -rf /tmp/wheels

RUN groupadd --system --gid 10001 trader \
    && useradd --system --uid 10001 --gid trader --home-dir /app --shell /usr/sbin/nologin trader

WORKDIR /app
COPY --chown=trader:trader configs ./configs
# Writable mount points for the bar cache, results, trial/holdout ledgers and the MLflow store.
RUN mkdir -p data artifacts ledgers mlruns && chown trader:trader data artifacts ledgers mlruns

USER trader
ENTRYPOINT ["trader"]
CMD ["--help"]
