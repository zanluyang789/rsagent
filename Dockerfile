# syntax=docker/dockerfile:1.7
ARG DOCKER_CLI_IMAGE=docker:27-cli
ARG BASE_IMAGE=python:3.11-slim-bookworm

FROM ${DOCKER_CLI_IMAGE} AS docker-cli

FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AGENT_OUTPUT_ROOT=/data/output \
    MODEL_REGISTRY_PATH=/app/config/models.json

RUN apt-get update \
    && apt-get install -y --no-install-recommends gdal-bin libgdal-dev libspatialindex-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
COPY pyproject.toml requirements.txt ./
COPY agent ./agent
COPY main.py ProgressMessageSender.py send_kafka_msg.py ./
COPY config ./config
RUN python -m pip install --upgrade pip \
    && python -m pip install ".[geo]"

RUN useradd --create-home --uid 10001 agent \
    && mkdir -p /data/output \
    && chown -R agent:agent /app /data
USER agent

VOLUME ["/data", "/models"]
CMD ["python", "main.py"]
