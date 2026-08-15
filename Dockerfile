FROM ghcr.io/ggml-org/llama.cpp:server

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        python3 \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN python3 -m venv /opt/nexus-venv \
    && /opt/nexus-venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/nexus-venv/bin/pip install --no-cache-dir -r /app/requirements.txt

COPY server /app/server
COPY scripts /app/scripts

RUN chmod +x /app/scripts/*.sh \
    && mkdir -p /tmp/nexus-models

ENV PATH="/opt/nexus-venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    LLAMA_SERVER_BIN=/app/llama-server \
    NEXUS_MODEL_DIR=/tmp/nexus-models

EXPOSE 10000

ENTRYPOINT ["/app/scripts/start.sh"]
