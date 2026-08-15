#!/usr/bin/env bash
set -euo pipefail

/app/scripts/download-model.sh

exec uvicorn server.server:app \
  --host 0.0.0.0 \
  --port "${PORT:-10000}" \
  --proxy-headers \
  --forwarded-allow-ips='*'
