#!/usr/bin/env bash
set -euo pipefail

MODEL_REPO="${NEXUS_MODEL:-LiquidAI/LFM2.5-350M-GGUF}"
MODEL_FILE="${NEXUS_MODEL_FILE:-LFM2.5-350M-Q4_K_M.gguf}"
MODEL_DIR="${NEXUS_MODEL_DIR:-/tmp/nexus-models}"
MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"
MODEL_REVISION="${NEXUS_MODEL_REVISION:-main}"
MODEL_URL="${NEXUS_MODEL_URL:-https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/${MODEL_FILE}}"

mkdir -p "$MODEL_DIR"

if [[ -s "$MODEL_PATH" ]]; then
  echo "[nexus] model already present: $MODEL_PATH"
  exit 0
fi

echo "[nexus] downloading ${MODEL_REPO}/${MODEL_FILE}"

CURL_ARGS=(
  --fail
  --location
  --retry 5
  --retry-delay 2
  --retry-all-errors
  --connect-timeout 20
  --output "${MODEL_PATH}.part"
)

if [[ -n "${HF_TOKEN:-}" ]]; then
  CURL_ARGS+=(--header "Authorization: Bearer ${HF_TOKEN}")
fi

rm -f "${MODEL_PATH}.part"
curl "${CURL_ARGS[@]}" "$MODEL_URL"
mv "${MODEL_PATH}.part" "$MODEL_PATH"

echo "[nexus] model ready: $MODEL_PATH"
