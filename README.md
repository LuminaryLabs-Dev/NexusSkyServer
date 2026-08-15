# NexusSkyServer

NexusSkyServer v0.1 is a small self-hosted inference service for Nexus applications.
It exposes a stable REST API while keeping `llama.cpp` private on localhost and running
Liquid AI's `LFM2.5-350M` GGUF model on the Render instance itself.

## v0.1 architecture

```text
Nexus client
    |
    | HTTPS REST
    v
NexusSkyServer (FastAPI)
    |
    | localhost only
    v
llama.cpp / llama-server
    |
    v
LFM2.5-350M Q4_K_M
```

## API

- `GET /health` - public readiness check for Render.
- `GET /v1/models` - authenticated OpenAI-style model list.
- `POST /v1/chat/completions` - authenticated, non-streaming OpenAI-style chat completion.
- `POST /v1/generate` - authenticated simple prompt-to-text endpoint.
- `GET /docs` - FastAPI OpenAPI explorer.

The public model alias is `lfm-350m`. Nexus clients do not need to know the underlying
GGUF filename or llama.cpp configuration.

## Render deployment

The repository includes a `render.yaml` Blueprint and Dockerfile.

1. In Render, create a new Blueprint or Web Service from this repository.
2. Deploy branch `main`.
3. Set `NEXUS_API_KEY` when Render prompts for the unsynced secret.
4. Deploy the service.
5. Wait for `GET /health` to return `200` with `status: ready`.

The default Blueprint uses Render's free web-service plan to avoid creating a paid
resource automatically. Free services spin down when idle and have ephemeral writable
storage, so the model is downloaded again after a cold restart. Move to a paid instance
and persistent disk later if startup time or memory pressure becomes a problem.

## Example

```bash
curl -X POST "https://YOUR-SERVICE.onrender.com/v1/chat/completions" \
  -H "Authorization: Bearer $NEXUS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm-350m",
    "messages": [
      {"role": "user", "content": "Reply with exactly: Nexus online"}
    ],
    "max_tokens": 32
  }'
```

Expected response shape:

```json
{
  "id": "...",
  "object": "chat.completion",
  "model": "lfm-350m",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Nexus online"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {}
}
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXUS_API_KEY` | empty locally | Bearer token required by `/v1/*` when set |
| `NEXUS_MODEL` | `LiquidAI/LFM2.5-350M-GGUF` | Hugging Face model repository |
| `NEXUS_MODEL_FILE` | `LFM2.5-350M-Q4_K_M.gguf` | GGUF file downloaded at boot |
| `NEXUS_MODEL_REVISION` | `main` | Hugging Face revision used for download |
| `NEXUS_MODEL_URL` | derived | Optional full model URL override |
| `NEXUS_MODEL_ALIAS` | `lfm-350m` | Stable public model name |
| `NEXUS_MODEL_DIR` | `/tmp/nexus-models` | Runtime model cache directory |
| `NEXUS_CONTEXT` | `4096` | llama.cpp context size |
| `NEXUS_MAX_OUTPUT` | `512` | Maximum generated tokens per request |
| `NEXUS_TEMPERATURE` | `0.1` | Default sampling temperature |
| `NEXUS_TOP_K` | `50` | Default top-k sampling |
| `NEXUS_CORS_ORIGINS` | `*` | Comma-separated browser origins |
| `NEXUS_PARALLEL` | `1` | llama.cpp server slots |
| `NEXUS_STARTUP_TIMEOUT` | `180` | Seconds to wait for llama.cpp readiness |
| `NEXUS_REQUEST_TIMEOUT` | `300` | Backend inference timeout in seconds |
| `HF_TOKEN` | empty | Optional Hugging Face token |

`NEXUS_API_KEY` should not be embedded in a public browser bundle. For public Nexus web
clients, put authentication behind a trusted server or replace the static key with a
short-lived token scheme in a later version.

## Local Docker run

```bash
docker build -t nexus-sky-server .
docker run --rm -p 10000:10000 \
  -e NEXUS_API_KEY=development-key \
  nexus-sky-server
```

The first start downloads the default Q4_K_M GGUF. The default model is roughly a few
hundred megabytes, so startup time depends on network speed.

## Development validation

The API can be tested without loading the real model:

```bash
python -m pytest -q
```

The `tests/*.http` files also provide manual REST requests for IDE HTTP clients.

## v0.1 boundary

This release intentionally does not implement streaming, rate limiting, telemetry,
multi-model routing, or persistent model storage. Those remain later server concerns;
the v0.1 contract is simply:

```text
REST request -> NexusSkyServer -> local LFM inference -> REST response
```
