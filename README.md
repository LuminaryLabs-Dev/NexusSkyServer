# NexusSkyServer

**NexusLiquidSkyServer v0.2** is a small self-hosted LFM inference and conversational harness server for Nexus applications. It keeps `llama.cpp` private on localhost, runs Liquid AI's `LFM2.5-350M` GGUF model on Render, and puts a bounded chain/workflow/orchestrator runtime in front of the model.

The design is adapted from `NexusAgent/LiquidPro-Harness`: chains are atomic model operations, workflows own sequence/loop/switch and named memory, and the orchestrator chooses the smallest response path that fits the request. The model does not control concurrency or resource limits.

## Architecture

```text
Nexus / LiquidPro client
        |
        | HTTPS REST / SSE
        v
NexusLiquidSkyServer
        |
        +-- Session Runtime
        |     recent conversation + compact typed memory + TTL
        |
        +-- Sky Orchestrator
        |     route + budget + harness selection
        |
        +-- Harness Registry
        |     sky.direct
        |     sky.chat
        |     sky.refine
        |     sky.structured
        |     sky.smart
        |
        +-- Workflow Engine
        |     chain / sequence / loop / switch / workflow reference
        |
        +-- Inference Scheduler
        |     exactly 1 active model call
        |     bounded waiting queue
        v
  llama.cpp :127.0.0.1:8081
        |
        v
 LFM2.5-350M Q4_K_M
```

## Core rules

- Exactly **one** LFM model call can be active at a time.
- Up to `NEXUS_QUEUE_DEPTH` model calls may wait; overflow receives HTTP `429`.
- Every harness has a hard model-call budget and a reserved output-token budget.
- `sky.smart` is the default automatic controller; explicit response modes bypass automatic selection.
- Session memory is ephemeral and compact. The server reuses only recent messages and selected short-term memory rather than replaying an unlimited transcript.
- Runtime trace events describe observable harness execution (`route`, `workflow`, `call`, `queue`, `memory`, `token`, etc.). They are not hidden model reasoning.
- Existing OpenAI-style `/v1/chat/completions` remains available for compatibility and also goes through the single-worker scheduler.

## API

### Existing compatibility API

- `GET /health`
- `GET /v1/models`
- `POST /v1/generate`
- `POST /v1/chat/completions`

### Harness API

- `GET /v1/status` — queue and runtime limits.
- `GET /v1/harnesses` — available server harnesses and budgets.
- `POST /v1/sessions` — create a temporary conversational session.
- `GET /v1/sessions/{id}` — inspect session metadata and compact memory.
- `DELETE /v1/sessions/{id}` — terminate a session.
- `POST /v1/respond` — run the smart conversational harness API.

All `/v1/*` routes use `Authorization: Bearer <NEXUS_API_KEY>` when a key is configured. `/health` stays public for Render readiness checks.

## Response modes

`mode` selects **what kind of work** the server should perform:

```text
auto            -> sky.smart chooses the route
direct          -> sky.direct, one call
conversational  -> sky.chat, one call
structured      -> sky.structured, intent + composition
plan            -> sky.structured with plan output instructions
extract         -> sky.structured with extraction output instructions
```

Automatic routing can additionally choose the internal `deep` route, which uses `sky.refine` for draft + refinement.

`format` independently selects **how the result is encoded**:

```text
text
markdown
json
```

For example, `mode=plan, format=json` requests a plan workflow while requiring a JSON result. `mode=plan, format=markdown` runs the same class of work with a Markdown presentation.

## Create a session

```bash
curl -X POST "https://YOUR-SERVICE.onrender.com/v1/sessions" \
  -H "Authorization: Bearer $NEXUS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"desired_style":"concise technical"}'
```

Example:

```json
{
  "id": "nxs_...",
  "created_at": 0,
  "expires_at": 0,
  "message_count": 0,
  "memory": {
    "topic": null,
    "intent": null,
    "desired_style": "concise technical",
    "last_output": null
  },
  "last_route": null,
  "last_harness": null
}
```

Sessions use a sliding TTL, defaulting to 30 minutes. They live in memory and disappear when the Render instance restarts.

## Smart response

```bash
curl -X POST "https://YOUR-SERVICE.onrender.com/v1/respond" \
  -H "Authorization: Bearer $NEXUS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "session": "nxs_REPLACE_ME",
    "message": "Compare these approaches and give me a concise plan.",
    "mode": "auto",
    "format": "markdown"
  }'
```

A non-streaming response includes the chosen route, outer harness, selected harness, model-call count, output, and a harness-visible trace.

```json
{
  "session_id": "nxs_...",
  "route": "plan",
  "harness": "sky.smart",
  "selected_harness": "sky.structured",
  "format": "markdown",
  "calls_used": 2,
  "output": "...",
  "trace": [
    {"event": "route", "data": {}},
    {"event": "workflow", "data": {}},
    {"event": "call", "data": {}},
    {"event": "queued", "data": {}},
    {"event": "started", "data": {}},
    {"event": "memory", "data": {}}
  ]
}
```

## Structured JSON plan

```bash
curl -X POST "https://YOUR-SERVICE.onrender.com/v1/respond" \
  -H "Authorization: Bearer $NEXUS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What should we build next?",
    "mode": "plan",
    "format": "json"
  }'
```

The server asks the structured workflow for JSON with:

```json
{
  "summary": "...",
  "steps": ["..."],
  "risks": ["..."],
  "next": "..."
}
```

If the tiny model emits malformed JSON, NexusSkyServer keeps the HTTP contract valid by wrapping the raw text in a deterministic fallback object.

## SSE streaming

Set `stream=true` on `/v1/respond` and use a streaming HTTP client:

```bash
curl -N -X POST "https://YOUR-SERVICE.onrender.com/v1/respond" \
  -H "Authorization: Bearer $NEXUS_API_KEY" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "message": "Explain what this server does.",
    "mode": "auto",
    "format": "markdown",
    "stream": true
  }'
```

Observable events include:

```text
event: route
event: workflow
event: switch
event: loop
event: call
event: queued
event: started
event: memory
event: token
event: released
event: complete
event: error
```

The final LFM call is streamed from llama.cpp, so `token` events are real incremental model output. During slower internal passes the server sends SSE keepalive comments so the connection stays active.

## Harnesses and budgets

| Harness | Behavior | Max calls | Reserved output budget |
| --- | --- | ---: | ---: |
| `sky.direct` | direct answer | 1 | 96 |
| `sky.chat` | conversational answer with compact session context | 1 | 128 |
| `sky.refine` | draft then one refinement loop | 2 | 256 |
| `sky.structured` | extract intent then compose | 2 | 256 |
| `sky.smart` | deterministic semantic route then selected workflow | 3 | 320 |

These are hard server ceilings for the harness API. A request-level `max_tokens` can lower a call's cap but cannot raise a harness budget. The compatibility endpoint can still use the configured global `NEXUS_MAX_OUTPUT` ceiling.

`sky.smart` deliberately uses a cheap deterministic semantic router before invoking the model. On the Render free instance, spending a full LFM generation merely to choose another LFM generation would waste most of the available CPU budget.

## Queue behavior

```text
request A -> active LFM call
request B -> queue position 1
request C -> queue position 2
request D -> queue position 3
request E -> queue position 4
request F -> 429 Too Many Requests
```

The scheduler is shared by **all** inference routes, including compatibility requests and internal workflow calls. `NEXUS_PARALLEL` is required to be exactly `1`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXUS_API_KEY` | empty locally | Bearer token for `/v1/*` |
| `NEXUS_SERVICE_NAME` | `NexusLiquidSkyServer` | Public service label |
| `NEXUS_MODEL` | `LiquidAI/LFM2.5-350M-GGUF` | Hugging Face model repository |
| `NEXUS_MODEL_FILE` | `LFM2.5-350M-Q4_K_M.gguf` | GGUF file downloaded at boot |
| `NEXUS_MODEL_REVISION` | `main` | Hugging Face revision |
| `NEXUS_MODEL_URL` | derived | Optional full model URL override |
| `NEXUS_MODEL_ALIAS` | `lfm-350m` | Stable public model name |
| `NEXUS_MODEL_DIR` | `/tmp/nexus-models` | Ephemeral model cache |
| `NEXUS_CONTEXT` | `4096` | llama.cpp context size |
| `NEXUS_MAX_OUTPUT` | `1024` | Global compatibility output ceiling |
| `NEXUS_TEMPERATURE` | `0.1` | Default sampling temperature |
| `NEXUS_TOP_K` | `50` | Default top-k sampling |
| `NEXUS_PARALLEL` | `1` | Must remain exactly one |
| `NEXUS_QUEUE_DEPTH` | `4` | Maximum waiting model calls |
| `NEXUS_SESSION_TTL` | `1800` | Sliding session TTL in seconds |
| `NEXUS_SESSION_HISTORY_MESSAGES` | `6` | Recent messages retained per session |
| `NEXUS_SESSION_HISTORY_CHARS` | `4000` | Maximum recent-history characters injected |
| `NEXUS_MAX_INPUT_CHARS` | `8000` | Conservative request-size safety ceiling for the 4K context |
| `NEXUS_MAX_WORKFLOW_CALLS` | `4` | Absolute workflow model-call ceiling |
| `NEXUS_SSE_KEEPALIVE_SECONDS` | `10` | SSE keepalive interval |
| `NEXUS_CORS_ORIGINS` | `*` | Comma-separated browser origins |
| `NEXUS_STARTUP_TIMEOUT` | `180` | llama.cpp startup timeout |
| `NEXUS_REQUEST_TIMEOUT` | `300` | Backend HTTP timeout |
| `HF_TOKEN` | empty | Optional Hugging Face token |

## Render

The repository includes a Dockerfile and `render.yaml`. The Blueprint remains intentionally compatible with the Render free web-service tier and pins one llama.cpp slot.

Free instances have ephemeral writable storage. The model is downloaded again after an instance replacement/cold restart. Session state is also intentionally ephemeral in v0.2.

## Local validation

The API and harness runtime can be tested without loading the real model:

```bash
python -m compileall -q server tests
python -m pytest -q
```

The test suite verifies compatibility endpoints, smart routing, structured two-call workflows, sessions, SSE token streaming, hard workflow budgets, request-size limits, and global single-call serialization/queue rejection.
