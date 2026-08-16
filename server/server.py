from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .auth import authorization_header, authorize
from .config import Settings
from .harness.engine import WorkflowBudgetError
from .harness.registry import HARNESSES
from .inference.base import BackendError, InferenceBackend
from .inference.llama_cpp import LlamaCppBackend
from .models import (
    ChatCompletionRequest,
    GenerateRequest,
    RespondRequest,
    SessionCreateRequest,
)
from .orchestrator import RequestTooLargeError, SessionNotFoundError, SkyOrchestrator
from .runtime.scheduler import InferenceScheduler, QueueFullError
from .runtime.sessions import SessionStore


def create_app(
    settings: Settings | None = None,
    backend: InferenceBackend | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    backend = backend or LlamaCppBackend(settings)
    scheduler = InferenceScheduler(backend, max_queue=settings.queue_depth)
    sessions = SessionStore(
        ttl_seconds=settings.session_ttl,
        history_messages=settings.session_history_messages,
        history_chars=settings.session_history_chars,
    )
    orchestrator = SkyOrchestrator(settings, scheduler, sessions)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            await backend.start()
            yield
        finally:
            await backend.stop()

    app = FastAPI(
        title=settings.service_name,
        version="0.2.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.backend = backend
    app.state.scheduler = scheduler
    app.state.sessions = sessions
    app.state.orchestrator = orchestrator

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    def require_api_key(
        authorization: str | None = Depends(authorization_header),
    ) -> None:
        authorize(settings, authorization)

    def validate_model(requested_model: str | None) -> None:
        if requested_model and requested_model != settings.model_alias:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown model '{requested_model}'. Available model: {settings.model_alias}",
            )

    def validate_max_tokens(max_tokens: int | None) -> int:
        value = settings.max_output if max_tokens is None else max_tokens
        if value > settings.max_output:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"max_tokens cannot exceed {settings.max_output}",
            )
        return value

    def known_error(exc: BaseException) -> HTTPException:
        if isinstance(exc, BackendError):
            return HTTPException(status_code=exc.status_code, detail=str(exc))
        if isinstance(exc, QueueFullError):
            return HTTPException(status_code=429, detail=str(exc))
        if isinstance(exc, WorkflowBudgetError):
            return HTTPException(status_code=429, detail=str(exc))
        if isinstance(exc, SessionNotFoundError):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, RequestTooLargeError):
            return HTTPException(status_code=413, detail=str(exc))
        return HTTPException(status_code=500, detail="NexusSkyServer request failed.")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        if not await backend.ready():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference backend is not ready.",
            )
        queue = (await scheduler.snapshot()).to_dict()
        return {
            "status": "ready",
            "service": settings.service_name,
            "model": settings.model_alias,
            "backend": "llama.cpp",
            "queue": queue,
        }

    @app.get("/v1/status", dependencies=[Depends(require_api_key)])
    async def runtime_status() -> dict[str, Any]:
        return {
            "model": settings.model_alias,
            "queue": (await scheduler.snapshot()).to_dict(),
            "session_ttl": settings.session_ttl,
            "max_workflow_calls": settings.max_workflow_calls,
        }

    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": settings.model_alias,
                    "object": "model",
                    "owned_by": "nexus",
                }
            ],
        }

    @app.get("/v1/harnesses", dependencies=[Depends(require_api_key)])
    async def harnesses() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": spec.id,
                    "title": spec.title,
                    "workflow": spec.workflow_id,
                    "max_calls": min(spec.max_calls, settings.max_workflow_calls),
                    "max_output_tokens": min(
                        spec.max_output_tokens, settings.max_output * spec.max_calls
                    ),
                }
                for spec in HARNESSES.values()
            ],
        }

    @app.post("/v1/sessions", dependencies=[Depends(require_api_key)])
    async def create_session(request: SessionCreateRequest | None = None) -> dict[str, Any]:
        record = await sessions.create(
            desired_style=request.desired_style if request is not None else None
        )
        return record.public()

    @app.get("/v1/sessions/{session_id}", dependencies=[Depends(require_api_key)])
    async def get_session(session_id: str) -> dict[str, Any]:
        record = await sessions.get(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        return record.public()

    @app.delete("/v1/sessions/{session_id}", dependencies=[Depends(require_api_key)])
    async def delete_session(session_id: str) -> Response:
        removed = await sessions.delete(session_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        return Response(status_code=204)

    @app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
    async def chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
        validate_model(request.model)
        if request.stream:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Streaming is not supported on the compatibility endpoint. "
                    "Use POST /v1/respond with stream=true."
                ),
            )

        payload = request.model_dump(exclude_none=True)
        payload["model"] = settings.model_alias
        payload["max_tokens"] = validate_max_tokens(request.max_tokens)
        payload.setdefault("temperature", settings.temperature)
        payload.setdefault("top_k", settings.top_k)
        payload["stream"] = False

        try:
            response = await scheduler.run_chat(payload)
        except (BackendError, QueueFullError) as exc:
            raise known_error(exc) from exc

        response["model"] = settings.model_alias
        return response

    @app.post("/v1/generate", dependencies=[Depends(require_api_key)])
    async def generate(request: GenerateRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": settings.model_alias,
            "prompt": request.prompt,
            "max_tokens": validate_max_tokens(request.max_tokens),
            "temperature": settings.temperature if request.temperature is None else request.temperature,
            "top_k": settings.top_k if request.top_k is None else request.top_k,
            "stream": False,
        }
        if request.stop is not None:
            payload["stop"] = request.stop

        try:
            response = await scheduler.run_complete(payload)
        except (BackendError, QueueFullError) as exc:
            raise known_error(exc) from exc

        choices = response.get("choices") or []
        text = choices[0].get("text", "") if choices else ""
        return {
            "id": response.get("id"),
            "object": "text_generation",
            "model": settings.model_alias,
            "text": text,
            "usage": response.get("usage"),
        }

    @app.post("/v1/respond", dependencies=[Depends(require_api_key)])
    async def respond(request: RespondRequest):
        if request.max_tokens is not None:
            validate_max_tokens(request.max_tokens)

        if not request.stream:
            trace: list[dict[str, Any]] = []

            async def collect(name: str, data: dict[str, Any]) -> None:
                trace.append({"event": name, "data": data})

            try:
                result = await orchestrator.respond(request, emit=collect, stream_final=False)
            except (
                BackendError,
                QueueFullError,
                WorkflowBudgetError,
                SessionNotFoundError,
                RequestTooLargeError,
            ) as exc:
                raise known_error(exc) from exc
            result["trace"] = trace
            return result

        snapshot = await scheduler.snapshot()
        if snapshot.active + snapshot.queued >= 1 + snapshot.max_queue:
            raise HTTPException(status_code=429, detail="Inference queue is full. Retry later.")

        async def event_stream():
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def emit(name: str, data: dict[str, Any]) -> None:
                await queue.put((name, data))

            async def worker() -> None:
                try:
                    result = await orchestrator.respond(request, emit=emit, stream_final=True)
                except (
                    BackendError,
                    QueueFullError,
                    WorkflowBudgetError,
                    SessionNotFoundError,
                    RequestTooLargeError,
                ) as exc:
                    http_error = known_error(exc)
                    await queue.put(
                        (
                            "error",
                            {"status": http_error.status_code, "detail": http_error.detail},
                        )
                    )
                except Exception:
                    await queue.put(
                        ("error", {"status": 500, "detail": "NexusSkyServer request failed."})
                    )
                else:
                    await queue.put(("complete", result))
                finally:
                    await queue.put(None)

            task = asyncio.create_task(worker())
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(
                            queue.get(), timeout=settings.sse_keepalive_seconds
                        )
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    name, data = item
                    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                    yield f"event: {name}\ndata: {encoded}\n\n"
            finally:
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
