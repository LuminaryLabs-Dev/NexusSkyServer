from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .auth import authorization_header, authorize
from .config import Settings
from .inference.base import BackendError, InferenceBackend
from .inference.llama_cpp import LlamaCppBackend
from .models import ChatCompletionRequest, GenerateRequest


def create_app(
    settings: Settings | None = None,
    backend: InferenceBackend | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    backend = backend or LlamaCppBackend(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            await backend.start()
            yield
        finally:
            await backend.stop()

    app = FastAPI(
        title=settings.service_name,
        version="0.1.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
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

    @app.get("/health")
    async def health() -> dict[str, Any]:
        if not await backend.ready():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference backend is not ready.",
            )
        return {
            "status": "ready",
            "service": settings.service_name,
            "model": settings.model_alias,
            "backend": "llama.cpp",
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

    @app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
    async def chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
        validate_model(request.model)
        if request.stream:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Streaming is not supported by NexusSkyServer v0.1.",
            )

        payload = request.model_dump(exclude_none=True)
        payload["model"] = settings.model_alias
        payload["max_tokens"] = validate_max_tokens(request.max_tokens)
        payload.setdefault("temperature", settings.temperature)
        payload.setdefault("top_k", settings.top_k)
        payload["stream"] = False

        try:
            response = await backend.chat(payload)
        except BackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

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
            response = await backend.complete(payload)
        except BackendError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        choices = response.get("choices") or []
        text = choices[0].get("text", "") if choices else ""
        return {
            "id": response.get("id"),
            "object": "text_generation",
            "model": settings.model_alias,
            "text": text,
            "usage": response.get("usage"),
        }

    return app


app = create_app()
