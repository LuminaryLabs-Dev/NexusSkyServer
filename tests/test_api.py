from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from server.config import Settings
from server.inference.base import InferenceBackend
from server.server import create_app


class FakeBackend(InferenceBackend):
    def __init__(self) -> None:
        self.started = False
        self.last_chat: dict[str, Any] | None = None
        self.last_completion: dict[str, Any] | None = None

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def ready(self) -> bool:
        return self.started

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.last_chat = payload
        return {
            "id": "chat-test",
            "object": "chat.completion",
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Nexus online"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        }

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.last_completion = payload
        return {
            "id": "completion-test",
            "choices": [{"index": 0, "text": " online", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }


def make_client(api_key: str = "test-key") -> tuple[TestClient, FakeBackend]:
    settings = Settings(api_key=api_key, max_output=64, cors_origins=("*",))
    backend = FakeBackend()
    app = create_app(settings=settings, backend=backend)
    return TestClient(app), backend


def test_health_and_models() -> None:
    client, _ = make_client()
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model"] == "lfm-350m"

        unauthorized = client.get("/v1/models")
        assert unauthorized.status_code == 401

        models = client.get(
            "/v1/models",
            headers={"Authorization": "Bearer test-key"},
        )
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "lfm-350m"


def test_chat_completion_applies_defaults_and_alias() -> None:
    client, backend = make_client()
    with client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer test-key"},
            json={
                "model": "lfm-350m",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 16,
            },
        )
        assert response.status_code == 200
        assert response.json()["model"] == "lfm-350m"
        assert backend.last_chat is not None
        assert backend.last_chat["temperature"] == 0.1
        assert backend.last_chat["top_k"] == 50
        assert backend.last_chat["max_tokens"] == 16


def test_generate_normalizes_completion() -> None:
    client, backend = make_client()
    with client:
        response = client.post(
            "/v1/generate",
            headers={"Authorization": "Bearer test-key"},
            json={"prompt": "NexusSkyServer is", "max_tokens": 8},
        )
        assert response.status_code == 200
        assert response.json()["text"] == " online"
        assert backend.last_completion is not None
        assert backend.last_completion["model"] == "lfm-350m"


def test_rejects_unknown_model_streaming_and_oversized_output() -> None:
    client, _ = make_client()
    headers = {"Authorization": "Bearer test-key"}
    with client:
        unknown = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "other-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert unknown.status_code == 404

        streaming = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "lfm-350m",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        assert streaming.status_code == 400

        oversized = client.post(
            "/v1/generate",
            headers=headers,
            json={"prompt": "Hello", "max_tokens": 65},
        )
        assert oversized.status_code == 422
