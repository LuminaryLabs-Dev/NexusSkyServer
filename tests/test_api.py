from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from server.config import Settings
from server.inference.base import InferenceBackend
from server.runtime.scheduler import InferenceScheduler, QueueFullError
from server.server import create_app


class FakeBackend(InferenceBackend):
    def __init__(self, delay: float = 0.0) -> None:
        self.started = False
        self.delay = delay
        self.call_count = 0
        self.active_calls = 0
        self.max_active_calls = 0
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
        self.call_count += 1
        await self._enter()
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            text = self._content(payload)
            return {
                "id": f"chat-{self.call_count}",
                "object": "chat.completion",
                "model": "backend-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            }
        finally:
            self._leave()

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.last_chat = payload
        self.call_count += 1
        await self._enter()
        try:
            text = self._content(payload)
            split = max(1, len(text) // 2)
            for piece in (text[:split], text[split:]):
                if not piece:
                    continue
                if self.delay:
                    await asyncio.sleep(self.delay / 2)
                yield {
                    "id": f"chat-{self.call_count}",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": piece}}],
                }
        finally:
            self._leave()

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.last_completion = payload
        self.call_count += 1
        await self._enter()
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            return {
                "id": "completion-test",
                "choices": [{"index": 0, "text": " online", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        finally:
            self._leave()

    async def _enter(self) -> None:
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)

    def _leave(self) -> None:
        self.active_calls -= 1

    @staticmethod
    def _content(payload: dict[str, Any]) -> str:
        messages = payload.get("messages") or []
        system = messages[0].get("content", "") if messages else ""
        if "Identify the user's intent" in system:
            return "Create a bounded implementation plan."
        if "Produce a useful structured response" in system:
            if "valid JSON" in system:
                return json.dumps(
                    {
                        "summary": "Bounded plan",
                        "steps": ["Build", "Validate"],
                        "risks": ["CPU saturation"],
                        "next": "Deploy",
                    }
                )
            return "## Plan\n1. Build\n2. Validate"
        if "Draft a strong answer" in system:
            return "Draft answer"
        if "Improve the draft" in system:
            return "Refined answer"
        if "Reply naturally and conversationally" in system:
            return "Conversational answer"
        return "Direct answer"


def make_client(
    *,
    api_key: str = "test-key",
    backend: FakeBackend | None = None,
    max_workflow_calls: int = 4,
    queue_depth: int = 4,
    max_input_chars: int = 12000,
) -> tuple[TestClient, FakeBackend]:
    backend = backend or FakeBackend()
    settings = Settings(
        api_key=api_key,
        max_output=256,
        cors_origins=("*",),
        max_workflow_calls=max_workflow_calls,
        queue_depth=queue_depth,
        max_input_chars=max_input_chars,
        sse_keepalive_seconds=1,
    )
    app = create_app(settings=settings, backend=backend)
    return TestClient(app), backend


def auth() -> dict[str, str]:
    return {"Authorization": "Bearer test-key"}


def test_health_models_status_and_harness_registry() -> None:
    client, _ = make_client()
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model"] == "lfm-350m"
        assert health.json()["queue"]["max_queue"] == 4

        assert client.get("/v1/models").status_code == 401
        models = client.get("/v1/models", headers=auth())
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "lfm-350m"

        status = client.get("/v1/status", headers=auth())
        assert status.status_code == 200
        assert status.json()["queue"]["active"] == 0

        harnesses = client.get("/v1/harnesses", headers=auth())
        ids = {item["id"] for item in harnesses.json()["data"]}
        assert ids == {"sky.direct", "sky.chat", "sky.refine", "sky.structured", "sky.smart"}


def test_compatibility_endpoints_still_work_through_scheduler() -> None:
    client, backend = make_client()
    with client:
        response = client.post(
            "/v1/chat/completions",
            headers=auth(),
            json={
                "model": "lfm-350m",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 16,
            },
        )
        assert response.status_code == 200
        assert response.json()["model"] == "lfm-350m"
        assert backend.last_chat is not None
        assert backend.last_chat["max_tokens"] == 16

        generated = client.post(
            "/v1/generate",
            headers=auth(),
            json={"prompt": "NexusSkyServer is", "max_tokens": 8},
        )
        assert generated.status_code == 200
        assert generated.json()["text"] == " online"


def test_auto_smart_routes_simple_question_to_chat() -> None:
    client, backend = make_client()
    with client:
        response = client.post(
            "/v1/respond",
            headers=auth(),
            json={"message": "How are you?", "mode": "auto", "format": "markdown"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["route"] == "conversational"
        assert body["harness"] == "sky.smart"
        assert body["selected_harness"] == "sky.chat"
        assert body["output"] == "Conversational answer"
        assert body["calls_used"] == 1
        assert backend.call_count == 1
        events = [item["event"] for item in body["trace"]]
        assert "switch" in events
        assert "queued" in events
        assert "started" in events


def test_explicit_plan_json_runs_structured_two_call_workflow() -> None:
    client, backend = make_client()
    with client:
        response = client.post(
            "/v1/respond",
            headers=auth(),
            json={
                "message": "What should we build next?",
                "mode": "plan",
                "format": "json",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["route"] == "plan"
        assert body["harness"] == "sky.structured"
        assert body["calls_used"] == 2
        assert body["output"]["summary"] == "Bounded plan"
        assert body["output"]["steps"] == ["Build", "Validate"]
        assert backend.call_count == 2
        memory_events = [
            item for item in body["trace"] if item["event"] == "memory"
        ]
        assert {item["data"]["slot"] for item in memory_events} == {"intent", "final"}


def test_sessions_are_reused_and_deleted() -> None:
    client, _ = make_client()
    with client:
        created = client.post(
            "/v1/sessions",
            headers=auth(),
            json={"desired_style": "concise technical"},
        )
        assert created.status_code == 200
        session_id = created.json()["id"]
        assert session_id.startswith("nxs_")

        first = client.post(
            "/v1/respond",
            headers=auth(),
            json={"session": session_id, "message": "Say hello", "mode": "direct"},
        )
        assert first.status_code == 200

        second = client.post(
            "/v1/respond",
            headers=auth(),
            json={"session": session_id, "message": "How about now?", "mode": "conversational"},
        )
        assert second.status_code == 200

        state = client.get(f"/v1/sessions/{session_id}", headers=auth())
        assert state.status_code == 200
        assert state.json()["message_count"] == 4
        assert state.json()["memory"]["desired_style"] == "concise technical"
        assert state.json()["memory"]["last_output"] == "Conversational answer"

        deleted = client.delete(f"/v1/sessions/{session_id}", headers=auth())
        assert deleted.status_code == 204
        assert client.get(f"/v1/sessions/{session_id}", headers=auth()).status_code == 404


def test_sse_stream_exposes_trace_and_true_token_events() -> None:
    client, _ = make_client()
    with client:
        with client.stream(
            "POST",
            "/v1/respond",
            headers=auth(),
            json={
                "message": "Say hello",
                "mode": "direct",
                "format": "text",
                "stream": True,
            },
        ) as response:
            assert response.status_code == 200
            text = "\n".join(response.iter_lines())

        assert "event: route" in text
        assert "event: workflow" in text
        assert "event: call" in text
        assert "event: queued" in text
        assert "event: started" in text
        assert "event: token" in text
        assert "Direct answer" in text
        assert "event: complete" in text


def test_workflow_call_budget_rejects_runaway_workflow() -> None:
    client, backend = make_client(max_workflow_calls=1)
    with client:
        response = client.post(
            "/v1/respond",
            headers=auth(),
            json={"message": "Plan this", "mode": "plan", "format": "markdown"},
        )
        assert response.status_code == 429
        assert "call budget" in response.json()["detail"].lower()
        assert backend.call_count == 1


def test_request_size_guard() -> None:
    client, _ = make_client(max_input_chars=20)
    with client:
        response = client.post(
            "/v1/respond",
            headers=auth(),
            json={"message": "x" * 21, "mode": "direct"},
        )
        assert response.status_code == 413


def test_scheduler_serializes_calls_and_enforces_queue_bound() -> None:
    async def run() -> None:
        backend = FakeBackend(delay=0.05)
        await backend.start()
        scheduler = InferenceScheduler(backend, max_queue=2)
        payload = {"messages": [{"role": "user", "content": "x"}]}
        await asyncio.gather(*(scheduler.run_chat(payload) for _ in range(3)))
        assert backend.max_active_calls == 1
        snap = await scheduler.snapshot()
        assert snap.completed == 3
        assert snap.active == 0
        assert snap.queued == 0

        blocking = FakeBackend(delay=0.15)
        await blocking.start()
        no_queue = InferenceScheduler(blocking, max_queue=0)
        first = asyncio.create_task(no_queue.run_chat(payload))
        for _ in range(50):
            if (await no_queue.snapshot()).active == 1:
                break
            await asyncio.sleep(0.005)
        with pytest.raises(QueueFullError):
            await no_queue.run_chat(payload)
        await first

    asyncio.run(run())
