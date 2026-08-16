from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from .config import Settings
from .harness.engine import ExecutionContext, WorkflowEngine
from .harness.registry import HARNESSES, ROUTE_HARNESS
from .models import RespondRequest
from .runtime.scheduler import InferenceScheduler
from .runtime.sessions import SessionStore

EventEmitter = Callable[[str, dict[str, Any]], Awaitable[None]]


class SessionNotFoundError(RuntimeError):
    status_code = 404


class RequestTooLargeError(RuntimeError):
    status_code = 413


class SkyOrchestrator:
    def __init__(
        self,
        settings: Settings,
        scheduler: InferenceScheduler,
        sessions: SessionStore,
    ) -> None:
        self.settings = settings
        self.scheduler = scheduler
        self.sessions = sessions
        self.engine = WorkflowEngine(settings, scheduler)

    async def respond(
        self,
        request: RespondRequest,
        emit: EventEmitter,
        stream_final: bool = False,
    ) -> dict[str, Any]:
        if len(request.message) > self.settings.max_input_chars:
            raise RequestTooLargeError(
                f"message exceeds NEXUS_MAX_INPUT_CHARS ({self.settings.max_input_chars})"
            )

        if request.session:
            record = await self.sessions.get(request.session)
            if record is None:
                raise SessionNotFoundError("Session not found or expired.")
        else:
            record = await self.sessions.create()

        history, session_memory = await self.sessions.context(record.id)
        route = self._route(request)
        selected_harness = ROUTE_HARNESS[route]
        harness_id = "sky.smart" if request.mode == "auto" else selected_harness
        harness = HARNESSES[harness_id]

        await emit(
            "route",
            {
                "route": route,
                "harness": harness_id,
                "selected_harness": selected_harness,
            },
        )

        ctx = ExecutionContext(
            message=request.message,
            route=route,
            response_format=request.format,
            history=history,
            session_memory=session_memory,
            scheduler=self.scheduler,
            settings=self.settings,
            emit=emit,
            stream_final=stream_final,
            request_max_tokens=request.max_tokens,
            max_calls=min(harness.max_calls, self.settings.max_workflow_calls),
            max_output_tokens=min(harness.max_output_tokens, self.settings.max_output * harness.max_calls),
            memory={"route": route},
        )

        raw_output = await self.engine.run(harness.workflow_id, ctx)
        output = self._format_output(raw_output, route, request.format)

        updated = await self.sessions.append_exchange(
            record.id,
            user_text=request.message,
            assistant_text=raw_output,
            route=route,
            harness=selected_harness,
            intent=ctx.memory.get("intent"),
        )

        return {
            "session_id": record.id,
            "session_expires_at": updated.expires_at,
            "route": route,
            "harness": harness_id,
            "selected_harness": selected_harness,
            "format": request.format,
            "calls_used": ctx.calls_used,
            "output": output,
        }

    @staticmethod
    def _route(request: RespondRequest) -> str:
        if request.mode != "auto":
            return request.mode

        text = request.message.strip()
        lower = text.lower()

        extract_signal = re.search(
            r"\b(extract|identify|pull out|fields?|entities|key details?)\b",
            lower,
        )
        if extract_signal:
            return "extract"

        plan_signal = re.search(
            r"\b(plan|roadmap|steps?|checklist|implementation|gameplan)\b",
            lower,
        )
        if plan_signal:
            return "plan"

        if request.format == "json":
            return "structured"

        structured_signal = (
            "\n- " in text
            or "\n* " in text
            or text.count("\n") >= 3
            or re.search(r"\b(compare|table|breakdown|pros and cons|structure)\b", lower)
        )
        if structured_signal:
            return "structured"

        if len(text) >= 1000 or text.count("?") >= 3:
            return "deep"

        if "?" in text or len(text) >= 180:
            return "conversational"

        return "direct"

    @staticmethod
    def _format_output(raw: str, route: str, response_format: str) -> Any:
        if response_format != "json":
            return raw

        try:
            return json.loads(raw)
        except ValueError:
            if route == "plan":
                return {"summary": raw, "steps": [], "risks": [], "next": ""}
            if route == "extract":
                return {"items": [], "summary": raw}
            return {"output": raw}
