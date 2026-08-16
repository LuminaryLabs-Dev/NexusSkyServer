from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Awaitable, Callable
from typing import Any

from ..config import Settings
from ..runtime.scheduler import InferenceScheduler
from .contracts import ChainNode, LoopNode, SequenceNode, SwitchNode, WorkflowRefNode
from .registry import CHAINS, WORKFLOWS

EventEmitter = Callable[[str, dict[str, Any]], Awaitable[None]]


class WorkflowBudgetError(RuntimeError):
    status_code = 429


@dataclass(slots=True)
class ExecutionContext:
    message: str
    route: str
    response_format: str
    history: list[dict[str, str]]
    session_memory: dict[str, str | None]
    scheduler: InferenceScheduler
    settings: Settings
    emit: EventEmitter
    stream_final: bool = False
    request_max_tokens: int | None = None
    max_calls: int = 3
    max_output_tokens: int = 320
    calls_used: int = 0
    output_tokens_reserved: int = 0
    memory: dict[str, str] = field(default_factory=dict)


class WorkflowEngine:
    def __init__(self, settings: Settings, scheduler: InferenceScheduler) -> None:
        self.settings = settings
        self.scheduler = scheduler

    async def run(self, workflow_id: str, ctx: ExecutionContext) -> str:
        return await self._run_workflow(workflow_id, ctx, depth=0)

    async def _run_workflow(self, workflow_id: str, ctx: ExecutionContext, depth: int) -> str:
        if depth > 6:
            raise WorkflowBudgetError("Workflow nesting limit exceeded.")
        workflow = WORKFLOWS.get(workflow_id)
        if workflow is None:
            raise KeyError(f"Unknown workflow: {workflow_id}")
        await ctx.emit("workflow", {"id": workflow.id, "depth": depth})
        return await self._run_node(workflow.root, ctx, depth)

    async def _run_node(self, node: object, ctx: ExecutionContext, depth: int) -> str:
        if isinstance(node, ChainNode):
            output = await self._run_chain(node, ctx)
            if node.writes:
                ctx.memory[node.writes] = output
                await ctx.emit("memory", {"slot": node.writes, "written": True})
            return output

        if isinstance(node, SequenceNode):
            result = ""
            for child in node.children:
                result = await self._run_node(child, ctx, depth)
            return result

        if isinstance(node, SwitchNode):
            value = ctx.memory.get(node.source, "")
            child = node.cases.get(value, node.default)
            await ctx.emit("switch", {"source": node.source, "value": value})
            return await self._run_node(child, ctx, depth)

        if isinstance(node, LoopNode):
            result = ""
            for index in range(node.max_iterations):
                await ctx.emit(
                    "loop",
                    {"iteration": index + 1, "max_iterations": node.max_iterations},
                )
                result = await self._run_node(node.child, ctx, depth)
            return result

        if isinstance(node, WorkflowRefNode):
            return await self._run_workflow(node.workflow_id, ctx, depth + 1)

        raise TypeError(f"Unsupported workflow node: {type(node).__name__}")

    async def _run_chain(self, node: ChainNode, ctx: ExecutionContext) -> str:
        chain = CHAINS.get(node.chain_id)
        if chain is None:
            raise KeyError(f"Unknown chain: {node.chain_id}")
        if ctx.calls_used >= ctx.max_calls:
            raise WorkflowBudgetError(
                f"Workflow call budget exceeded ({ctx.max_calls} model calls)."
            )

        ctx.calls_used += 1
        remaining_budget = ctx.max_output_tokens - ctx.output_tokens_reserved
        if remaining_budget <= 0:
            raise WorkflowBudgetError(
                f"Workflow output budget exceeded ({ctx.max_output_tokens} reserved tokens)."
            )

        max_tokens = min(chain.max_tokens, remaining_budget)
        if ctx.request_max_tokens is not None:
            max_tokens = min(max_tokens, ctx.request_max_tokens)
        max_tokens = min(max_tokens, ctx.settings.max_output)
        ctx.output_tokens_reserved += max_tokens

        messages = self._build_messages(node, ctx)
        payload: dict[str, Any] = {
            "model": ctx.settings.model_alias,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": ctx.settings.temperature,
            "top_k": ctx.settings.top_k,
            "stream": False,
        }
        await ctx.emit(
            "call",
            {
                "chain": chain.id,
                "call": ctx.calls_used,
                "max_calls": ctx.max_calls,
                "max_tokens": max_tokens,
                "workflow_output_budget": ctx.max_output_tokens,
                "reserved_output_tokens": ctx.output_tokens_reserved,
            },
        )

        async def scheduler_emit(name: str, data: dict[str, Any]) -> None:
            await ctx.emit(name, {"chain": chain.id, **data})

        if ctx.stream_final and chain.final:
            pieces: list[str] = []
            payload["stream"] = True
            async for chunk in ctx.scheduler.stream_chat(payload, emit=scheduler_emit):
                text = self._stream_text(chunk)
                if text:
                    pieces.append(text)
                    await ctx.emit("token", {"text": text})
            return "".join(pieces)

        response = await ctx.scheduler.run_chat(payload, emit=scheduler_emit)
        return self._response_text(response)

    def _build_messages(self, node: ChainNode, ctx: ExecutionContext) -> list[dict[str, str]]:
        chain_id = node.chain_id
        format_rule = self._format_rule(ctx.route, ctx.response_format)
        memory_text = self._memory_text(ctx.session_memory)

        if chain_id == "classify_intent":
            return [
                {
                    "role": "system",
                    "content": (
                        "Identify the user's intent in one compact sentence. "
                        "Return only that sentence; do not solve the request."
                    ),
                },
                {"role": "user", "content": ctx.message},
            ]

        if chain_id == "compose_structured":
            intent = ctx.memory.get("intent", "")
            return [
                {
                    "role": "system",
                    "content": (
                        "Produce a useful structured response from the request and extracted intent. "
                        f"{format_rule} Do not mention the harness or internal workflow."
                    ),
                },
                {
                    "role": "user",
                    "content": f"INTENT:\n{intent}\n\nREQUEST:\n{ctx.message}",
                },
            ]

        if chain_id == "draft":
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Draft a strong answer to the current request. Preserve important details, "
                        f"but stay bounded. {format_rule} {memory_text}"
                    ).strip(),
                }
            ]
            messages.extend(ctx.history)
            messages.append({"role": "user", "content": ctx.message})
            return messages

        if chain_id == "refine":
            draft = ctx.memory.get(node.input_from or "draft", "")
            return [
                {
                    "role": "system",
                    "content": (
                        "Improve the draft for correctness, clarity, and completeness without adding "
                        f"meta commentary. {format_rule}"
                    ),
                },
                {
                    "role": "user",
                    "content": f"REQUEST:\n{ctx.message}\n\nDRAFT:\n{draft}",
                },
            ]

        if chain_id == "answer_chat":
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Reply naturally and conversationally to the current user. Be concise but useful. "
                        f"{format_rule} {memory_text}"
                    ).strip(),
                }
            ]
            messages.extend(ctx.history)
            messages.append({"role": "user", "content": ctx.message})
            return messages

        return [
            {
                "role": "system",
                "content": (
                    "Answer the current request directly. Avoid preamble and internal commentary. "
                    f"{format_rule} {memory_text}"
                ).strip(),
            },
            {"role": "user", "content": ctx.message},
        ]

    @staticmethod
    def _response_text(response: dict[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        return content if isinstance(content, str) else str(content)

    @staticmethod
    def _stream_text(chunk: dict[str, Any]) -> str:
        choices = chunk.get("choices") or []
        if not choices:
            return ""
        delta = choices[0].get("delta") or {}
        content = delta.get("content", "")
        return content if isinstance(content, str) else ""

    @staticmethod
    def _memory_text(memory: dict[str, str | None]) -> str:
        values = []
        for key in ("topic", "intent", "desired_style"):
            value = memory.get(key)
            if value:
                values.append(f"{key}={value}")
        return "Session context: " + "; ".join(values) + "." if values else ""

    @staticmethod
    def _format_rule(route: str, response_format: str) -> str:
        if response_format == "json":
            if route == "plan":
                return (
                    'Return only valid JSON with keys "summary", "steps", "risks", and "next". '
                    '"steps" and "risks" must be arrays.'
                )
            if route == "extract":
                return 'Return only valid JSON with keys "items" and "summary".'
            return "Return only valid JSON using a compact structure appropriate to the request."
        if response_format == "text":
            return "Use plain text, not Markdown."
        if route == "plan":
            return "Use concise Markdown with a summary, ordered steps, risks, and next action."
        if route == "extract":
            return "Use concise Markdown lists for extracted information."
        return "Use concise Markdown only when it improves readability."
