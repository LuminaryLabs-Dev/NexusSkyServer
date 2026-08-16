from __future__ import annotations

from .contracts import (
    ChainNode,
    ChainSpec,
    HarnessSpec,
    LoopNode,
    SequenceNode,
    SwitchNode,
    WorkflowRefNode,
    WorkflowSpec,
)


CHAINS: dict[str, ChainSpec] = {
    "classify_intent": ChainSpec("classify_intent", max_tokens=48),
    "answer_direct": ChainSpec("answer_direct", max_tokens=96, final=True),
    "answer_chat": ChainSpec("answer_chat", max_tokens=128, final=True),
    "compose_structured": ChainSpec("compose_structured", max_tokens=192, final=True),
    "draft": ChainSpec("draft", max_tokens=144),
    "refine": ChainSpec("refine", max_tokens=160, final=True),
}

WORKFLOWS: dict[str, WorkflowSpec] = {
    "workflow.direct": WorkflowSpec(
        "workflow.direct",
        ChainNode("answer_direct", writes="final"),
    ),
    "workflow.chat": WorkflowSpec(
        "workflow.chat",
        ChainNode("answer_chat", writes="final"),
    ),
    "workflow.structured": WorkflowSpec(
        "workflow.structured",
        SequenceNode(
            (
                ChainNode("classify_intent", writes="intent"),
                ChainNode("compose_structured", writes="final"),
            )
        ),
    ),
    "workflow.refined": WorkflowSpec(
        "workflow.refined",
        SequenceNode(
            (
                ChainNode("draft", writes="draft"),
                LoopNode(
                    ChainNode("refine", writes="final", input_from="draft"),
                    max_iterations=1,
                ),
            )
        ),
    ),
    "workflow.smart": WorkflowSpec(
        "workflow.smart",
        SwitchNode(
            source="route",
            cases={
                "direct": WorkflowRefNode("workflow.direct"),
                "conversational": WorkflowRefNode("workflow.chat"),
                "structured": WorkflowRefNode("workflow.structured"),
                "plan": WorkflowRefNode("workflow.structured"),
                "extract": WorkflowRefNode("workflow.structured"),
                "deep": WorkflowRefNode("workflow.refined"),
            },
            default=WorkflowRefNode("workflow.chat"),
        ),
    ),
}

HARNESSES: dict[str, HarnessSpec] = {
    "sky.direct": HarnessSpec("sky.direct", "workflow.direct", max_calls=1, max_output_tokens=96, title="Direct Reply"),
    "sky.chat": HarnessSpec("sky.chat", "workflow.chat", max_calls=1, max_output_tokens=128, title="Conversation Reply"),
    "sky.refine": HarnessSpec("sky.refine", "workflow.refined", max_calls=2, max_output_tokens=256, title="Refined Reply"),
    "sky.structured": HarnessSpec(
        "sky.structured",
        "workflow.structured",
        max_calls=2,
        max_output_tokens=256,
        title="Structured Reply",
    ),
    "sky.smart": HarnessSpec("sky.smart", "workflow.smart", max_calls=3, max_output_tokens=320, title="Smart Reply"),
}

ROUTE_HARNESS: dict[str, str] = {
    "direct": "sky.direct",
    "conversational": "sky.chat",
    "structured": "sky.structured",
    "plan": "sky.structured",
    "extract": "sky.structured",
    "deep": "sky.refine",
}
