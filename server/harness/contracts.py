from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChainSpec:
    id: str
    max_tokens: int
    final: bool = False


@dataclass(frozen=True, slots=True)
class ChainNode:
    chain_id: str
    writes: str | None = None
    input_from: str | None = None


@dataclass(frozen=True, slots=True)
class SequenceNode:
    children: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class SwitchNode:
    source: str
    cases: dict[str, object]
    default: object


@dataclass(frozen=True, slots=True)
class LoopNode:
    child: object
    max_iterations: int


@dataclass(frozen=True, slots=True)
class WorkflowRefNode:
    workflow_id: str


@dataclass(frozen=True, slots=True)
class WorkflowSpec:
    id: str
    root: object


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    id: str
    workflow_id: str
    max_calls: int
    max_output_tokens: int
    title: str
