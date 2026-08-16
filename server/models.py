from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[Any] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=0)
    stop: str | list[str] | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_k: int | None = Field(default=None, ge=0)
    stop: str | list[str] | None = None


ResponseMode = Literal[
    "auto",
    "direct",
    "conversational",
    "structured",
    "plan",
    "extract",
]
ResponseFormat = Literal["text", "markdown", "json"]


class RespondRequest(BaseModel):
    session: str | None = None
    message: str = Field(min_length=1)
    mode: ResponseMode = "auto"
    format: ResponseFormat = "markdown"
    stream: bool = False
    max_tokens: int | None = Field(default=None, gt=0)


class SessionCreateRequest(BaseModel):
    desired_style: str | None = Field(default=None, max_length=200)
