"""Provider protocol and LLM exception hierarchy."""
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from cf_agent.schemas import ChatMessage, StreamChunk, ToolCall, ToolSpec, Usage


class LLMError(RuntimeError):
    """Raised for LLM-layer failures (empty answer, unsupported provider, ...)."""


class LLMTransientError(LLMError):
    """Temporary failure (rate limit, server hiccup, timeout). Safe to retry."""


class LLMValidationError(LLMError):
    """Model kept returning output that does not match the required schema."""


@dataclass(frozen=True)
class ProviderTurnResult:
    """Raw output from one multi-turn tool-capable LLM call."""

    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    raw_content: Any = None


class LLMProvider(Protocol):
    name: str
    model: str

    def stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        ...

    def generate_turn(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
    ) -> ProviderTurnResult:
        ...
