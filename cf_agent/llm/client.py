"""Provider-independent LLM client: streams, retries, structured JSON, and tool turns."""
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from cf_agent.config import Settings, get_settings
from cf_agent.llm.base import (
    LLMError,
    LLMProvider,
    LLMTransientError,
    LLMValidationError,
)
from cf_agent.llm.gemini_provider import GeminiProvider
from cf_agent.llm.pricing import PRICES, ModelPrice, estimate_cost
from cf_agent.llm.tracker import CostTracker
from cf_agent.schemas import (
    ChatMessage,
    LLMResponse,
    ToolSpec,
    ToolTurnResponse,
    Usage,
)

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    parsed: T
    responses: list[LLMResponse]

    @property
    def repairs(self) -> int:
        return len(self.responses) - 1

    @property
    def cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.responses]
        return None if any(c is None for c in costs) else sum(costs)  # type: ignore[arg-type]


def _repair_prompt(original: str, bad_output: str, exc: ValidationError) -> str:
    problems = "\n".join(
        f"- {'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
        for e in exc.errors(include_url=False)[:10]
    )
    return (
        f"{original}\n\n"
        "Your previous answer did not match the required JSON schema.\n"
        f"Problems found:\n{problems}\n\n"
        f"Your previous answer was:\n{bad_output}\n\n"
        "Return a corrected JSON object only."
    )


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        max_delay_s: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        tracker: CostTracker | None = None,
        prices: Mapping[tuple[str, str], ModelPrice] | None = None,
    ) -> None:
        self._provider = provider
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._max_delay_s = max_delay_s
        self._sleep = sleep
        self._jitter = jitter
        self.tracker = tracker
        self._prices = PRICES if prices is None else prices

    def _backoff_delay(self, retry_number: int) -> float:
        ceiling = min(self._max_delay_s, self._base_delay_s * (2**retry_number))
        return self._jitter(0.0, ceiling)

    def _record_telemetry(
        self, label: str, usage: Usage, latency_s: float, attempts: int
    ) -> float | None:
        cost_usd = estimate_cost(
            self._provider.name, self._provider.model, usage, self._prices
        )
        if self.tracker is not None:
            self.tracker.record_call(
                label=label,
                provider=self._provider.name,
                model=self._provider.model,
                usage=usage,
                cost_usd=cost_usd,
                latency_s=latency_s,
                attempts=attempts,
            )
        return cost_usd

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
        on_token: Callable[[str], None] | None = None,
        label: str = "default",
    ) -> LLMResponse:
        start = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            parts: list[str] = []
            usage = Usage()
            first_token_s: float | None = None
            try:
                for chunk in self._provider.stream(
                    prompt,
                    system=system,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_schema=response_schema,
                ):
                    if chunk.usage is not None:
                        usage = chunk.usage
                    if chunk.text:
                        if first_token_s is None:
                            first_token_s = time.perf_counter() - start
                        parts.append(chunk.text)
                        if on_token is not None:
                            on_token(chunk.text)
                break
            except LLMTransientError as exc:
                if first_token_s is not None and on_token is not None:
                    raise LLMTransientError(
                        f"{exc} (failed mid-stream after output was delivered; not retried)"
                    ) from exc
                if attempt > self._max_retries:
                    raise LLMTransientError(
                        f"{exc} (gave up after {attempt} attempts)"
                    ) from exc
                self._sleep(self._backoff_delay(attempt - 1))

        text = "".join(parts)
        if not text.strip():
            raise LLMError(
                "Model returned no text (it may have been blocked or hit the token limit)."
            )
        latency_s = time.perf_counter() - start
        cost_usd = self._record_telemetry(label, usage, latency_s, attempt)
        return LLMResponse(
            text=text,
            provider=self._provider.name,
            model=self._provider.model,
            usage=usage,
            latency_s=latency_s,
            time_to_first_token_s=first_token_s,
            attempts=attempt,
            cost_usd=cost_usd,
        )

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
        max_repairs: int = 2,
        label: str = "structured",
    ) -> StructuredResult[T]:
        json_schema = schema.model_json_schema()
        responses: list[LLMResponse] = []
        current_prompt = prompt
        last_error: ValidationError | None = None
        for _ in range(max_repairs + 1):
            resp = self.generate(
                current_prompt,
                system=system,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=json_schema,
                label=label,
            )
            responses.append(resp)
            try:
                return StructuredResult(schema.model_validate_json(resp.text), responses)
            except ValidationError as exc:
                last_error = exc
                current_prompt = _repair_prompt(prompt, resp.text, exc)
        raise LLMValidationError(
            f"Model output still invalid after {max_repairs + 1} attempts: "
            f"{last_error.error_count() if last_error else '?'} problem(s)."
        ) from last_error

    def generate_turn(
        self,
        messages: list[ChatMessage],
        *,
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
        label: str = "tool_turn",
    ) -> ToolTurnResponse:
        """Run one multi-turn call that may return text, tool calls, or both."""
        start = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            try:
                raw = self._provider.generate_turn(
                    messages,
                    system=system,
                    tools=tools,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                break
            except LLMTransientError as exc:
                if attempt > self._max_retries:
                    raise LLMTransientError(
                        f"{exc} (gave up after {attempt} attempts)"
                    ) from exc
                self._sleep(self._backoff_delay(attempt - 1))

        if not raw.text.strip() and not raw.tool_calls:
            raise LLMError("Model returned neither text nor tool calls.")

        latency_s = time.perf_counter() - start
        cost_usd = self._record_telemetry(label, raw.usage, latency_s, attempt)
        return ToolTurnResponse(
            text=raw.text,
            tool_calls=raw.tool_calls,
            provider=self._provider.name,
            model=self._provider.model,
            usage=raw.usage,
            latency_s=latency_s,
            attempts=attempt,
            cost_usd=cost_usd,
            raw_content=raw.raw_content,
        )


def build_client(
    settings: Settings | None = None, tracker: CostTracker | None = None
) -> LLMClient:
    settings = settings or get_settings()
    if settings.default_provider == "gemini":
        provider = GeminiProvider(
            api_key=settings.require_key("gemini"),
            model=settings.gemini_model,
            timeout_s=settings.request_timeout_s,
        )
        return LLMClient(provider, max_retries=settings.max_retries, tracker=tracker)
    raise LLMError(f"Unsupported provider: {settings.default_provider}")
