"""Accumulates token, latency, and cost telemetry across a campaign run."""
import threading

from pydantic import BaseModel, ConfigDict

from cf_agent.schemas import Usage


class CallRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    latency_s: float
    attempts: int


class LabelTotals(BaseModel):
    calls: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class RunSummary(BaseModel):
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cost_complete: bool
    latency_s: float
    retries: int
    by_label: dict[str, LabelTotals]


class CostTracker:
    def __init__(self) -> None:
        self._records: list[CallRecord] = []
        self._lock = threading.Lock()

    def record_call(
        self,
        *,
        label: str,
        provider: str,
        model: str,
        usage: Usage,
        cost_usd: float | None,
        latency_s: float,
        attempts: int,
    ) -> None:
        rec = CallRecord(
            label=label,
            provider=provider,
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=cost_usd,
            latency_s=latency_s,
            attempts=attempts,
        )
        with self._lock:
            self._records.append(rec)

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self._records)

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def summary(self) -> RunSummary:
        records = self.records
        by_label: dict[str, LabelTotals] = {}
        for r in records:
            t = by_label.setdefault(r.label, LabelTotals())
            t.calls += 1
            t.total_tokens += r.prompt_tokens + r.completion_tokens
            t.cost_usd += r.cost_usd or 0.0
        prompt = sum(r.prompt_tokens for r in records)
        completion = sum(r.completion_tokens for r in records)
        return RunSummary(
            calls=len(records),
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            cost_usd=sum(r.cost_usd or 0.0 for r in records),
            cost_complete=all(r.cost_usd is not None for r in records),
            latency_s=sum(r.latency_s for r in records),
            retries=sum(r.attempts - 1 for r in records),
            by_label=by_label,
        )
