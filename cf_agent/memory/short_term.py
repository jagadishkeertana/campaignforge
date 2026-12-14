"""Short-term memory: Rolling conversation summary + structured campaign artifact scratchpad."""
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from cf_agent.llm.base import LLMError
from cf_agent.llm.client import LLMClient


class ConversationTurn(BaseModel):
    model_config = ConfigDict(frozen=True)

    turn_index: int = Field(ge=1)
    user_prompt: str
    assistant_summary: str
    tool_highlights: list[str] = Field(default_factory=list)
    created_at: str


class CampaignSessionState(BaseModel):
    """Deterministic structured scratchpad preserving exact file paths, IDs, and citations."""

    latest_banners: dict[str, str] = Field(default_factory=dict)
    latest_csv_path: str | None = None
    queued_posts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cited_sources: list[str] = Field(default_factory=list)
    saved_rules: dict[str, str] = Field(default_factory=dict)

    def update_from_steps(self, steps: list[Any]) -> None:
        for step in steps:
            if not getattr(step.result, "ok", False) or not step.result.data:
                continue
            name = step.call.name
            data = step.result.data
            if name == "generate_marketing_banner":
                plat = str(data.get("platform", "")).lower()
                out = str(data.get("output_path", ""))
                if plat and out:
                    self.latest_banners[plat] = out
            elif name == "allocate_budget_and_schedule":
                csv_path = data.get("schedule_csv_path") or data.get("csv_path")
                if csv_path:
                    self.latest_csv_path = str(csv_path)
            elif name == "schedule_social_post":
                plat = str(data.get("platform", "")).lower()
                if plat:
                    self.queued_posts[plat] = {
                        "queue_id": data.get("queue_id"),
                        "scheduled_timestamp": data.get("scheduled_timestamp"),
                        "banner_path": data.get("banner_path"),
                    }
            elif name == "save_brand_rule":
                rule = data.get("rule") or {}
                if rule.get("key") and rule.get("value"):
                    self.saved_rules[str(rule["key"])] = str(rule["value"])
            elif name == "search_brand_guidelines":
                for item in data.get("results") or []:
                    cit = item.get("citation")
                    if cit and cit not in self.cited_sources:
                        self.cited_sources.append(str(cit))

    def format_block(self) -> str:
        lines: list[str] = []
        if self.latest_banners:
            banners_str = ", ".join(
                f"{plat}={path}" for plat, path in sorted(self.latest_banners.items())
            )
            lines.append(f"- Latest Banners: {banners_str}")
        if self.latest_csv_path:
            lines.append(f"- Budget Schedule CSV: {self.latest_csv_path}")
        if self.queued_posts:
            queued_str = ", ".join(
                f"{plat}(id={info.get('queue_id')}, at={info.get('scheduled_timestamp')})"
                for plat, info in sorted(self.queued_posts.items())
            )
            lines.append(f"- Queued Posts: {queued_str}")
        if self.saved_rules:
            rules_str = "; ".join(
                f"{k}={v}" for k, v in sorted(self.saved_rules.items())
            )
            lines.append(f"- Session Brand Rule Updates: {rules_str}")
        if self.cited_sources:
            lines.append(f"- Verified Brand Sources Retrieved: {', '.join(self.cited_sources[:10])}")
        return "\n".join(lines)


def _deterministic_summarize(
    previous_summary: str, dropped_turns: list[ConversationTurn]
) -> str:
    """Zero-cost deterministic fallback summary preserving key campaign facts and paths."""
    bullets: list[str] = []
    if previous_summary.strip():
        bullets.append(previous_summary.strip())
    for turn in dropped_turns:
        tools_str = (
            f" Tools: {', '.join(turn.tool_highlights)}."
            if turn.tool_highlights
            else ""
        )
        snippet = " ".join(turn.assistant_summary.split())[:240]
        bullets.append(
            f"Turn {turn.turn_index} user asked: \"{turn.user_prompt[:140]}\" -> {snippet}{tools_str}"
        )
    combined = "\n".join(bullets)
    return combined[-2000:] if len(combined) > 2000 else combined


def _extract_tool_highlights(steps: list[Any]) -> list[str]:
    highlights: list[str] = []
    for step in steps:
        if not getattr(step.result, "ok", False) or not step.result.data:
            continue
        name = step.call.name
        data = step.result.data
        if name == "generate_marketing_banner":
            highlights.append(
                f"banner({data.get('platform')}:{data.get('output_path')})"
            )
        elif name == "allocate_budget_and_schedule":
            highlights.append(
                f"csv({data.get('schedule_csv_path') or data.get('csv_path')})"
            )
        elif name == "schedule_social_post":
            highlights.append(
                f"queued({data.get('platform')}#{data.get('queue_id')})"
            )
        elif name == "save_brand_rule":
            rule = data.get("rule") or {}
            highlights.append(f"saved_rule({rule.get('key') or data.get('key')})")
        elif name == "search_brand_guidelines":
            highlights.append(f"rag_hits({data.get('count', 0)})")
    return highlights


class ConversationMemoryManager:
    """Maintains structured artifact state, recent turns verbatim, and a rolling summary."""

    def __init__(
        self,
        *,
        summary_trigger_turns: int = 6,
        keep_recent_turns: int = 4,
    ) -> None:
        if keep_recent_turns < 1:
            raise ValueError("keep_recent_turns must be >= 1")
        if summary_trigger_turns <= keep_recent_turns:
            raise ValueError("summary_trigger_turns must be > keep_recent_turns")
        self.summary_trigger_turns = summary_trigger_turns
        self.keep_recent_turns = keep_recent_turns
        self.rolling_summary: str = ""
        self.turns: list[ConversationTurn] = []
        self.session_state = CampaignSessionState()
        self._next_index = 1

    def record_turn(
        self,
        user_prompt: str,
        assistant_response: str,
        *,
        steps: list[Any] | None = None,
        llm_client: LLMClient | None = None,
    ) -> ConversationTurn:
        step_list = steps or []
        self.session_state.update_from_steps(step_list)
        turn = ConversationTurn(
            turn_index=self._next_index,
            user_prompt=user_prompt.strip(),
            assistant_summary=assistant_response.strip(),
            tool_highlights=_extract_tool_highlights(step_list),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._next_index += 1
        self.turns.append(turn)

        if len(self.turns) >= self.summary_trigger_turns:
            self.compact(llm_client=llm_client)
        return turn

    def compact(self, *, llm_client: LLMClient | None = None) -> str:
        """Compress turns older than `keep_recent_turns` into `rolling_summary`."""
        if len(self.turns) <= self.keep_recent_turns:
            return self.rolling_summary

        cutoff = len(self.turns) - self.keep_recent_turns
        dropped = self.turns[:cutoff]
        self.turns = self.turns[cutoff:]

        if llm_client is not None:
            turns_text = "\n\n".join(
                f"Turn {t.turn_index}:\nUser: {t.user_prompt}\n"
                f"Assistant: {t.assistant_summary[:500]}\n"
                f"Artifacts: {', '.join(t.tool_highlights) or 'none'}"
                for t in dropped
            )
            prompt = (
                "Update the concise rolling summary of this marketing campaign conversation.\n"
                "Preserve campaign objective, target platforms, tone adjustments, exact file paths "
                "(PNGs, CSVs), queued post IDs, and cited brand constraints.\n\n"
                f"Previous summary:\n{self.rolling_summary or '(none)'}\n\n"
                f"New turns to fold in:\n{turns_text}\n\n"
                "Return a compact bullet summary under 180 words."
            )
            try:
                resp = llm_client.generate(
                    prompt,
                    system="You summarize multi-turn campaign agent sessions accurately without inventing details.",
                    temperature=0.1,
                    max_output_tokens=300,
                    label="short_term_memory_summary",
                )
                self.rolling_summary = resp.text.strip()
                return self.rolling_summary
            except LLMError:
                pass

        self.rolling_summary = _deterministic_summarize(self.rolling_summary, dropped)
        return self.rolling_summary

    def build_context_block(self) -> str:
        """Format active artifact state + rolling summary + recent turns for follow-up turns."""
        state_block = self.session_state.format_block()
        if not state_block and not self.rolling_summary and not self.turns:
            return ""
        parts: list[str] = []
        if state_block:
            parts.append(f"Active Campaign State (Exact Artifacts):\n{state_block}")
        if self.rolling_summary.strip():
            parts.append(f"Rolling Summary of Earlier Turns:\n{self.rolling_summary.strip()}")
        if self.turns:
            recent_lines = []
            for t in self.turns:
                artifacts = (
                    f" [Artifacts: {', '.join(t.tool_highlights)}]"
                    if t.tool_highlights
                    else ""
                )
                recent_lines.append(
                    f"- Turn {t.turn_index} User: {t.user_prompt}\n"
                    f"  Turn {t.turn_index} Assistant: {t.assistant_summary[:400]}{artifacts}"
                )
            parts.append("Recent Conversation Turns:\n" + "\n".join(recent_lines))
        return "\n\n".join(parts)
