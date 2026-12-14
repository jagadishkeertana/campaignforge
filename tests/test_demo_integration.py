from pathlib import Path

from cf_agent.config import Settings
from cf_agent.demo import build_default_registry, run_campaign_turn
from cf_agent.llm.base import ProviderTurnResult
from cf_agent.llm.client import LLMClient
from cf_agent.llm.tracker import CostTracker
from cf_agent.memory.short_term import ConversationMemoryManager
from cf_agent.schemas import ChatMessage, StreamChunk, ToolCall, Usage


class ScriptedCampaignProvider:
    name = "gemini"
    model = "gemini-3.5-flash-lite"

    def __init__(self, turns: list[ProviderTurnResult], summary_text: str = "- Summary") -> None:
        self._turns = list(turns)
        self._summary_text = summary_text
        self.recorded_messages: list[list[ChatMessage]] = []
        self.recorded_systems: list[str | None] = []

    def stream(self, prompt, **kwargs):
        yield StreamChunk(
            text=self._summary_text,
            usage=Usage(prompt_tokens=20, completion_tokens=10),
        )

    def generate_turn(self, messages, **kwargs) -> ProviderTurnResult:
        self.recorded_messages.append(list(messages))
        self.recorded_systems.append(kwargs.get("system"))
        return self._turns.pop(0)


def test_end_to_end_campaign_rag_memory_and_copy_deck_export(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'sched.db').as_posix()}"
    mem_url = f"sqlite:///{(tmp_path / 'mem.db').as_posix()}"
    settings = Settings(
        output_dir=tmp_path,
        brand_docs_dir=tmp_path / "brand_docs",
        rag_index_dir=tmp_path / "rag_index",
        database_url=db_url,
        memory_db_url=mem_url,
        embedding_provider="local",
        image_provider="procedural",
        publish_mode="sandbox",
    )
    registry, brand_index, mem_store, post_store = build_default_registry(settings)

    # Pre-seed an updated hex override in Long-Term Memory to test injection.
    mem_store.upsert_rule("primary_hex", "#0F172A", category="visual")
    mem_store.upsert_rule("accent_hex", "#3B82F6", category="visual")

    provider = ScriptedCampaignProvider(
        [
            # Turn 1, iter 1: Search brand guidelines + allocate budget + generate LinkedIn banner
            ProviderTurnResult(
                text="",
                tool_calls=[
                    ToolCall(
                        name="search_brand_guidelines",
                        args={"query": "ForgeFlow 42% faster launch LinkedIn tone", "top_k": 3},
                        id="c1",
                    ),
                    ToolCall(
                        name="allocate_budget_and_schedule",
                        args={
                            "total_budget_usd": 6000,
                            "duration_days": 14,
                            "youtube_pct": 30,
                            "instagram_pct": 20,
                            "linkedin_pct": 50,
                            "start_date": "2026-06-01",
                            "csv_filename": "campaign_schedule.csv",
                        },
                        id="c2",
                    ),
                    ToolCall(
                        name="generate_marketing_banner",
                        args={
                            "platform": "linkedin",
                            "visual_prompt": "Dark slate geometric B2B AI workflow nodes",
                            "headline": "Cut Launch Prep 42%",
                            "cta": "Book a demo",
                            "filename_prefix": "week1",
                        },
                        id="c3",
                    ),
                ],
                usage=Usage(prompt_tokens=100, completion_tokens=40),
            ),
            # Turn 1, iter 2: Final cited copy summary
            ProviderTurnResult(
                text=(
                    "LinkedIn Copy: Cut campaign launch preparation by 42% "
                    "[Product_Fact_Sheet_ForgeFlow.pdf, Page 1] with SOC 2 Type II security "
                    "[Product_Fact_Sheet_ForgeFlow.pdf, Page 3].\n"
                    "YouTube Hook: Spending 12 hours a week on campaign ops? "
                    "[Past_Campaign_Playbooks.pdf, Page 2]"
                ),
                tool_calls=[],
                usage=Usage(prompt_tokens=150, completion_tokens=50),
            ),
            # Turn 2, iter 1: User asks to make LinkedIn tone more executive & regenerate banner
            ProviderTurnResult(
                text="",
                tool_calls=[
                    ToolCall(
                        name="save_brand_rule",
                        args={
                            "category": "tone",
                            "key": "linkedin_tone",
                            "value": "Boardroom executive, zero emojis, ROI-led",
                        },
                        id="c4",
                    ),
                    ToolCall(
                        name="generate_marketing_banner",
                        args={
                            "platform": "linkedin",
                            "visual_prompt": "Minimal executive dark slate workflow blueprint",
                            "headline": "Executive AI Ops at 99.95% SLA",
                            "cta": "Book a demo",
                            "filename_prefix": "week1_exec",
                        },
                        id="c5",
                    ),
                ],
                usage=Usage(prompt_tokens=120, completion_tokens=45),
            ),
            # Turn 2, iter 2: Final response
            ProviderTurnResult(
                text=(
                    "Updated LinkedIn executive copy citing 99.95% uptime SLA "
                    "[Product_Fact_Sheet_ForgeFlow.pdf, Page 2] and regenerated LinkedIn banner."
                ),
                tool_calls=[],
                usage=Usage(prompt_tokens=140, completion_tokens=30),
            ),
        ]
    )

    tracker = CostTracker()
    client = LLMClient(provider, sleep=lambda _: None, tracker=tracker)
    conv_memory = ConversationMemoryManager(summary_trigger_turns=2, keep_recent_turns=1)

    try:
        res1, deck1 = run_campaign_turn(
            client,
            registry,
            "Launch B2B campaign for ForgeFlow AI",
            settings=settings,
            brand_index=brand_index,
            memory_store=mem_store,
            conversation_memory=conv_memory,
        )
        assert not res1.reached_max_iterations
        assert deck1.is_file()
        deck1_text = deck1.read_text(encoding="utf-8")
        assert "[Product_Fact_Sheet_ForgeFlow.pdf, Page 1]" in deck1_text
        assert "Citation Check Status:** PASS" in deck1_text
        assert "Brand Compliance Status:** PASS" in deck1_text
        assert "campaign_schedule.csv" in deck1_text
        assert (tmp_path / "campaign_schedule.csv").is_file()

        banner1_path = Path(res1.steps[2].result.data["output_path"])
        assert banner1_path.is_file()
        assert res1.steps[2].result.data["primary_hex"] == "#0F172A"

        # Turn 2: multi-turn refinement
        res2, deck2 = run_campaign_turn(
            client,
            registry,
            "Make the LinkedIn tone more executive and regenerate the banner",
            settings=settings,
            brand_index=brand_index,
            memory_store=mem_store,
            conversation_memory=conv_memory,
        )
        assert not res2.reached_max_iterations
        # Verify Turn 2 received short-term context (both structured state & recent turns) and Long-Term Memory.
        turn2_user_msg = provider.recorded_messages[2][0].text
        assert "Active Campaign State (Exact Artifacts)" in turn2_user_msg
        assert str(banner1_path) in turn2_user_msg
        assert "campaign_schedule.csv" in turn2_user_msg
        assert "Recent Conversation Turns" in turn2_user_msg
        assert "Launch B2B campaign for ForgeFlow AI" in turn2_user_msg
        assert "Persistent Long-Term Brand Memory" in (provider.recorded_systems[0] or "")

        # Verify persistent rule was updated in SQLite.
        tone_rule = mem_store.get_rule("linkedin_tone", category="tone")
        assert tone_rule is not None
        assert "Boardroom executive" in tone_rule["value"]

        deck2_text = deck2.read_text(encoding="utf-8")
        assert "[Product_Fact_Sheet_ForgeFlow.pdf, Page 2]" in deck2_text
        assert Path(res2.steps[1].result.data["output_path"]).is_file()
    finally:
        mem_store.dispose()
        post_store.dispose()
