import pytest
from PIL import Image

from cf_agent.llm.base import LLMError, ProviderTurnResult
from cf_agent.llm.client import LLMClient
from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.memory.short_term import ConversationMemoryManager
from cf_agent.schemas import ToolCall, Usage
from cf_agent.tools.banner import ProceduralImageGenerator, build_banner_tool
from cf_agent.tools.memory import (
    build_list_brand_rules_tool,
    build_recall_campaign_learnings_tool,
    build_save_brand_rule_tool,
    build_save_campaign_learning_tool,
)
from cf_agent.tools.registry import ToolRegistry


def test_long_term_memory_persists_across_sessions_and_seeds_once(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'memory.db').as_posix()}"
    store1 = BrandMemoryStore(db_url, default_brand_name="CampaignForge")
    try:
        seeded = store1.seed_defaults()
        assert len(seeded) >= 5
        store1.upsert_rule(
            "primary_hex", "#112233", category="visual", source="user_instruction"
        )
        store1.upsert_rule(
            "linkedin_emojis",
            "Never use emojis on LinkedIn",
            category="platform_rule",
            source="user_instruction",
        )
    finally:
        store1.dispose()

    # Re-open in a fresh store instance simulating a new session.
    store2 = BrandMemoryStore(db_url, default_brand_name="CampaignForge")
    try:
        store2.seed_defaults()  # Must not overwrite user's #112233!
        defaults = store2.get_banner_defaults()
        assert defaults["primary_hex"] == "#112233"
        assert defaults["accent_hex"] == "#3B82F6"
        assert "Never use emojis on LinkedIn" in store2.format_for_prompt()

        snap = tmp_path / "mem_export.json"
        store2.export_json(snap)
        assert snap.is_file()
        assert store2.delete_rule("primary_hex", category="visual") == 1
        assert store2.import_json(snap) >= 5
        assert store2.get_banner_defaults()["primary_hex"] == "#112233"
    finally:
        store2.dispose()


def test_banner_tool_auto_injects_long_term_memory_hex_colors(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'mem_banner.db').as_posix()}"
    mem_store = BrandMemoryStore(db_url, default_brand_name="ForgeCorp")
    try:
        mem_store.upsert_rule("brand_name", "ForgeCorp", category="visual")
        mem_store.upsert_rule("primary_hex", "#102030", category="visual")
        mem_store.upsert_rule("accent_hex", "#FF5500", category="visual")

        reg = ToolRegistry()
        reg.register(
            build_banner_tool(
                ProceduralImageGenerator(),
                output_dir=tmp_path,
                memory_store=mem_store,
                default_brand_name="ForgeCorp",
            )
        )
        reg.register(build_save_brand_rule_tool(mem_store, brand_name="ForgeCorp"))
        reg.register(build_list_brand_rules_tool(mem_store, brand_name="ForgeCorp"))

        # Omit primary_hex, accent_hex, brand_name -> injected from Long-Term Memory.
        res = reg.execute(
            ToolCall(
                name="generate_marketing_banner",
                args={
                    "platform": "linkedin",
                    "visual_prompt": "Clean executive workflow architecture",
                    "headline": "Cut launch time by 42%",
                    "cta": "Book a demo",
                },
            )
        )
        assert res.ok
        assert res.data["brand_name"] == "ForgeCorp"
        assert res.data["primary_hex"] == "#102030"
        assert res.data["accent_hex"] == "#FF5500"
        with Image.open(res.data["output_path"]) as img:
            assert img.size == (1200, 628)

        # Save a new rule via tool and confirm list_brand_rules sees it.
        save_res = reg.execute(
            ToolCall(
                name="save_brand_rule",
                args={
                    "category": "platform_rule",
                    "key": "youtube_hook",
                    "value": "YouTube videos must open with a 5-second hook",
                },
            )
        )
        assert save_res.ok
        list_res = reg.execute(
            ToolCall(name="list_brand_rules", args={"category": "platform_rule"})
        )
        assert list_res.ok
        assert list_res.data["count"] == 1
        assert list_res.data["rules"][0]["key"] == "youtube_hook"
    finally:
        mem_store.dispose()


def test_short_term_rolling_summary_compacts_with_llm_and_fallback():
    class FakeSummaryProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def stream(self, prompt, **kwargs):
            from cf_agent.schemas import StreamChunk

            yield StreamChunk(
                text="- Campaign: ForgeFlow B2B Launch ($6,000)\n- LinkedIn banner created.",
                usage=Usage(prompt_tokens=40, completion_tokens=15),
            )

        def generate_turn(self, messages, **kwargs) -> ProviderTurnResult:  # pragma: no cover
            raise NotImplementedError

    client = LLMClient(FakeSummaryProvider(), sleep=lambda _: None)
    mgr = ConversationMemoryManager(summary_trigger_turns=4, keep_recent_turns=2)

    mgr.record_turn("Launch B2B campaign", "Created initial plan.", llm_client=client)
    mgr.record_turn("Generate LinkedIn banner", "Saved linkedin.png.", llm_client=client)
    mgr.record_turn("Make LinkedIn tone executive", "Updated copy without emojis.", llm_client=client)
    assert mgr.rolling_summary == ""

    # 4th turn hits summary_trigger_turns=4 -> compacts first 2 turns, keeps recent 2.
    mgr.record_turn("Add YouTube 5s hook", "Added 5-second hook.", llm_client=client)
    assert "ForgeFlow B2B Launch" in mgr.rolling_summary
    assert len(mgr.turns) == 2
    assert [t.turn_index for t in mgr.turns] == [3, 4]
    ctx = mgr.build_context_block()
    assert "Rolling Summary of Earlier Turns" in ctx
    assert "Turn 3 User" in ctx

    # Deterministic fallback when LLM summarization fails.
    class BrokenProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        def stream(self, prompt, **kwargs):
            raise LLMError("offline")

        def generate_turn(self, messages, **kwargs):  # pragma: no cover
            raise NotImplementedError

    broken_client = LLMClient(BrokenProvider(), sleep=lambda _: None)
    mgr2 = ConversationMemoryManager(summary_trigger_turns=3, keep_recent_turns=1)
    mgr2.record_turn("First ask", "First answer", llm_client=broken_client)
    mgr2.record_turn("Second ask", "Second answer", llm_client=broken_client)
    mgr2.record_turn("Third ask", "Third answer", llm_client=broken_client)
    assert "Turn 1 user asked" in mgr2.rolling_summary
    assert len(mgr2.turns) == 1


def test_memory_edge_cases_isolation_invalid_hex_override_and_multi_compaction(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'edge_mem.db').as_posix()}"
    store = BrandMemoryStore(db_url, default_brand_name="BrandA")
    try:
        # Multi-brand isolation & invalid hex fallback.
        store.upsert_rule("primary_hex", "not-a-hex", category="visual", brand_name="BrandA")
        store.upsert_rule("primary_hex", "#ABCDEF", category="visual", brand_name="BrandB")
        assert store.get_banner_defaults("BrandA")["primary_hex"] == "#0F172A"
        assert store.get_banner_defaults("BrandB")["primary_hex"] == "#ABCDEF"
        assert store.delete_rule("nonexistent_key") == 0

        # Explicit banner arguments override Long-Term Memory defaults.
        store.upsert_rule("primary_hex", "#112233", category="visual", brand_name="BrandA")
        reg = ToolRegistry()
        reg.register(
            build_banner_tool(
                ProceduralImageGenerator(),
                output_dir=tmp_path,
                memory_store=store,
                default_brand_name="BrandA",
            )
        )
        override_res = reg.execute(
            ToolCall(
                name="generate_marketing_banner",
                args={
                    "platform": "instagram",
                    "visual_prompt": "Geometric indigo backdrop",
                    "headline": "Override Test",
                    "cta": "Learn more",
                    "primary_hex": "#AA1122",
                },
            )
        )
        assert override_res.ok
        assert override_res.data["primary_hex"] == "#AA1122"
        assert override_res.data["accent_hex"] == "#3B82F6"
    finally:
        store.dispose()

    # Short-term manager edge cases: constructor bounds, empty state, and multi-cycle compaction.
    with pytest.raises(ValueError):
        ConversationMemoryManager(summary_trigger_turns=4, keep_recent_turns=0)
    with pytest.raises(ValueError):
        ConversationMemoryManager(summary_trigger_turns=3, keep_recent_turns=3)

    mgr = ConversationMemoryManager(summary_trigger_turns=3, keep_recent_turns=2)
    assert mgr.build_context_block() == ""
    assert mgr.compact() == ""

    for idx in range(1, 8):
        mgr.record_turn(f"Iteration {idx} request " + ("x" * 100), f"Response {idx} " + ("y" * 180))
    assert len(mgr.turns) == 2
    assert [t.turn_index for t in mgr.turns] == [6, 7]
    assert len(mgr.rolling_summary) <= 2000
    assert "Turn 5 user asked" in mgr.rolling_summary


def test_hybrid_short_term_state_and_episodic_long_term_learnings(tmp_path):
    # 1. Structured CampaignSessionState survives turn compaction with exact paths.
    from types import SimpleNamespace

    mgr = ConversationMemoryManager(summary_trigger_turns=3, keep_recent_turns=1)
    step_banner = SimpleNamespace(
        call=SimpleNamespace(name="generate_marketing_banner", args={}),
        result=SimpleNamespace(
            ok=True,
            data={"platform": "linkedin", "output_path": "outputs/banners/li_v1.png"},
        ),
    )
    step_csv = SimpleNamespace(
        call=SimpleNamespace(name="allocate_budget_and_schedule", args={}),
        result=SimpleNamespace(
            ok=True,
            data={"schedule_csv_path": "outputs/q2_schedule.csv"},
        ),
    )
    mgr.record_turn("Turn 1 launch", "Created LinkedIn banner.", steps=[step_banner, step_csv])
    mgr.record_turn("Turn 2 tweet", "Drafted follow-up.")
    mgr.record_turn("Turn 3 refine", "Refined CTA.")  # Triggers compaction of turns 1-2

    ctx = mgr.build_context_block()
    assert "Active Campaign State (Exact Artifacts)" in ctx
    assert "outputs/banners/li_v1.png" in ctx
    assert "outputs/q2_schedule.csv" in ctx

    # 2. Episodic Long-Term Memory (save_campaign_learning + recall_campaign_learnings).
    db_url = f"sqlite:///{(tmp_path / 'episodic.db').as_posix()}"
    store = BrandMemoryStore(db_url, default_brand_name="CampaignForge")
    try:
        reg = ToolRegistry()
        reg.register(build_save_campaign_learning_tool(store))
        reg.register(build_recall_campaign_learnings_tool(store))

        r1 = reg.execute(
            ToolCall(
                name="save_campaign_learning",
                args={
                    "platform": "linkedin",
                    "topic": "Webinar CTA A/B test",
                    "insight": "Book a demo CTA outperformed Download Whitepaper on LinkedIn.",
                    "outcome_metric": "+18% CTR",
                },
            )
        )
        r2 = reg.execute(
            ToolCall(
                name="save_campaign_learning",
                args={
                    "platform": "youtube",
                    "topic": "5-second problem hook",
                    "insight": "Opening YouTube pre-roll with a 5-second workflow pain hook lifted VTR.",
                    "outcome_metric": "41% 30s VTR",
                },
            )
        )
        assert r1.ok and r2.ok

        recall_li = reg.execute(
            ToolCall(
                name="recall_campaign_learnings",
                args={"query": "LinkedIn CTA CTR", "platform": "linkedin", "top_k": 3},
            )
        )
        assert recall_li.ok
        assert recall_li.data["count"] == 1
        assert "Book a demo" in recall_li.data["learnings"][0]["insight"]
    finally:
        store.dispose()

