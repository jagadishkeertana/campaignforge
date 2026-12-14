"""End-to-end Week 1 Demo (Pillars 1-4): Brand RAG + Memory -> banners, copy_deck.md, CSV, SQLite queue.

Single-turn CLI:
    python -m cf_agent.demo "Launch a 2-week lead-gen campaign..."

Interactive multi-turn CLI (short-term rolling summary + long-term memory):
    python -m cf_agent.demo --interactive
"""
import argparse
import sys
from pathlib import Path

from cf_agent.agent.loop import AgentRunResult, run_tool_loop
from cf_agent.config import Settings, get_settings
from cf_agent.llm.client import LLMClient, build_client
from cf_agent.llm.tracker import CostTracker
from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.memory.short_term import ConversationMemoryManager
from cf_agent.publishing.store import PostStore
from cf_agent.rag.citations import (
    check_brand_compliance,
    format_copy_deck_markdown,
    validate_citations,
)
from cf_agent.rag.store import HybridBrandIndex, build_or_load_brand_index
from cf_agent.tools.banner import build_banner_tool, build_image_generator
from cf_agent.tools.brand_rag import build_brand_search_tool
from cf_agent.tools.budget import build_budget_tool
from cf_agent.tools.memory import (
    build_list_brand_rules_tool,
    build_recall_campaign_learnings_tool,
    build_save_brand_rule_tool,
    build_save_campaign_learning_tool,
)
from cf_agent.tools.registry import ToolRegistry
from cf_agent.tools.scheduler import build_scheduler_tool
from cf_agent.tools.search import build_search_backend, build_search_tool

DEFAULT_CAMPAIGN_PROMPT = (
    "Launch a 2-week lead-gen campaign for ForgeFlow AI across LinkedIn, Instagram, "
    "and YouTube with a $6,000 budget starting 2026-06-01. First search our Brand "
    "Guidelines and Product Fact Sheet (and cite all specs with [Doc Name, Page X]), "
    "research competitors, allocate the budget and generate the CSV schedule, create "
    "all 3 platform banners using our brand colors, and queue one launch post per platform."
)


def build_default_registry(
    settings: Settings | None = None,
    *,
    brand_index: HybridBrandIndex | None = None,
    memory_store: BrandMemoryStore | None = None,
    post_store: PostStore | None = None,
) -> tuple[ToolRegistry, HybridBrandIndex, BrandMemoryStore, PostStore]:
    cfg = settings or get_settings()
    idx_cfg = cfg.model_copy(update={"rag_index_dir": cfg.effective_rag_index_dir()})
    index = brand_index or build_or_load_brand_index(idx_cfg)
    mem_store = memory_store or BrandMemoryStore(
        cfg.effective_memory_database_url(), default_brand_name=cfg.brand_name
    )
    mem_store.seed_defaults(brand_name=cfg.brand_name)
    p_store = post_store or PostStore(cfg.effective_database_url())

    registry = ToolRegistry()
    registry.register(build_brand_search_tool(index))
    registry.register(
        build_save_brand_rule_tool(mem_store, brand_name=cfg.brand_name)
    )
    registry.register(
        build_list_brand_rules_tool(mem_store, brand_name=cfg.brand_name)
    )
    registry.register(
        build_save_campaign_learning_tool(mem_store, brand_name=cfg.brand_name)
    )
    registry.register(
        build_recall_campaign_learnings_tool(mem_store, brand_name=cfg.brand_name)
    )
    registry.register(
        build_banner_tool(
            build_image_generator(cfg),
            output_dir=cfg.output_dir,
            allow_fallback=cfg.allow_image_fallback,
            memory_store=mem_store,
            default_brand_name=cfg.brand_name,
        )
    )
    registry.register(build_search_tool(backend=build_search_backend(cfg)))
    registry.register(build_budget_tool(output_dir=cfg.output_dir))
    registry.register(
        build_scheduler_tool(
            output_dir=cfg.output_dir,
            store=p_store,
            publish_mode=cfg.publish_mode,
        )
    )
    return registry, index, mem_store, p_store


def run_campaign_turn(
    client: LLMClient,
    registry: ToolRegistry,
    prompt: str,
    *,
    settings: Settings,
    brand_index: HybridBrandIndex,
    memory_store: BrandMemoryStore,
    conversation_memory: ConversationMemoryManager | None = None,
    max_iterations: int = 8,
    copy_deck_filename: str = "copy_deck.md",
) -> tuple[AgentRunResult, Path]:
    """Run one campaign agent turn and export `outputs/copy_deck.md` with citation audit."""
    result = run_tool_loop(
        client,
        registry,
        prompt,
        max_iterations=max_iterations,
        memory_store=memory_store,
        brand_name=settings.brand_name,
        conversation_memory=conversation_memory,
    )

    # Validate citations and brand compliance across final summary and scheduled post copies.
    combined_copy_parts = [result.final_text]
    platform_copies: dict[str, str] = {}
    for step in result.steps:
        if step.call.name == "schedule_social_post" and step.result.ok:
            post_copy = str(step.call.args.get("post_copy", "") or "")
            plat = str(step.call.args.get("platform", "") or "").lower()
            if post_copy:
                combined_copy_parts.append(post_copy)
                if plat:
                    platform_copies[plat] = post_copy
    combined_text = "\n".join(combined_copy_parts)
    citation_report = validate_citations(
        combined_text,
        brand_index.chunks,
        require_at_least_one_citation=False,
    )
    compliance_report = check_brand_compliance(
        full_text=combined_text,
        platform_copies=platform_copies,
        forbid_linkedin_emojis=True,
    )

    copy_deck_md = format_copy_deck_markdown(
        prompt=prompt,
        final_summary=result.final_text,
        steps=result.steps,
        memory_rules=memory_store.list_rules(brand_name=settings.brand_name),
        citation_report=citation_report,
        rolling_summary=(
            conversation_memory.rolling_summary if conversation_memory else ""
        ),
        compliance_report=compliance_report,
    )
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    copy_deck_path = settings.output_dir / copy_deck_filename
    copy_deck_path.write_text(copy_deck_md, encoding="utf-8")
    return result, copy_deck_path


def _print_turn_output(
    result: AgentRunResult,
    copy_deck_path: Path,
    tracker: CostTracker,
) -> None:
    print("=== Tool Execution Trace ===")
    for step in result.steps:
        status = "OK" if step.result.ok else f"ERR: {step.result.error}"
        print(f"[iter {step.iteration}] {step.call.name} -> {status}")

    print("\n=== Final Campaign Summary ===")
    print(result.final_text)
    print(f"\nCopy Deck Export : {copy_deck_path}")

    summary = tracker.summary()
    print("\n=== Telemetry ===")
    print(f"Iterations     : {result.iterations} (max_reached={result.reached_max_iterations})")
    print(f"LLM calls      : {summary.calls} (retries={summary.retries})")
    print(
        f"Tokens         : prompt={summary.prompt_tokens} "
        f"completion={summary.completion_tokens} total={summary.total_tokens}"
    )
    print(f"Estimated cost : ${summary.cost_usd:.6f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="CampaignForge AI Week 1 CLI Demo")
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Start an interactive multi-turn session with rolling short-term & persistent long-term memory.",
    )
    parser.add_argument(
        "--rebuild-rag",
        action="store_true",
        help="Force rebuild of the FAISS + BM25 Brand Guidelines index.",
    )
    parser.add_argument("prompt", nargs="*", help="Campaign prompt for single-turn execution.")
    args = parser.parse_args()

    settings = get_settings()
    tracker = CostTracker()
    client = build_client(settings=settings, tracker=tracker)

    idx_cfg = settings.model_copy(update={"rag_index_dir": settings.effective_rag_index_dir()})
    brand_index = build_or_load_brand_index(idx_cfg, rebuild=args.rebuild_rag)
    registry, brand_index, memory_store, post_store = build_default_registry(
        settings, brand_index=brand_index
    )
    conv_memory = ConversationMemoryManager(
        summary_trigger_turns=settings.short_term_summary_trigger_turns,
        keep_recent_turns=settings.short_term_keep_recent_turns,
    )

    try:
        if args.interactive:
            print(
                f"CampaignForge AI Interactive Mode "
                f"(indexed {len(brand_index.chunks)} brand chunks, "
                f"{len(memory_store.list_rules(brand_name=settings.brand_name))} persistent rules)."
            )
            print("Type 'exit' or 'quit' to end.\n")
            while True:
                try:
                    user_prompt = input("You> ").strip()
                except EOFError:
                    break
                if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
                    break
                result, copy_deck_path = run_campaign_turn(
                    client,
                    registry,
                    user_prompt,
                    settings=settings,
                    brand_index=brand_index,
                    memory_store=memory_store,
                    conversation_memory=conv_memory,
                )
                print()
                _print_turn_output(result, copy_deck_path, tracker)
                print()
        else:
            prompt = " ".join(args.prompt).strip() or DEFAULT_CAMPAIGN_PROMPT
            result, copy_deck_path = run_campaign_turn(
                client,
                registry,
                prompt,
                settings=settings,
                brand_index=brand_index,
                memory_store=memory_store,
                conversation_memory=conv_memory,
            )
            _print_turn_output(result, copy_deck_path, tracker)
    finally:
        memory_store.dispose()
        post_store.dispose()


if __name__ == "__main__":
    main()
