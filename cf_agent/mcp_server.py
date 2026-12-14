"""Model Context Protocol (MCP) server exposing CampaignForge Pillars 2, 3, and 4 tools.

Run via stdio (default for IDE / Claude Desktop):
    python -m cf_agent.mcp_server
Or via Streamable HTTP:
    python -m cf_agent.mcp_server --transport streamable-http
"""
import argparse
from datetime import datetime, timezone
from typing import Any, Literal

from mcp.server import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

from cf_agent.config import Settings, get_settings
from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.publishing.oauth_clients import build_publisher
from cf_agent.publishing.service import PublishingWorker
from cf_agent.publishing.store import PostStore
from cf_agent.rag.store import HybridBrandIndex, build_or_load_brand_index
from cf_agent.schemas import Platform, ToolCall
from cf_agent.tools.banner import build_banner_tool, build_image_generator
from cf_agent.tools.brand_rag import TopicFilter, build_brand_search_tool
from cf_agent.tools.budget import build_budget_tool
from cf_agent.tools.memory import (
    RuleCategory,
    build_list_brand_rules_tool,
    build_recall_campaign_learnings_tool,
    build_save_brand_rule_tool,
    build_save_campaign_learning_tool,
)
from cf_agent.tools.registry import ToolRegistry
from cf_agent.tools.scheduler import build_scheduler_tool
from cf_agent.tools.search import build_search_backend, build_search_tool


def _execute_or_raise(registry: ToolRegistry, name: str, args: dict[str, Any]) -> dict[str, Any]:
    res = registry.execute(ToolCall(name=name, args=args))
    if not res.ok:
        raise ValueError(res.error or f"Tool {name} failed")
    return res.data or {}


def build_mcp_server(
    settings: Settings | None = None,
    *,
    registry: ToolRegistry | None = None,
    store: PostStore | None = None,
    memory_store: BrandMemoryStore | None = None,
    brand_index: HybridBrandIndex | None = None,
) -> MCPServer:
    cfg = settings or get_settings()
    post_store = store or PostStore(cfg.effective_database_url())
    mem_store = memory_store or BrandMemoryStore(
        cfg.effective_memory_database_url(), default_brand_name=cfg.brand_name
    )
    mem_store.seed_defaults(brand_name=cfg.brand_name)
    worker = PublishingWorker(post_store, build_publisher(cfg))

    cached_index: list[HybridBrandIndex | None] = [brand_index]

    def _get_brand_index() -> HybridBrandIndex:
        if cached_index[0] is None:
            idx_cfg = cfg.model_copy(update={"rag_index_dir": cfg.effective_rag_index_dir()})
            cached_index[0] = build_or_load_brand_index(idx_cfg)
        return cached_index[0]

    if registry is None:
        registry = ToolRegistry()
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
                store=post_store,
                publish_mode=cfg.publish_mode,
            )
        )
        registry.register(build_brand_search_tool(_get_brand_index()))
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

    registered_names = {s.name for s in registry.specs()}

    mcp = MCPServer(
        "CampaignForge AI",
        instructions=(
            "Digital marketing tools for Brand Guidelines RAG, Persistent Brand Memory, "
            "trend research, budgeting, banner creation, and post scheduling."
        ),
    )

    @mcp.custom_route("/", methods=["GET"])
    async def mcp_root(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "service": "CampaignForge AI MCP Server",
                "mcp_endpoint": "/mcp",
                "tools": [
                    "search_brand_guidelines",
                    "save_brand_rule",
                    "list_brand_rules",
                    "save_campaign_learning",
                    "recall_campaign_learnings",
                    "search_competitors_and_trends",
                    "allocate_budget_and_schedule",
                    "generate_marketing_banner",
                    "schedule_social_post",
                    "list_scheduled_posts",
                    "dispatch_due_posts",
                ],
                "note": "Connect an MCP client to /mcp, or run `python -m cf_agent.publishing.service` for the REST Swagger UI at /docs.",
            }
        )

    @mcp.tool(
        name="search_brand_guidelines",
        description=(
            "Search company Brand PDFs (Style Guide, Product Fact Sheet, Playbooks, Compliance FAQ) "
            "using Hybrid FAISS + BM25 RRF retrieval with metadata filtering and [Doc Name, Page X] citations."
        ),
    )
    def search_brand_guidelines(
        query: str,
        top_k: int = 5,
        doc_filter: str | None = None,
        doc_type_filter: Literal[
            "style_guide",
            "product_fact_sheet",
            "campaign_playbook",
            "compliance_faq",
            "brand_doc",
        ]
        | None = None,
        platform_filter: Literal["linkedin", "instagram", "youtube", "all"] | None = None,
        topic_filter: TopicFilter | None = None,
        include_general_platforms: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "doc_filter": doc_filter,
            "include_general_platforms": include_general_platforms,
        }
        if doc_type_filter is not None:
            payload["doc_type_filter"] = doc_type_filter
        if platform_filter is not None:
            payload["platform_filter"] = platform_filter
        if topic_filter is not None:
            payload["topic_filter"] = topic_filter
        if "search_brand_guidelines" in registered_names:
            return _execute_or_raise(registry, "search_brand_guidelines", payload)
        rag_tool = build_brand_search_tool(_get_brand_index())
        args = rag_tool.args_model.model_validate(payload)
        return rag_tool.handler(args)

    @mcp.tool(
        name="save_brand_rule",
        description="Save or update a persistent Long-Term Brand Memory rule (hex colors, tone, platform constraint).",
    )
    def save_brand_rule(
        category: RuleCategory,
        key: str,
        value: str,
        source: str = "user_instruction",
    ) -> dict[str, Any]:
        payload = {"category": category, "key": key, "value": value, "source": source}
        if "save_brand_rule" in registered_names:
            return _execute_or_raise(registry, "save_brand_rule", payload)
        tool = build_save_brand_rule_tool(mem_store, brand_name=cfg.brand_name)
        return tool.handler(tool.args_model.model_validate(payload))

    @mcp.tool(
        name="list_brand_rules",
        description="List saved Long-Term Brand Memory rules and active banner hex defaults.",
    )
    def list_brand_rules(
        category: Literal[
            "visual", "tone", "platform_rule", "product_fact", "general", "all"
        ] = "all",
    ) -> dict[str, Any]:
        payload = {"category": category}
        if "list_brand_rules" in registered_names:
            return _execute_or_raise(registry, "list_brand_rules", payload)
        tool = build_list_brand_rules_tool(mem_store, brand_name=cfg.brand_name)
        return tool.handler(tool.args_model.model_validate(payload))

    @mcp.tool(
        name="save_campaign_learning",
        description="Save an episodic campaign insight or A/B test result into Long-Term Memory.",
    )
    def save_campaign_learning(
        topic: str,
        insight: str,
        platform: Literal["linkedin", "instagram", "youtube", "all"] = "all",
        outcome_metric: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "platform": platform,
            "topic": topic,
            "insight": insight,
            "outcome_metric": outcome_metric,
        }
        if "save_campaign_learning" in registered_names:
            return _execute_or_raise(registry, "save_campaign_learning", payload)
        tool = build_save_campaign_learning_tool(mem_store, brand_name=cfg.brand_name)
        return tool.handler(tool.args_model.model_validate(payload))

    @mcp.tool(
        name="recall_campaign_learnings",
        description="Search episodic Long-Term Memory for past campaign learnings filtered by platform.",
    )
    def recall_campaign_learnings(
        query: str,
        platform: Literal["linkedin", "instagram", "youtube", "all"] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        if platform is not None:
            payload["platform"] = platform
        if "recall_campaign_learnings" in registered_names:
            return _execute_or_raise(registry, "recall_campaign_learnings", payload)
        tool = build_recall_campaign_learnings_tool(mem_store, brand_name=cfg.brand_name)
        return tool.handler(tool.args_model.model_validate(payload))

    @mcp.tool(
        name="search_competitors_and_trends",
        description="Search the web (Tavily / Serper / DuckDuckGo) for competitor ads, hashtags, and social trends.",
    )
    def search_competitors_and_trends(
        query: str,
        platform: Literal["linkedin", "instagram", "youtube", "all"] = "all",
        max_results: int = 5,
    ) -> dict[str, Any]:
        return _execute_or_raise(
            registry,
            "search_competitors_and_trends",
            {"query": query, "platform": platform, "max_results": max_results},
        )

    @mcp.tool(
        name="allocate_budget_and_schedule",
        description="Deterministically split budget across YouTube, Instagram, and LinkedIn and write a daily schedule CSV.",
    )
    def allocate_budget_and_schedule(
        total_budget_usd: float,
        duration_days: int,
        youtube_pct: float,
        instagram_pct: float,
        linkedin_pct: float,
        start_date: str = "2026-01-01",
        csv_filename: str = "schedule.csv",
    ) -> dict[str, Any]:
        return _execute_or_raise(
            registry,
            "allocate_budget_and_schedule",
            {
                "total_budget_usd": total_budget_usd,
                "duration_days": duration_days,
                "youtube_pct": youtube_pct,
                "instagram_pct": instagram_pct,
                "linkedin_pct": linkedin_pct,
                "start_date": start_date,
                "csv_filename": csv_filename,
            },
        )

    @mcp.tool(
        name="generate_marketing_banner",
        description="Generate a platform-sized banner PNG (HF FLUX / Gemini / Pillow) with brand pill, headline, and CTA.",
    )
    def generate_marketing_banner(
        platform: Platform,
        visual_prompt: str,
        headline: str,
        cta: str,
        brand_name: str | None = None,
        filename_prefix: str = "banner",
        primary_hex: str | None = None,
        accent_hex: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "platform": platform.value,
            "visual_prompt": visual_prompt,
            "headline": headline,
            "cta": cta,
            "filename_prefix": filename_prefix,
        }
        if brand_name is not None:
            payload["brand_name"] = brand_name
        if primary_hex is not None:
            payload["primary_hex"] = primary_hex
        if accent_hex is not None:
            payload["accent_hex"] = accent_hex
        return _execute_or_raise(registry, "generate_marketing_banner", payload)

    @mcp.tool(
        name="schedule_social_post",
        description="Validate and queue a social post (copy, banner PNG path, ISO timestamp) into the publishing database.",
    )
    def schedule_social_post(
        platform: Platform,
        post_copy: str,
        banner_path: str,
        scheduled_timestamp: str,
        headline: str | None = None,
        cta: str | None = None,
    ) -> dict[str, Any]:
        return _execute_or_raise(
            registry,
            "schedule_social_post",
            {
                "platform": platform.value,
                "post_copy": post_copy,
                "banner_path": banner_path,
                "scheduled_timestamp": scheduled_timestamp,
                "headline": headline,
                "cta": cta,
            },
        )

    @mcp.tool(
        name="list_scheduled_posts",
        description="List scheduled, published, or failed social posts from the publishing queue.",
    )
    def list_scheduled_posts(status: str | None = None) -> dict[str, Any]:
        posts = post_store.list_posts(status=status)
        return {"count": len(posts), "posts": posts}

    @mcp.tool(
        name="dispatch_due_posts",
        description="Immediately publish all queued posts whose scheduled_timestamp is due.",
    )
    def dispatch_due_posts() -> dict[str, Any]:
        processed = worker.dispatch_due_posts(now=datetime.now(timezone.utc))
        return {"dispatched_count": len(processed), "posts": processed}

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CampaignForge AI MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    server = build_mcp_server()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
