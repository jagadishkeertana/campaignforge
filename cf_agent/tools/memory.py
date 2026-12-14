"""Tools 6-9: Long-Term Brand Policy Rules + Episodic Campaign Learnings."""
from typing import Any, Literal

from pydantic import Field

from cf_agent.memory.long_term import BrandMemoryStore
from cf_agent.tools.registry import Tool, ToolArgs

RuleCategory = Literal["visual", "tone", "platform_rule", "product_fact", "general"]


class SaveBrandRuleArgs(ToolArgs):
    category: RuleCategory = Field(
        description="Rule category: visual, tone, platform_rule, product_fact, or general."
    )
    key: str = Field(
        min_length=2,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
        description="Short identifier, e.g. 'primary_hex', 'accent_hex', 'linkedin_emojis', 'youtube_hook'.",
    )
    value: str = Field(
        min_length=2,
        max_length=500,
        description="Exact rule or value to persist across sessions.",
    )
    source: str = Field(
        default="user_instruction",
        min_length=2,
        max_length=100,
        description="Origin of the rule, e.g. 'user_instruction' or 'Brand_Style_Guide.pdf, Page 1'.",
    )


class ListBrandRulesArgs(ToolArgs):
    category: Literal[
        "visual", "tone", "platform_rule", "product_fact", "general", "all"
    ] = Field(default="all")


class SaveCampaignLearningArgs(ToolArgs):
    platform: Literal["linkedin", "instagram", "youtube", "all"] = Field(
        default="all",
        description="Platform associated with this campaign insight.",
    )
    topic: str = Field(
        min_length=2,
        max_length=120,
        description="Short topic label, e.g. 'LinkedIn webinar CTA A/B test'.",
    )
    insight: str = Field(
        min_length=5,
        max_length=600,
        description="Actionable lesson or outcome learned from a campaign or iteration.",
    )
    outcome_metric: str | None = Field(
        default=None,
        max_length=120,
        description="Optional observed metric, e.g. '+18% CTR' or '$38.50 CPL'.",
    )


class RecallCampaignLearningsArgs(ToolArgs):
    query: str = Field(
        min_length=2,
        max_length=250,
        description="Keywords to search past episodic campaign learnings and retrospectives.",
    )
    platform: Literal["linkedin", "instagram", "youtube", "all"] | None = Field(
        default=None,
        description="Optional platform filter.",
    )
    top_k: int = Field(default=5, ge=1, le=10)


def build_save_brand_rule_tool(
    store: BrandMemoryStore, *, brand_name: str | None = None
) -> Tool[SaveBrandRuleArgs]:
    def handler(args: SaveBrandRuleArgs) -> dict[str, Any]:
        saved = store.upsert_rule(
            args.key,
            args.value,
            category=args.category,
            brand_name=brand_name,
            source=args.source,
        )
        return {"status": "saved", "rule": saved}

    return Tool(
        name="save_brand_rule",
        description=(
            "Persist a brand preference, hex color, tone rule, or platform constraint "
            "into Long-Term Brand Memory so it applies automatically across future sessions."
        ),
        args_model=SaveBrandRuleArgs,
        handler=handler,
    )


def build_list_brand_rules_tool(
    store: BrandMemoryStore, *, brand_name: str | None = None
) -> Tool[ListBrandRulesArgs]:
    def handler(args: ListBrandRulesArgs) -> dict[str, Any]:
        cat = None if args.category == "all" else args.category
        rules = store.list_rules(category=cat, brand_name=brand_name)
        return {
            "count": len(rules),
            "banner_defaults": store.get_banner_defaults(brand_name=brand_name),
            "rules": rules,
        }

    return Tool(
        name="list_brand_rules",
        description="Read all saved Long-Term Brand Memory rules (hex colors, tone, platform constraints).",
        args_model=ListBrandRulesArgs,
        handler=handler,
    )


def build_save_campaign_learning_tool(
    store: BrandMemoryStore, *, brand_name: str | None = None
) -> Tool[SaveCampaignLearningArgs]:
    def handler(args: SaveCampaignLearningArgs) -> dict[str, Any]:
        saved = store.record_learning(
            args.topic,
            args.insight,
            platform=args.platform,
            outcome_metric=args.outcome_metric,
            brand_name=brand_name,
        )
        return {"status": "recorded", "learning": saved}

    return Tool(
        name="save_campaign_learning",
        description=(
            "Record an episodic campaign learning or A/B test outcome into Long-Term Memory "
            "for future campaign planning without cluttering always-on policy rules."
        ),
        args_model=SaveCampaignLearningArgs,
        handler=handler,
    )


def build_recall_campaign_learnings_tool(
    store: BrandMemoryStore, *, brand_name: str | None = None
) -> Tool[RecallCampaignLearningsArgs]:
    def handler(args: RecallCampaignLearningsArgs) -> dict[str, Any]:
        hits = store.search_learnings(
            args.query,
            platform=args.platform,
            top_k=args.top_k,
            brand_name=brand_name,
        )
        return {"query": args.query, "count": len(hits), "learnings": hits}

    return Tool(
        name="recall_campaign_learnings",
        description=(
            "Search episodic Long-Term Memory for past campaign learnings, winning CTAs, "
            "and historical performance insights filtered by platform."
        ),
        args_model=RecallCampaignLearningsArgs,
        handler=handler,
    )
