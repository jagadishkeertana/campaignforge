"""Tool 5: Hybrid Brand Guidelines & Product Fact RAG (FAISS + BM25 + RRF)."""
from typing import Any, Literal

from pydantic import Field

from cf_agent.rag.store import HybridBrandIndex
from cf_agent.tools.registry import Tool, ToolArgs

TopicFilter = Literal[
    "visual_palette",
    "tone_voice",
    "pricing_sla",
    "security_compliance",
    "performance_benchmarks",
    "competitor_positioning",
]


class BrandSearchArgs(ToolArgs):
    query: str = Field(
        min_length=2,
        max_length=300,
        description=(
            "Question or keywords about brand hex colors, platform tone rules, "
            "product specs, pricing, SLAs, past campaign benchmarks, or compliance."
        ),
    )
    top_k: int = Field(default=5, ge=1, le=12)
    doc_filter: str | None = Field(
        default=None,
        max_length=100,
        description="Optional substring filter on PDF filename, e.g. 'Brand_Style_Guide' or 'Fact_Sheet'.",
    )
    doc_type_filter: Literal[
        "style_guide",
        "product_fact_sheet",
        "campaign_playbook",
        "compliance_faq",
        "brand_doc",
    ] | None = Field(
        default=None,
        description="Optional metadata filter by document type.",
    )
    platform_filter: Literal["linkedin", "instagram", "youtube", "all"] | None = Field(
        default=None,
        description="Optional metadata filter for chunks targeting a specific social platform.",
    )
    topic_filter: TopicFilter | None = Field(
        default=None,
        description="Optional metadata filter by domain topic tag.",
    )
    include_general_platforms: bool = Field(
        default=False,
        description="When true with platform_filter, also include platform-agnostic brand facts.",
    )


def build_brand_search_tool(index: HybridBrandIndex) -> Tool[BrandSearchArgs]:
    def handler(args: BrandSearchArgs) -> dict[str, Any]:
        hits = index.search(
            args.query,
            top_k=args.top_k,
            doc_filter=args.doc_filter,
            doc_type_filter=args.doc_type_filter,
            platform_filter=args.platform_filter,
            topic_filter=args.topic_filter,
            include_general_platforms=args.include_general_platforms,
        )
        return {
            "query": args.query,
            "retrieval_method": "hybrid_faiss_bm25_rrf",
            "rrf_k": index.rrf_k,
            "count": len(hits),
            "citation_rule": (
                "Cite every product claim, metric, SLA, pricing tier, and brand rule "
                "using its exact [Doc Name, Page X] citation. Never invent unverified specs."
            ),
            "results": [h.model_dump() for h in hits],
        }

    return Tool(
        name="search_brand_guidelines",
        description=(
            "Search the indexed company Brand PDFs (Style Guide, Product Fact Sheet, "
            "Past Campaign Playbooks, Compliance FAQ, Visual Specs, Battlecard, Case Studies) "
            "using Hybrid Vector+BM25 RRF retrieval with metadata pre-filtering and exact [Doc Name, Page X] citations."
        ),
        args_model=BrandSearchArgs,
        handler=handler,
    )
