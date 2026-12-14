"""Citation parsing, verification against Brand RAG chunks, and copy_deck.md export."""
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from cf_agent.rag.ingest import DocumentChunk
from cf_agent.rag.store import RetrievedChunk

_CITATION_RE = re.compile(r"\[([^\]\n,;]+?),\s*[Pp](?:age|\.)\s*(\d+)\]")
_NUMERIC_CLAIM_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?%|\$\d[\d,]*(?:\.\d+)?|\b99\.\d+%|\bSOC\s*2\b|\bSLA\b)",
    re.IGNORECASE,
)


_PROHIBITED_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("guaranteed_roi", re.compile(r"\bguaranteed\s+(?:\d+x\s+)?roi\b", re.IGNORECASE)),
    (
        "guaranteed_revenue",
        re.compile(r"\bguaranteed\s+revenue\s+lift\b", re.IGNORECASE),
    ),
    (
        "zero_human_review",
        re.compile(r"\bzero\s+human\s+(?:review|oversight)\b", re.IGNORECASE),
    ),
    (
        "autonomous_compliance",
        re.compile(r"\b100%\s+autonomous\s+compliance\b", re.IGNORECASE),
    ),
    ("instant_top_rank", re.compile(r"\binstant\s+#1\s+ranking\b", re.IGNORECASE)),
)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)


class CitationRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_name: str
    page_number: int = Field(ge=1)
    raw: str


class CitationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    valid_citations: list[CitationRef] = Field(default_factory=list)
    invalid_citations: list[CitationRef] = Field(default_factory=list)
    uncited_claim_lines: list[str] = Field(default_factory=list)
    passed: bool


class ComplianceReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    prohibited_matches: list[str] = Field(default_factory=list)
    rule_violations: list[str] = Field(default_factory=list)
    passed: bool


def extract_citations(text: str) -> list[CitationRef]:
    """Extract all `[Doc Name, Page X]` references from text."""
    refs: list[CitationRef] = []
    for match in _CITATION_RE.finditer(text or ""):
        doc = match.group(1).strip()
        page = int(match.group(2))
        refs.append(CitationRef(doc_name=doc, page_number=page, raw=match.group(0)))
    return refs


def _build_known_pages(
    chunks: Sequence[DocumentChunk | RetrievedChunk],
) -> set[tuple[str, int]]:
    known: set[tuple[str, int]] = set()
    for chunk in chunks:
        name_lower = chunk.doc_name.lower()
        known.add((name_lower, chunk.page_number))
        if name_lower.endswith(".pdf"):
            known.add((name_lower[:-4], chunk.page_number))
    return known


def validate_citations(
    text: str,
    known_chunks: Sequence[DocumentChunk | RetrievedChunk],
    *,
    require_at_least_one_citation: bool = False,
    strict_uncited_claims: bool = False,
) -> CitationReport:
    """Verify that every `[Doc Name, Page X]` citation exists in `known_chunks`."""
    refs = extract_citations(text)
    known = _build_known_pages(known_chunks)

    valid: list[CitationRef] = []
    invalid: list[CitationRef] = []
    for ref in refs:
        key = (ref.doc_name.lower(), ref.page_number)
        if key in known:
            valid.append(ref)
        else:
            invalid.append(ref)

    uncited_lines: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("|"):
            continue
        if _NUMERIC_CLAIM_RE.search(line) and not _CITATION_RE.search(line):
            # Ignore pure budget / file-path / cost lines when checking product claim lines.
            lower = line.lower()
            if any(
                skip in lower
                for skip in (
                    "budget",
                    "impressions",
                    "clicks",
                    "schedule.csv",
                    "estimated cost",
                    "tokens",
                    "outputs\\",
                    "outputs/",
                    "1200x628",
                    "1080x1080",
                    "1280x720",
                )
            ):
                continue
            uncited_lines.append(line)

    passed = (
        len(invalid) == 0
        and (not require_at_least_one_citation or len(valid) > 0)
        and (not strict_uncited_claims or len(uncited_lines) == 0)
    )
    return CitationReport(
        valid_citations=valid,
        invalid_citations=invalid,
        uncited_claim_lines=uncited_lines,
        passed=passed,
    )


def check_brand_compliance(
    *,
    full_text: str,
    platform_copies: dict[str, str] | None = None,
    forbid_linkedin_emojis: bool = True,
) -> ComplianceReport:
    """Check generated copy for prohibited unverified claims and LinkedIn emoji rules."""
    prohibited: list[str] = []
    for label, pattern in _PROHIBITED_CLAIM_PATTERNS:
        match = pattern.search(full_text or "")
        if match:
            prohibited.append(f"{label}: '{match.group(0)}'")

    violations: list[str] = []
    if forbid_linkedin_emojis and platform_copies:
        li_copy = platform_copies.get("linkedin", "")
        if li_copy and _EMOJI_RE.search(li_copy):
            violations.append("linkedin_emojis: LinkedIn copy contains emoji characters")

    return ComplianceReport(
        prohibited_matches=prohibited,
        rule_violations=violations,
        passed=not prohibited and not violations,
    )


def format_copy_deck_markdown(
    *,
    prompt: str,
    final_summary: str,
    steps: Sequence[Any],
    memory_rules: Sequence[dict[str, Any]],
    citation_report: CitationReport,
    rolling_summary: str = "",
    compliance_report: ComplianceReport | None = None,
) -> str:
    """Render a clean Markdown `copy_deck.md` combining assets, copy, citations, and schedule."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    banners: list[dict[str, Any]] = []
    posts: list[dict[str, Any]] = []
    budgets: list[dict[str, Any]] = []
    rag_hits: list[dict[str, Any]] = []

    for step in steps:
        if not step.result.ok or not step.result.data:
            continue
        name = step.call.name
        data = step.result.data
        args = step.call.args
        if name == "generate_marketing_banner":
            banners.append({**args, **data})
        elif name == "schedule_social_post":
            posts.append({**args, **data})
        elif name == "allocate_budget_and_schedule":
            budgets.append(data)
        elif name == "search_brand_guidelines":
            for item in data.get("results") or []:
                rag_hits.append(item)

    lines: list[str] = [
        "# CampaignForge AI — Campaign Copy Deck",
        "",
        f"- **Generated:** {generated_at}",
        f"- **Campaign Request:** {prompt}",
        "",
    ]

    if rolling_summary.strip():
        lines.extend(
            [
                "## Conversation Context (Short-Term Rolling Summary)",
                "",
                rolling_summary.strip(),
                "",
            ]
        )

    lines.extend(["## Persistent Brand Memory Rules Applied", ""])
    if memory_rules:
        for rule in memory_rules:
            lines.append(
                f"- **[{rule['category']}] {rule['key']}:** {rule['value']}"
            )
    else:
        lines.append("- None recorded yet.")
    lines.append("")

    lines.extend(["## Agent Campaign Summary & Cited Copy", "", final_summary.strip(), ""])

    if posts or banners:
        lines.extend(["## Platform Deliverables & Assets", ""])
        scheduled_platforms = {str(p.get("platform", "")).lower() for p in posts}
        if posts:
            for post in posts:
                plat = str(post.get("platform", "")).upper()
                lines.extend(
                    [
                        f"### {plat} (Queue ID: {post.get('queue_id', 'n/a')})",
                        f"- **Scheduled At:** `{post.get('scheduled_timestamp', '')}`",
                        f"- **Banner PNG:** `{post.get('banner_path', '')}`",
                        f"- **Headline:** {post.get('headline') or 'N/A'}",
                        f"- **CTA:** {post.get('cta') or 'N/A'}",
                        "",
                        "**Post Copy:**",
                        "",
                        f"> {post.get('post_copy', '').replace(chr(10), chr(10) + '> ')}",
                        "",
                    ]
                )
        unscheduled_banners = [
            b for b in banners if str(b.get("platform", "")).lower() not in scheduled_platforms
        ]
        if unscheduled_banners:
            lines.append("### Additional Generated Banners")
            for banner in unscheduled_banners:
                plat = str(banner.get("platform", "")).upper()
                lines.append(
                    f"- **{plat} Banner:** `{banner.get('output_path', '')}` "
                    f"({banner.get('width_px')}x{banner.get('height_px')}, "
                    f"headline: \"{banner.get('headline', '')}\", CTA: \"{banner.get('cta', '')}\")"
                )
            lines.append("")

    if budgets:
        lines.extend(["## Budget & Schedule Export", ""])
        for b in budgets:
            csv_path = b.get("schedule_csv_path") or b.get("csv_path") or ""
            lines.append(
                f"- **CSV Schedule:** `{csv_path}` "
                f"(Total: ${b.get('total_budget_usd', 0):,.2f} over {b.get('duration_days', 0)} days)"
            )
        lines.append("")

    lines.extend(["## Brand Knowledge Base Citations & Verification", ""])
    unique_valid = []
    seen_raw: set[str] = set()
    for ref in citation_report.valid_citations:
        if ref.raw not in seen_raw:
            seen_raw.add(ref.raw)
            unique_valid.append(ref.raw)

    if unique_valid:
        lines.append("- **Verified Citations:** " + ", ".join(unique_valid))
    else:
        lines.append("- **Verified Citations:** None detected in final copy.")

    if rag_hits:
        unique_sources: list[str] = []
        seen_src: set[str] = set()
        for hit in rag_hits:
            cit = hit.get("citation")
            if cit and cit not in seen_src:
                seen_src.add(cit)
                unique_sources.append(cit)
        if unique_sources:
            lines.append("- **Retrieved Brand Sources:** " + ", ".join(unique_sources))

    status_label = "PASS" if citation_report.passed else "WARN (check invalid citations)"
    lines.append(f"- **Citation Check Status:** {status_label}")
    if citation_report.invalid_citations:
        bad = ", ".join(r.raw for r in citation_report.invalid_citations)
        lines.append(f"- **Invalid / Unmatched Citations:** {bad}")
    if citation_report.uncited_claim_lines:
        lines.append("- **Uncited Numeric Lines (review):**")
        for u in citation_report.uncited_claim_lines[:5]:
            lines.append(f"  - `{u}`")
    if compliance_report is not None:
        comp_label = "PASS" if compliance_report.passed else "WARN (policy violation)"
        lines.append(f"- **Brand Compliance Status:** {comp_label}")
        if compliance_report.prohibited_matches:
            lines.append(
                "- **Prohibited Claims Detected:** "
                + ", ".join(compliance_report.prohibited_matches)
            )
        if compliance_report.rule_violations:
            lines.append(
                "- **Rule Violations Detected:** "
                + ", ".join(compliance_report.rule_violations)
            )
    lines.append("")

    return "\n".join(lines)
