"""Generate realistic sample company brand PDFs when data/brand_docs/ is empty."""
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class SamplePDFSpec:
    filename: str
    title: str
    pages: tuple[tuple[str, str], ...]


SAMPLE_BRAND_PDFS: tuple[SamplePDFSpec, ...] = (
    SamplePDFSpec(
        filename="Brand_Style_Guide.pdf",
        title="CampaignForge AI - Official Brand Style Guide",
        pages=(
            (
                "1. Brand Identity & Color System",
                "Brand Name: CampaignForge (flagship product: ForgeFlow AI).\n\n"
                "Primary Palette:\n"
                "- Midnight Slate (#0F172A): Primary dark canvas, banner scrims, and header surfaces.\n"
                "- Electric Cobalt (#3B82F6): Primary CTA buttons, brand pill borders, and accent rings.\n"
                "- Signal Emerald (#10B981): Positive performance callouts and SLA badges.\n\n"
                "Visual Layout Standards:\n"
                "- Banners must render crisp sans-serif headlines (max 80 characters) and short CTA labels (max 30 characters).\n"
                "- Place the CampaignForge brand pill in the top-left corner and the primary CTA badge in the bottom-left corner.\n"
                "- Never embed rendered text or logos inside AI-generated background prompts; reserve typography for the deterministic overlay.",
            ),
            (
                "2. Platform Voice, Tone & Formatting Rules",
                "LinkedIn Guidelines:\n"
                "- Tone: Executive, concise, data-driven, and ROI-focused for Marketing Ops and VP Marketing buyers.\n"
                "- Strict Rule: Never use emojis on LinkedIn posts or LinkedIn ad headlines.\n"
                "- Limit LinkedIn hashtags to at most 3 targeted B2B tags (e.g., #B2BMarketing #MarketingOps #AIWorkflows).\n\n"
                "Instagram Guidelines:\n"
                "- Tone: Crisp, visual-first storytelling highlighting workflow speed and clarity.\n"
                "- Use 1-2 punchy sentences followed by up to 5 relevant hashtags.\n\n"
                "YouTube Guidelines:\n"
                "- Strict Rule: Every YouTube video script and description must open with a 5-second hook calling out a concrete workflow pain point.\n"
                "- Follow the 5-second hook with a clear product proof point and an actionable demo CTA.",
            ),
            (
                "3. Approved CTAs & Visual Prompt Direction",
                "Approved CTA Labels:\n"
                "- 'Book a demo' (preferred for LinkedIn lead generation)\n"
                "- 'Start free trial' (preferred for mid-funnel product launch)\n"
                "- 'Watch 60s demo' (preferred for YouTube campaigns)\n"
                "- 'See workflow guide' (preferred for Instagram awareness)\n\n"
                "Visual Prompt Direction:\n"
                "- Use clean architectural light lines, dark slate (#0F172A) geometric depth, and electric blue (#3B82F6) data nodes.\n"
                "- Avoid stock-photo handshakes, cluttered dashboards, or busy neon gradients.",
            ),
        ),
    ),
    SamplePDFSpec(
        filename="Product_Fact_Sheet_ForgeFlow.pdf",
        title="ForgeFlow AI - Verified Product Fact Sheet",
        pages=(
            (
                "1. Product Overview & Core Capabilities",
                "Product: ForgeFlow AI by CampaignForge.\n\n"
                "Core Capabilities:\n"
                "- Multi-agent campaign planning, brand-compliant copy drafting, deterministic budget allocation, and scheduled cross-channel publishing.\n"
                "- Reduces campaign launch preparation time by 42% across an internal Q1 benchmark cohort of 140 B2B marketing teams.\n"
                "- Native bidirectional sync with Salesforce, HubSpot, and Marketo.\n"
                "- Guided 15-minute workspace onboarding with pre-built LinkedIn, Instagram, and YouTube templates.",
            ),
            (
                "2. SLA Benchmarks & Pricing Tiers",
                "Reliability & Latency:\n"
                "- 99.95% uptime SLA on Growth and Enterprise plans.\n"
                "- Median workflow orchestration latency: 1.8 seconds per agent step.\n\n"
                "Pricing Tiers (USD):\n"
                "- Starter Plan: $299/month (up to 5 active campaigns, 3 team seats).\n"
                "- Growth Plan: $799/month (up to 25 active campaigns, native CRM sync, SSO, 99.95% uptime SLA).\n"
                "- Enterprise Plan: Custom annual pricing (dedicated VPC deployment, custom audit retention, SLA credits).\n"
                "- Free Trial: 14-day free trial available with no credit card required.",
            ),
            (
                "3. Security, Privacy & Data Governance",
                "Enterprise Security Controls:\n"
                "- SOC 2 Type II certified (annual independent audit).\n"
                "- GDPR and CCPA compliant data processing addendum.\n"
                "- AES-256 encryption at rest and TLS 1.3 encryption in transit.\n"
                "- Zero customer data used for foundation model training (0% model training retention guarantee).",
            ),
        ),
    ),
    SamplePDFSpec(
        filename="Past_Campaign_Playbooks.pdf",
        title="CampaignForge - Past Campaign Playbooks & Benchmarks",
        pages=(
            (
                "1. Q1 B2B AI Product Launch Benchmarks",
                "Recommended B2B Lead-Gen Budget Split:\n"
                "- LinkedIn: 50% of budget (highest B2B decision-maker intent).\n"
                "- YouTube: 30% of budget (high-retention product walkthrough demand).\n"
                "- Instagram: 20% of budget (visual brand recall and retargeting).\n\n"
                "Observed Q1 Funnel Metrics:\n"
                "- LinkedIn Lead Gen benchmark CTR: 2.4%.\n"
                "- Blended Cost Per Qualified Lead (CPL): $38.50 when pairing the 42% faster launch stat with 'Book a demo'.",
            ),
            (
                "2. Creative Split-Test Findings",
                "Banner Contrast Test:\n"
                "- Dark Midnight Slate (#0F172A) scrim banners outperformed light-background variants by +31% CTR on LinkedIn.\n\n"
                "YouTube 5-Second Hook Test:\n"
                "- Opening with a specific 5-second problem hook ('Spending 12 hours a week building campaign ops?') lifted 30-second view-through rate from 24% to 41%.\n\n"
                "Instagram Stat Card Test:\n"
                "- 1:1 square banners highlighting a single verified metric drove 1.9x higher save rates than lifestyle photography.",
            ),
            (
                "3. Optimal Publishing Cadence",
                "Recommended Posting Windows (UTC):\n"
                "- LinkedIn: Tuesday through Thursday at 09:00 UTC.\n"
                "- YouTube: Tuesday and Thursday at 15:00 UTC.\n"
                "- Instagram: Monday, Wednesday, and Friday at 17:00 UTC.\n\n"
                "Pacing Rule:\n"
                "- Launch hero assets on Day 1 across all funded channels, then rotate creative variants on Day 7 for 14-day sprints.",
            ),
        ),
    ),
    SamplePDFSpec(
        filename="Messaging_and_Compliance_FAQ.pdf",
        title="CampaignForge - Messaging Compliance & Citation Policy",
        pages=(
            (
                "1. Approved Claims vs. Prohibited Claims",
                "Approved Claims (Require Citation):\n"
                "- '42% faster campaign launch preparation' (internal Q1 cohort of 140 B2B teams).\n"
                "- '99.95% uptime SLA' (Growth and Enterprise plans).\n"
                "- 'SOC 2 Type II certified' and '0% model training retention'.\n"
                "- '14-day free trial with no credit card required'.\n\n"
                "Strictly Prohibited Claims:\n"
                "- Never promise 'guaranteed 10x ROI' or 'guaranteed revenue lift'.\n"
                "- Never claim 'zero human review required' or '100% autonomous compliance'.\n"
                "- Never invent unverified pricing discounts or competitor failure statistics.",
            ),
            (
                "2. Mandatory Citation Policy",
                "Grounding & Source Attribution:\n"
                "- Every quantitative product claim, SLA, security certification, pricing tier, or benchmark cited in campaign copy or copy decks MUST include an inline [Doc Name, Page X] citation.\n"
                "- Example: 'ForgeFlow AI cuts campaign launch prep by 42% [Product_Fact_Sheet_ForgeFlow.pdf, Page 1].'\n"
                "- If a requested metric is absent from the Brand Knowledge Base, state that it is unverified instead of guessing.",
            ),
        ),
    ),
    SamplePDFSpec(
        filename="Creative_Collateral_Visual_Specs.pdf",
        title="CampaignForge - Creative Collateral & Banner Specifications",
        pages=(
            (
                "1. Platform Aspect Ratios & Safe Zones",
                "Mandatory Banner Dimensions:\n"
                "- LinkedIn Sponsored Content Banner: 1200x628 pixels (1.91:1 landscape aspect ratio).\n"
                "- Instagram Feed Carousel / Stat Card: 1080x1080 pixels (1:1 square aspect ratio).\n"
                "- YouTube Video Thumbnail & Companion Banner: 1280x720 pixels (16:9 widescreen aspect ratio).\n\n"
                "Safe Zone Padding:\n"
                "- Maintain at least 5.5% outer margin padding on all edges so mobile feed crops never clip the CampaignForge pill or CTA button.",
            ),
            (
                "2. Scrim Contrast & Overlay Hierarchy",
                "Overlay Composition:\n"
                "- Apply a bottom-weighted Midnight Slate (#0F172A) gradient scrim starting at 35% height to guarantee >= 4.5:1 WCAG AA contrast for white headlines.\n"
                "- Render CTA buttons in Electric Cobalt (#3B82F6) with bold white text.\n"
                "- Avoid placing faces or bright highlights in the bottom-left CTA zone on YouTube 1280x720 thumbnails.",
            ),
        ),
    ),
    SamplePDFSpec(
        filename="Competitor_Positioning_Battlecard.pdf",
        title="ForgeFlow AI - Competitor Positioning Battlecard",
        pages=(
            (
                "1. Positioning Against Legacy Manual Spreadsheets",
                "Core Differentiation:\n"
                "- Legacy spreadsheet workflows force marketing ops teams to manually copy-paste budgets, UTMs, and creative briefs across disconnected tools.\n"
                "- ForgeFlow AI unifies Brand Guidelines RAG, deterministic integer-cent budget allocation, and multi-channel scheduling in a single audit-ready workspace.\n"
                "- Highlight 15-minute guided onboarding and native Salesforce, HubSpot, and Marketo sync without naming unverified third-party outage stats.",
            ),
            (
                "2. Positioning Against Generic AI Copy Tools",
                "Why B2B Teams Switch:\n"
                "- Generic LLM wrappers lack persistent Brand Memory and invent unverified product specs.\n"
                "- ForgeFlow AI enforces [Doc Name, Page X] source citations, blocks prohibited claims, and preserves brand hex colors (#0F172A, #3B82F6) deterministically across LinkedIn, Instagram, and YouTube.",
            ),
        ),
    ),
    SamplePDFSpec(
        filename="Enterprise_ROI_Case_Studies.pdf",
        title="ForgeFlow AI - Verified Enterprise Case Studies",
        pages=(
            (
                "1. FinTech Case Study: Meridian Ledger (Series C SaaS)",
                "Customer Profile & Results:\n"
                "- Meridian Ledger deployed ForgeFlow AI across its 12-person B2B demand-generation team on LinkedIn and YouTube.\n"
                "- Verified Outcome: Reduced cross-channel campaign launch prep by 44% within 60 days while enforcing zero-emoji LinkedIn compliance across 38 executive ads.\n"
                "- Security Gate: Approved by InfoSec due to SOC 2 Type II certification and 0% model training retention.",
            ),
            (
                "2. Cloud Infrastructure Case Study: NimbusOps",
                "Customer Profile & Results:\n"
                "- NimbusOps migrated 18 quarterly product launches from manual agencies to ForgeFlow AI Growth Plan ($799/month).\n"
                "- Verified Outcome: Achieved 2.7% LinkedIn Lead Gen CTR (above the 2.4% Q1 benchmark) and paired YouTube 5-second hooks with 'Watch 60s demo' CTAs.",
            ),
        ),
    ),
)


def _write_pdf(target: Path, spec: SamplePDFSpec) -> None:
    doc = pymupdf.open()
    try:
        for idx, (heading, body) in enumerate(spec.pages, start=1):
            page = doc.new_page(width=612, height=792)  # US Letter
            header_rect = pymupdf.Rect(50, 40, 562, 80)
            page.insert_textbox(
                header_rect,
                spec.title,
                fontsize=14,
                fontname="helv",
                color=(0.06, 0.09, 0.16),
            )
            sub_rect = pymupdf.Rect(50, 78, 562, 110)
            page.insert_textbox(
                sub_rect,
                heading,
                fontsize=12,
                fontname="helv",
                color=(0.23, 0.51, 0.96),
            )
            body_rect = pymupdf.Rect(50, 120, 562, 730)
            page.insert_textbox(
                body_rect,
                body,
                fontsize=10.5,
                fontname="helv",
                color=(0.12, 0.16, 0.22),
            )
            footer_rect = pymupdf.Rect(50, 745, 562, 775)
            page.insert_textbox(
                footer_rect,
                f"{spec.filename} - Page {idx} of {len(spec.pages)}",
                fontsize=8.5,
                fontname="helv",
                color=(0.4, 0.45, 0.53),
            )
        doc.save(target)
    finally:
        doc.close()


def ensure_sample_brand_pdfs(
    docs_dir: Path, *, overwrite: bool = False
) -> list[Path]:
    """Ensure sample company brand PDFs exist in `docs_dir`."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(docs_dir.glob("*.pdf"))
    sample_names = {spec.filename for spec in SAMPLE_BRAND_PDFS}
    existing_names = {p.name for p in existing}

    # If user already placed custom non-sample PDFs (and not overwrite), leave docs_dir untouched.
    if existing and not overwrite and not existing_names.issubset(sample_names):
        return existing
    if existing and not overwrite and sample_names.issubset(existing_names):
        return existing

    created: list[Path] = []
    for spec in SAMPLE_BRAND_PDFS:
        target = docs_dir / spec.filename
        if overwrite or not target.exists():
            _write_pdf(target, spec)
        created.append(target)
    return sorted(docs_dir.glob("*.pdf"))
