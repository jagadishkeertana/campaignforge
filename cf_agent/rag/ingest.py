"""PDF extraction with page tracking, metadata enrichment, and boundary-aware chunking."""
import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

_NUMBERED_HEADING_RE = re.compile(r"^\d+\.\s+[A-Z][^\n]{2,90}$")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,3}\s+[A-Za-z0-9][^\n]{2,90}$")
_COLON_HEADING_RE = re.compile(r"^[A-Z][A-Za-z0-9 &/()\-]{2,60}:$")
_PLATFORMS = ("linkedin", "instagram", "youtube")

_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "visual_palette",
        re.compile(
            r"(?:#[0-9a-f]{6}|\bscrim\b|\bcontrast\b|\bsafe zone\b|\bpill\b|\bbanner\b|\b1200x628\b|\b1080x1080\b|\b1280x720\b|\btone-on-tone\b|\bvisual prompt\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "tone_voice",
        re.compile(
            r"(?:\btone\b|\bvoice\b|\bemoji\b|\b5-second hook\b|\bhook\b|\bhashtag\b|\bexecutive\b|\bcta\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "pricing_sla",
        re.compile(
            r"(?:\$\d+|\bpricing\b|\bstarter plan\b|\bgrowth plan\b|\benterprise plan\b|\bsla\b|\buptime\b|\blatency\b|\bfree trial\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "security_compliance",
        re.compile(
            r"(?:\bsoc\s*2\b|\bgdpr\b|\bccpa\b|\baes-256\b|\btls\b|\bprohibited\b|\bcitation\b|\bcompliance\b|\bdisallowed\b|\btraining retention\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "performance_benchmarks",
        re.compile(
            r"(?:\bctr\b|\bcpl\b|\bvtr\b|\bbenchmark\b|\bbudget split\b|\bcadence\b|\bcohort\b|\bcase study\b|\broi\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "competitor_positioning",
        re.compile(
            r"(?:\bcompetitor\b|\bbattlecard\b|\blegacy\b|\balternative\b|\bpositioning\b|\bvs\.?\b)",
            re.IGNORECASE,
        ),
    ),
)


class PageText(BaseModel):
    """Extracted text from one PDF page (1-indexed)."""

    model_config = ConfigDict(frozen=True)

    doc_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    text: str


class DocumentChunk(BaseModel):
    """Chunked span of a PDF page with deterministic citation and retrieval metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    doc_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    section_title: str = ""
    doc_type: str = "brand_doc"
    platforms: list[str] = Field(default_factory=list)
    topic_tags: list[str] = Field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"[{self.doc_name}, Page {self.page_number}]"


def _normalize_page_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def infer_doc_type(doc_name: str) -> str:
    """Classify document role from filename for metadata pre-filtering."""
    lower = doc_name.lower()
    # Check compliance/legal first so 'Campaign_Compliance_Policy.pdf' isn't misclassified as playbook.
    if any(k in lower for k in ("compliance", "faq", "legal", "policy", "disclaimer")):
        return "compliance_faq"
    if any(k in lower for k in ("style", "visual", "collateral", "voice")) or (
        "brand" in lower and "guide" in lower
    ):
        return "style_guide"
    if any(
        k in lower
        for k in ("fact", "product", "spec", "pricing", "security", "case_stud", "roi")
    ):
        return "product_fact_sheet"
    if any(k in lower for k in ("playbook", "campaign", "battlecard", "competitor")):
        return "campaign_playbook"
    return "brand_doc"


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    return bool(
        _NUMBERED_HEADING_RE.match(stripped)
        or _MARKDOWN_HEADING_RE.match(stripped)
        or _COLON_HEADING_RE.match(stripped)
    )


def _find_headings_with_offsets(page_text: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    cursor = 0
    for line in page_text.split("\n"):
        stripped = line.strip()
        if stripped and _is_heading_line(stripped):
            headings.append((cursor, stripped.lstrip("#").strip()))
        cursor += len(line) + 1
    return headings


def extract_section_title(
    page_text: str, chunk_text_span: str, *, chunk_start_offset: int | None = None
) -> str:
    """Identify the section heading inside `chunk_text_span` or nearest preceding heading on the page."""
    for line in chunk_text_span.splitlines():
        stripped = line.strip()
        if stripped and _is_heading_line(stripped):
            return stripped.lstrip("#").strip()

    headings = _find_headings_with_offsets(page_text)
    if not headings:
        return ""

    if chunk_start_offset is None:
        anchor = chunk_text_span.strip()[:40]
        idx = page_text.find(anchor) if anchor else -1
        chunk_start_offset = idx if idx >= 0 else 0

    nearest = ""
    for offset, title in headings:
        if offset <= chunk_start_offset:
            nearest = title
        else:
            break
    return nearest or headings[0][1]


def extract_platform_tags(text: str) -> list[str]:
    """Extract social platform metadata tags mentioned in the chunk."""
    lower = text.lower()
    return [p for p in _PLATFORMS if re.search(rf"\b{p}\b", lower)]


def extract_topic_tags(text: str) -> list[str]:
    """Extract deterministic marketing domain topic tags for pre-filtered retrieval."""
    return [name for name, pattern in _TOPIC_PATTERNS if pattern.search(text)]


def extract_pdf_pages(pdf_path: Path) -> list[PageText]:
    """Extract non-empty pages from a PDF file with 1-indexed page numbers."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = _normalize_page_text(page.get_text("text") or "")
            if text:
                pages.append(
                    PageText(doc_name=pdf_path.name, page_number=idx, text=text)
                )
    return pages


def _choose_split_point(text: str, start: int, hard_end: int) -> int:
    """Prefer paragraph, sentence, or word boundaries near `hard_end`."""
    if hard_end >= len(text):
        return len(text)
    window_start = start + max(1, (hard_end - start) // 2)
    window = text[window_start:hard_end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "):
        pos = window.rfind(sep)
        if pos != -1:
            candidate = window_start + pos + len(sep.rstrip())
            if candidate > start:
                return candidate
    return hard_end


def _chunk_text_with_offsets(
    text: str,
    *,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[tuple[int, str]]:
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    normalized = _normalize_page_text(text)
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [(0, normalized)]

    spans: list[tuple[int, str]] = []
    start = 0
    total = len(normalized)

    while start < total:
        hard_end = min(total, start + chunk_size)
        end = _choose_split_point(normalized, start, hard_end)
        piece = normalized[start:end].strip()
        if piece:
            spans.append((start, piece))
        if end >= total:
            break
        next_start = max(start + 1, end - chunk_overlap)
        while next_start < total and normalized[next_start].isspace():
            next_start += 1
        start = next_start

    return spans


def chunk_text(
    text: str,
    *,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text into overlapping chunks while respecting sentence/word boundaries."""
    return [
        piece
        for _offset, piece in _chunk_text_with_offsets(
            text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    ]


def ingest_pdf_directory(
    docs_dir: Path,
    *,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Extract and chunk every PDF in `docs_dir`, preserving citations and structural metadata."""
    if not docs_dir.exists():
        return []

    chunks: list[DocumentChunk] = []
    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        doc_type = infer_doc_type(pdf_path.name)
        for page in extract_pdf_pages(pdf_path):
            spans = _chunk_text_with_offsets(
                page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for idx, (start_offset, piece) in enumerate(spans):
                section = extract_section_title(
                    page.text, piece, chunk_start_offset=start_offset
                )
                enriched_text = f"{section}\n{piece}" if section else piece
                platforms = extract_platform_tags(enriched_text)
                topics = extract_topic_tags(enriched_text)
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{page.doc_name}::p{page.page_number}::c{idx}",
                        doc_name=page.doc_name,
                        page_number=page.page_number,
                        chunk_index=idx,
                        text=piece,
                        section_title=section,
                        doc_type=doc_type,
                        platforms=platforms,
                        topic_tags=topics,
                    )
                )
    return chunks
