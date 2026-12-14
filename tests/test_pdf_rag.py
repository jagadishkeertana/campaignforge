from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest

from cf_agent.config import Settings
from cf_agent.rag.citations import (
    check_brand_compliance,
    extract_citations,
    validate_citations,
)
from cf_agent.rag.embeddings import (
    FallbackEmbeddingBackend,
    GeminiEmbeddingBackend,
    LocalHashEmbeddingBackend,
    RAGEmbeddingError,
)
from cf_agent.rag.ingest import (
    chunk_text,
    extract_pdf_pages,
    infer_doc_type,
    ingest_pdf_directory,
)
from cf_agent.rag.sample_docs import ensure_sample_brand_pdfs
from cf_agent.rag.store import (
    HybridBrandIndex,
    build_or_load_brand_index,
    reciprocal_rank_fusion,
)
from cf_agent.schemas import ToolCall
from cf_agent.tools.brand_rag import build_brand_search_tool
from cf_agent.tools.registry import ToolRegistry


def test_sample_pdfs_and_page_number_ingestion(tmp_path):
    docs_dir = tmp_path / "brand_docs"
    pdfs = ensure_sample_brand_pdfs(docs_dir)
    assert len(pdfs) == 7
    # Calling again without overwrite is a no-op.
    assert ensure_sample_brand_pdfs(docs_dir) == sorted(docs_dir.glob("*.pdf"))

    style_pages = extract_pdf_pages(docs_dir / "Brand_Style_Guide.pdf")
    assert [p.page_number for p in style_pages] == [1, 2, 3]
    assert "#0F172A" in style_pages[0].text
    assert "Never use emojis on LinkedIn" in style_pages[1].text

    chunks = ingest_pdf_directory(docs_dir, chunk_size=450, chunk_overlap=80)
    assert len(chunks) >= 20
    assert all(c.page_number >= 1 for c in chunks)
    assert any(c.citation == "[Product_Fact_Sheet_ForgeFlow.pdf, Page 2]" for c in chunks)
    assert any(c.citation == "[Creative_Collateral_Visual_Specs.pdf, Page 1]" for c in chunks)
    assert any(c.citation == "[Competitor_Positioning_Battlecard.pdf, Page 2]" for c in chunks)
    assert any(c.citation == "[Enterprise_ROI_Case_Studies.pdf, Page 1]" for c in chunks)


def test_chunk_text_overlap_and_validation():
    text = (
        "First sentence gives context about ForgeFlow AI onboarding. "
        "Second sentence describes 99.95% uptime SLA for Growth plans. "
        "Third sentence covers SOC 2 Type II encryption and GDPR compliance."
    )
    chunks = chunk_text(text, chunk_size=90, chunk_overlap=25)
    assert len(chunks) >= 2
    # Overlap means trailing words from chunk 0 reappear in chunk 1.
    tail_words = chunks[0].split()[-2:]
    assert any(w in chunks[1] for w in tail_words)

    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_text(text, chunk_size=100, chunk_overlap=100)


def test_reciprocal_rank_fusion_combines_vector_and_bm25():
    # Doc 2 appears #1 in vector and #2 in BM25 -> highest fused score.
    vector_ranked = [(2, 0.92), (0, 0.88), (1, 0.70)]
    bm25_ranked = [(1, 8.5), (2, 7.9), (3, 4.1)]
    fused = reciprocal_rank_fusion(vector_ranked, bm25_ranked, rrf_k=60, top_k=4)

    assert fused[0][0] == 2
    expected_rrf_doc2 = round(1 / 61 + 1 / 62, 8)
    assert fused[0][1] == expected_rrf_doc2
    assert fused[0][2] == 1  # vector_rank
    assert fused[0][3] == 2  # bm25_rank


def test_hybrid_brand_index_search_persist_and_reload(tmp_path):
    docs_dir = tmp_path / "brand_docs"
    index_dir = tmp_path / "rag_index"
    settings = Settings(
        brand_docs_dir=docs_dir,
        rag_index_dir=index_dir,
        embedding_provider="local",
        rag_chunk_size=550,
        rag_chunk_overlap=80,
    )
    index = build_or_load_brand_index(settings)
    assert (index_dir / "faiss.index").is_file()
    assert (index_dir / "chunks.json").is_file()
    assert (index_dir / "manifest.json").is_file()

    sla_hits = index.search("99.95% uptime SLA Growth plan pricing", top_k=3)
    assert sla_hits
    assert any(
        h.doc_name == "Product_Fact_Sheet_ForgeFlow.pdf" and h.page_number == 2
        for h in sla_hits
    )

    linkedin_hits = index.search(
        "LinkedIn emojis tone", top_k=3, doc_filter="Brand_Style_Guide"
    )
    assert linkedin_hits
    assert all(h.doc_name == "Brand_Style_Guide.pdf" for h in linkedin_hits)
    assert any("emojis" in h.text.lower() for h in linkedin_hits)

    # Reload persisted index and confirm identical top hit.
    reloaded = HybridBrandIndex.load(index_dir, LocalHashEmbeddingBackend())
    reloaded_hits = reloaded.search("99.95% uptime SLA Growth plan pricing", top_k=3)
    assert reloaded_hits[0].chunk_id == sla_hits[0].chunk_id


def test_gemini_embedding_backend_and_fallback():
    fake_sdk = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in kwargs["contents"]]
            )
        )
    )
    gem = GeminiEmbeddingBackend(api_key="fake", model="gemini-embedding-001", client=fake_sdk)
    vecs = gem.embed_texts(["hello", "world"])
    assert vecs.shape == (2, 2)
    assert np.allclose(vecs[0], np.array([0.6, 0.8], dtype=np.float32))

    class FailingPrimary:
        name = "failing"
        dimension = 0

        def embed_texts(self, texts, *, task_type="RETRIEVAL_DOCUMENT"):
            raise RAGEmbeddingError("quota 429")

        def embed_query(self, query):
            raise RAGEmbeddingError("quota 429")

    fb = FallbackEmbeddingBackend(FailingPrimary(), LocalHashEmbeddingBackend(dimension=128))
    arr = fb.embed_texts(["CampaignForge #0F172A"])
    assert arr.shape == (1, 128)
    assert fb.name == "local_hash_128"


def test_brand_search_tool_and_citation_validation(tmp_path):
    settings = Settings(
        brand_docs_dir=tmp_path / "docs",
        rag_index_dir=tmp_path / "idx",
        embedding_provider="local",
    )
    index = build_or_load_brand_index(settings)
    reg = ToolRegistry()
    reg.register(build_brand_search_tool(index))

    res = reg.execute(
        ToolCall(
            name="search_brand_guidelines",
            args={"query": "42% faster campaign launch SOC 2", "top_k": 3},
        )
    )
    assert res.ok
    assert res.data["retrieval_method"] == "hybrid_faiss_bm25_rrf"
    assert res.data["count"] >= 1
    assert res.data["results"][0]["citation"].startswith("[")

    valid_copy = (
        "ForgeFlow AI cuts campaign setup by 42% [Product_Fact_Sheet_ForgeFlow.pdf, Page 1] "
        "and is SOC 2 Type II certified [Product_Fact_Sheet_ForgeFlow.pdf, Page 3]."
    )
    report_ok = validate_citations(
        valid_copy, index.chunks, require_at_least_one_citation=True
    )
    assert report_ok.passed
    assert len(extract_citations(valid_copy)) == 2
    assert report_ok.uncited_claim_lines == []

    bad_copy = (
        "ForgeFlow AI gives 99.99% uptime [Invented_Spec.pdf, Page 9].\n"
        "Starter plan costs $199/month with 50% lift."
    )
    report_bad = validate_citations(bad_copy, index.chunks)
    assert not report_bad.passed
    assert len(report_bad.invalid_citations) == 1
    assert len(report_bad.uncited_claim_lines) == 1


def test_rag_edge_cases_empty_dir_blank_pages_and_dim_mismatch_rebuild(tmp_path):
    # 1. Empty docs_dir produces valid empty index that returns [] on search.
    empty_docs = tmp_path / "empty_docs"
    empty_docs.mkdir()
    empty_settings = Settings(
        brand_docs_dir=empty_docs,
        rag_index_dir=tmp_path / "empty_idx",
        embedding_provider="local",
    )
    empty_index = build_or_load_brand_index(empty_settings, ensure_samples=False)
    assert empty_index.chunks == []
    assert empty_index.search("anything") == []

    # 2. Missing PDF raises FileNotFoundError; blank PDF pages are skipped preserving real page numbers.
    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(tmp_path / "missing.pdf")

    sparse_pdf = tmp_path / "Sparse.pdf"
    doc = pymupdf.open()
    try:
        doc.new_page()  # Page 1: intentionally blank
        p2 = doc.new_page()
        p2.insert_text((50, 100), "Page two contains verified #0F172A hex and SOC 2 Type II.")
        doc.save(sparse_pdf)
    finally:
        doc.close()

    pages = extract_pdf_pages(sparse_pdf)
    assert len(pages) == 1
    assert pages[0].page_number == 2

    # 3. Query edge cases (whitespace, unmatched doc_filter, top_k > chunk_count).
    docs_dir = tmp_path / "docs"
    idx_dir = tmp_path / "idx"
    settings = Settings(
        brand_docs_dir=docs_dir,
        rag_index_dir=idx_dir,
        embedding_provider="local",
    )
    index = build_or_load_brand_index(settings)
    assert index.search("   ") == []
    assert index.search("SLA", doc_filter="NonExistentDoc") == []
    all_hits = index.search("#0F172A SOC 2", top_k=500)
    assert 1 <= len(all_hits) <= len(index.chunks)

    # 4. Dimension mismatch seamless rebuild (e.g. persisted 16-dim index reloaded with 384-dim local).
    class Tiny16Embedder:
        name = "tiny16"
        dimension = 16

        def embed_texts(self, texts, *, task_type="RETRIEVAL_DOCUMENT"):
            arr = np.ones((len(texts), 16), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

        def embed_query(self, query):
            return self.embed_texts([query])[0]

    tiny_idx_dir = tmp_path / "tiny_idx"
    tiny_index = HybridBrandIndex.from_chunks(index.chunks, Tiny16Embedder())
    tiny_index.save(tiny_idx_dir)

    reloaded_with_local = HybridBrandIndex.load(tiny_idx_dir, LocalHashEmbeddingBackend(384))
    hits_after_fallback = reloaded_with_local.search("99.95% uptime SLA", top_k=3)
    assert hits_after_fallback
    assert any(h.page_number == 2 for h in hits_after_fallback)


def test_citation_stem_and_compliance_policy_checks(tmp_path):
    settings = Settings(
        brand_docs_dir=tmp_path / "docs",
        rag_index_dir=tmp_path / "idx",
        embedding_provider="local",
    )
    index = build_or_load_brand_index(settings)

    # Stem without .pdf & lowercase 'page' accepted; out-of-range page rejected.
    stem_copy = "Primary slate #0F172A [Brand_Style_Guide, page 1]."
    stem_report = validate_citations(stem_copy, index.chunks, require_at_least_one_citation=True)
    assert stem_report.passed

    wrong_page = "Fake page [Brand_Style_Guide.pdf, Page 99]."
    assert not validate_citations(wrong_page, index.chunks).passed

    # strict_uncited_claims fails if numeric product claim lacks citation.
    uncited = "ForgeFlow AI delivers 42% faster campaign setup."
    assert not validate_citations(uncited, index.chunks, strict_uncited_claims=True).passed

    # Prohibited claims and LinkedIn emoji rule violations detected.
    bad_comp = check_brand_compliance(
        full_text="Guaranteed 10x ROI with zero human review!",
        platform_copies={"linkedin": "Launch faster today 🚀"},
        forbid_linkedin_emojis=True,
    )
    assert not bad_comp.passed
    assert len(bad_comp.prohibited_matches) == 2
    assert len(bad_comp.rule_violations) == 1

    good_comp = check_brand_compliance(
        full_text="42% faster launch prep [Product_Fact_Sheet_ForgeFlow.pdf, Page 1].",
        platform_copies={
            "linkedin": "Cut campaign launch prep by 42% [Product_Fact_Sheet_ForgeFlow.pdf, Page 1].",
            "instagram": "Launch faster 🚀",
        },
        forbid_linkedin_emojis=True,
    )
    assert good_comp.passed


def test_rag_metadata_collection_and_prefiltered_retrieval(tmp_path):
    settings = Settings(
        brand_docs_dir=tmp_path / "docs",
        rag_index_dir=tmp_path / "idx",
        embedding_provider="local",
    )
    index = build_or_load_brand_index(settings)

    # Chunks capture doc_type, section_title, and platform tags.
    style_chunks = [c for c in index.chunks if c.doc_type == "style_guide"]
    assert style_chunks
    assert any("youtube" in c.platforms for c in style_chunks)
    assert any(c.section_title.startswith("2.") for c in style_chunks)

    # Pre-filtering restricts RRF candidates to matching metadata only.
    yt_hits = index.search(
        "5-second hook video",
        top_k=5,
        doc_type_filter="style_guide",
        platform_filter="youtube",
    )
    assert yt_hits
    assert all(h.doc_type == "style_guide" and "youtube" in h.platforms for h in yt_hits)

    reg = ToolRegistry()
    reg.register(build_brand_search_tool(index))
    tool_res = reg.execute(
        ToolCall(
            name="search_brand_guidelines",
            args={
                "query": "pricing SLA",
                "doc_type_filter": "product_fact_sheet",
                "top_k": 3,
            },
        )
    )
    assert tool_res.ok
    assert tool_res.data["count"] >= 1
    assert all(
        r["doc_type"] == "product_fact_sheet" for r in tool_res.data["results"]
    )


def test_expanded_corpus_edge_cases_and_strict_metadata_isolation(tmp_path):
    docs_dir = tmp_path / "brand_docs"
    ensure_sample_brand_pdfs(docs_dir)

    # Add 3 extra edge-case PDFs -> 10 PDFs total in one index.
    # Edge Case A: Filename with conflicting keywords ('Campaign' + 'Compliance_Policy') -> compliance_faq.
    assert infer_doc_type("Campaign_Compliance_Policy.pdf") == "compliance_faq"
    assert infer_doc_type("Brand_Voice_Matrix.pdf") == "style_guide"
    assert infer_doc_type("Competitor_Battlecard.pdf") == "campaign_playbook"
    assert infer_doc_type("Enterprise_Pricing_Sheet.pdf") == "product_fact_sheet"

    doc_a = pymupdf.open()
    try:
        p = doc_a.new_page()
        p.insert_textbox(
            pymupdf.Rect(50, 50, 560, 740),
            "## Regional Compliance Rules\n"
            "Strictly prohibited in EMEA LinkedIn campaigns: never claim 100% autonomous compliance.\n"
            "All GDPR data processing addendums require legal sign-off.",
            fontsize=10.5,
        )
        doc_a.save(docs_dir / "Campaign_Compliance_Policy.pdf")
    finally:
        doc_a.close()

    # Edge Case B: Multi-section single page split across multiple chunks (heading tracking).
    doc_b = pymupdf.open()
    try:
        p = doc_b.new_page()
        long_sec1 = " ".join(["AES-256 encryption and SOC-2 governance details."] * 14)
        long_sec2 = " ".join(["YouTube 1280x720 scrim contrast and 5-second hook guidance."] * 14)
        p.insert_textbox(
            pymupdf.Rect(50, 50, 560, 740),
            f"1. Security Controls Overview\n{long_sec1}\n\n2. YouTube Visual Rules\n{long_sec2}",
            fontsize=9.5,
        )
        doc_b.save(docs_dir / "MultiSection_Collateral_Guide.pdf")
    finally:
        doc_b.close()

    # Edge Case C: Unpunctuated dense block + unicode dashes + exact hex/currency codes.
    doc_c = pymupdf.open()
    try:
        p = doc_c.new_page()
        p.insert_textbox(
            pymupdf.Rect(50, 50, 560, 740),
            "Visual Palette Matrix:\n"
            "Midnight Slate #0F172A — primary scrim; Signal Emerald #10B981 — SLA badge.\n"
            + ("workflow automation metrics without punctuation " * 18),
            fontsize=10,
        )
        doc_c.save(docs_dir / "Brand_Voice_Matrix.pdf")
    finally:
        doc_c.close()

    settings = Settings(
        brand_docs_dir=docs_dir,
        rag_index_dir=tmp_path / "idx",
        embedding_provider="local",
        rag_chunk_size=420,
        rag_chunk_overlap=60,
    )
    index = build_or_load_brand_index(settings)
    assert len({c.doc_name for c in index.chunks}) == 10

    # Verify multi-section page assigns Section 2 heading to later chunks on the same page.
    multi_chunks = [
        c for c in index.chunks if c.doc_name == "MultiSection_Collateral_Guide.pdf"
    ]
    assert len(multi_chunks) >= 2
    assert any(c.section_title == "1. Security Controls Overview" for c in multi_chunks)
    assert any(c.section_title == "2. YouTube Visual Rules" for c in multi_chunks)

    # Strict metadata isolation: compliance_faq + linkedin + security_compliance.
    comp_hits = index.search(
        "EMEA autonomous compliance GDPR",
        top_k=5,
        doc_type_filter="compliance_faq",
        platform_filter="linkedin",
        topic_filter="security_compliance",
    )
    assert comp_hits
    assert all(
        h.doc_type == "compliance_faq"
        and "linkedin" in h.platforms
        and "security_compliance" in h.topic_tags
        for h in comp_hits
    )
    assert any(h.doc_name == "Campaign_Compliance_Policy.pdf" for h in comp_hits)

    # Strict platform_filter excludes platform-agnostic chunks (like #0F172A/Pricing without platform name).
    strict_yt = index.search(
        "99.95% uptime SLA Starter Plan $299",
        top_k=10,
        platform_filter="youtube",
        include_general_platforms=False,
    )
    assert all("youtube" in h.platforms for h in strict_yt)
    assert not any(
        h.doc_name == "Product_Fact_Sheet_ForgeFlow.pdf" and h.page_number == 2
        for h in strict_yt
    )

    # include_general_platforms=True includes platform-agnostic product facts alongside YouTube chunks.
    with_general_yt = index.search(
        "99.95% uptime SLA Starter Plan $299",
        top_k=10,
        platform_filter="youtube",
        include_general_platforms=True,
    )
    assert any(
        h.doc_name == "Product_Fact_Sheet_ForgeFlow.pdf" and h.page_number == 2
        for h in with_general_yt
    )

    # Topic filter isolates visual_palette chunks across the 10-PDF corpus.
    vis_hits = index.search(
        "#0F172A scrim contrast 1200x628",
        top_k=5,
        topic_filter="visual_palette",
    )
    assert vis_hits
    assert all("visual_palette" in h.topic_tags for h in vis_hits)
    assert any(h.doc_name == "Creative_Collateral_Visual_Specs.pdf" for h in vis_hits)

