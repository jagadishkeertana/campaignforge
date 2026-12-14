"""Pillar 3: Brand Guidelines PDF ingestion, hybrid FAISS+BM25 RRF retrieval, and citations."""
from cf_agent.rag.citations import (
    CitationReport,
    ComplianceReport,
    check_brand_compliance,
    extract_citations,
    format_copy_deck_markdown,
    validate_citations,
)
from cf_agent.rag.embeddings import (
    EmbeddingBackend,
    FallbackEmbeddingBackend,
    GeminiEmbeddingBackend,
    LocalHashEmbeddingBackend,
    RAGEmbeddingError,
    build_embedding_backend,
)
from cf_agent.rag.ingest import (
    DocumentChunk,
    PageText,
    chunk_text,
    extract_pdf_pages,
    ingest_pdf_directory,
)
from cf_agent.rag.sample_docs import ensure_sample_brand_pdfs
from cf_agent.rag.store import (
    HybridBrandIndex,
    RetrievedChunk,
    build_or_load_brand_index,
    reciprocal_rank_fusion,
)

__all__ = [
    "CitationReport",
    "ComplianceReport",
    "DocumentChunk",
    "EmbeddingBackend",
    "FallbackEmbeddingBackend",
    "GeminiEmbeddingBackend",
    "HybridBrandIndex",
    "LocalHashEmbeddingBackend",
    "PageText",
    "RAGEmbeddingError",
    "RetrievedChunk",
    "build_embedding_backend",
    "build_or_load_brand_index",
    "check_brand_compliance",
    "chunk_text",
    "ensure_sample_brand_pdfs",
    "extract_citations",
    "extract_pdf_pages",
    "format_copy_deck_markdown",
    "ingest_pdf_directory",
    "reciprocal_rank_fusion",
    "validate_citations",
]
