"""Hybrid FAISS + BM25 Brand Knowledge Base with metadata-filtered RRF retrieval."""
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

from cf_agent.config import Settings
from cf_agent.rag.embeddings import EmbeddingBackend, build_embedding_backend
from cf_agent.rag.ingest import DocumentChunk, ingest_pdf_directory
from cf_agent.rag.sample_docs import ensure_sample_brand_pdfs

_BM25_TOKEN_RE = re.compile(r"#?[a-z0-9]+")
_INDEX_SCHEMA_VERSION = 3


def tokenize_for_bm25(text: str) -> list[str]:
    return _BM25_TOKEN_RE.findall(text.lower())


def _chunk_bm25_tokens(chunk: DocumentChunk) -> list[str]:
    """Enrich BM25 tokens with structural metadata (doc name, section, platforms, topics)."""
    meta_prefix = " ".join(
        part
        for part in (
            chunk.doc_name.replace("_", " ").replace(".pdf", ""),
            chunk.section_title,
            " ".join(chunk.platforms),
            " ".join(t.replace("_", " ") for t in chunk.topic_tags),
        )
        if part
    )
    combined = f"{meta_prefix}\n{chunk.text}" if meta_prefix else chunk.text
    return tokenize_for_bm25(combined) or ["_empty_"]


class RetrievedChunk(BaseModel):
    """One hybrid-retrieved document chunk with RRF, per-retriever ranks, and metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    citation: str
    text: str
    section_title: str = ""
    doc_type: str = "brand_doc"
    platforms: list[str] = Field(default_factory=list)
    topic_tags: list[str] = Field(default_factory=list)
    rrf_score: float = Field(ge=0.0)
    vector_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    bm25_score: float | None = None


def reciprocal_rank_fusion(
    vector_ranked: Sequence[tuple[int, float]],
    bm25_ranked: Sequence[tuple[int, float]],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
    metadata_boosts: dict[int, float] | None = None,
) -> list[tuple[int, float, int | None, int | None, float | None, float | None]]:
    """Fuse dense vector and sparse BM25 rankings using Reciprocal Rank Fusion.

    Optional `metadata_boosts` adds a small deterministic tie-breaking/metadata affinity bonus.
    Returns tuples of:
        (doc_idx, rrf_score, vector_rank, bm25_rank, vector_score, bm25_score)
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    if top_k < 1:
        return []

    scores: dict[int, float] = {}
    v_rank_map: dict[int, int] = {}
    v_score_map: dict[int, float] = {}
    b_rank_map: dict[int, int] = {}
    b_score_map: dict[int, float] = {}

    for rank, (idx, score) in enumerate(vector_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        v_rank_map[idx] = rank
        v_score_map[idx] = float(score)

    for rank, (idx, score) in enumerate(bm25_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        b_rank_map[idx] = rank
        b_score_map[idx] = float(score)

    if metadata_boosts:
        for idx, boost in metadata_boosts.items():
            if idx in scores and boost > 0:
                scores[idx] += boost

    ordered = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            min(
                v_rank_map.get(item[0], 10**9),
                b_rank_map.get(item[0], 10**9),
            ),
            item[0],
        ),
    )

    fused: list[
        tuple[int, float, int | None, int | None, float | None, float | None]
    ] = []
    for idx, rrf_score in ordered[:top_k]:
        fused.append(
            (
                idx,
                round(rrf_score, 8),
                v_rank_map.get(idx),
                b_rank_map.get(idx),
                v_score_map.get(idx),
                b_score_map.get(idx),
            )
        )
    return fused


def _directory_fingerprint(
    docs_dir: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    files = []
    if docs_dir.exists():
        for pdf in sorted(docs_dir.glob("*.pdf")):
            st = pdf.stat()
            files.append(
                {
                    "name": pdf.name,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
            )
    payload = {
        "schema_version": _INDEX_SCHEMA_VERSION,
        "files": files,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {"digest": digest, **payload}


class HybridBrandIndex:
    """FAISS dense + BM25 sparse index over brand PDF chunks, fused via RRF."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        faiss_index: faiss.IndexFlatIP,
        embedder: EmbeddingBackend,
        *,
        rrf_k: int = 60,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        if len(chunks) != faiss_index.ntotal:
            raise ValueError(
                f"Chunk count ({len(chunks)}) != FAISS vector count ({faiss_index.ntotal})"
            )
        self.chunks = chunks
        self._index = faiss_index
        self._embedder = embedder
        self.rrf_k = rrf_k
        self.manifest = manifest or {}
        tokenized = [_chunk_bm25_tokens(c) for c in chunks]
        self._bm25 = BM25Okapi(tokenized) if chunks else None

    @classmethod
    def from_chunks(
        cls,
        chunks: list[DocumentChunk],
        embedder: EmbeddingBackend,
        *,
        rrf_k: int = 60,
        manifest: dict[str, Any] | None = None,
    ) -> "HybridBrandIndex":
        if not chunks:
            dim = getattr(embedder, "dimension", 0) or 384
            index = faiss.IndexFlatIP(dim)
            return cls([], index, embedder, rrf_k=rrf_k, manifest=manifest)

        vectors = embedder.embed_texts(
            [c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT"
        )
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        meta = dict(manifest or {})
        meta["embedder_name"] = getattr(embedder, "name", "unknown")
        meta["dimension"] = int(vecs.shape[1])
        meta["schema_version"] = _INDEX_SCHEMA_VERSION
        return cls(chunks, index, embedder, rrf_k=rrf_k, manifest=meta)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_dir / "faiss.index"))
        chunks_payload = [c.model_dump() for c in self.chunks]
        (index_dir / "chunks.json").write_text(
            json.dumps(chunks_payload, indent=2), encoding="utf-8"
        )
        manifest_payload = {
            **self.manifest,
            "schema_version": _INDEX_SCHEMA_VERSION,
            "rrf_k": self.rrf_k,
            "chunk_count": len(self.chunks),
            "embedder_name": getattr(
                self._embedder, "name", self.manifest.get("embedder_name", "unknown")
            ),
            "dimension": self._index.d,
        }
        (index_dir / "manifest.json").write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        index_dir: Path,
        embedder: EmbeddingBackend,
        *,
        rrf_k: int | None = None,
    ) -> "HybridBrandIndex":
        manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        raw_chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
        index = faiss.read_index(str(index_dir / "faiss.index"))
        if hasattr(embedder, "dimension") and getattr(embedder, "dimension", 0) == 0:
            embedder.dimension = int(index.d)
        effective_k = rrf_k if rrf_k is not None else int(manifest.get("rrf_k", 60))
        return cls(chunks, index, embedder, rrf_k=effective_k, manifest=manifest)

    def _rebuild_vectors_with_current_embedder(self) -> None:
        if not self.chunks:
            return
        vectors = self._embedder.embed_texts(
            [c.text for c in self.chunks], task_type="RETRIEVAL_DOCUMENT"
        )
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        new_index = faiss.IndexFlatIP(vecs.shape[1])
        new_index.add(vecs)
        self._index = new_index
        self.manifest["embedder_name"] = getattr(self._embedder, "name", "unknown")
        self.manifest["dimension"] = int(vecs.shape[1])

    def _filter_indices(
        self,
        *,
        doc_filter: str | None,
        doc_type_filter: str | None,
        platform_filter: str | None,
        topic_filter: str | None,
        include_general_platforms: bool,
    ) -> set[int]:
        allowed = set(range(len(self.chunks)))
        if doc_filter and doc_filter.strip():
            needle = doc_filter.strip().lower()
            allowed = {i for i in allowed if needle in self.chunks[i].doc_name.lower()}
        if doc_type_filter and doc_type_filter.strip():
            dt = doc_type_filter.strip().lower()
            allowed = {i for i in allowed if self.chunks[i].doc_type.lower() == dt}
        if platform_filter and platform_filter.strip() and platform_filter.strip().lower() != "all":
            pf = platform_filter.strip().lower()
            if include_general_platforms:
                allowed = {
                    i
                    for i in allowed
                    if pf in self.chunks[i].platforms or not self.chunks[i].platforms
                }
            else:
                allowed = {i for i in allowed if pf in self.chunks[i].platforms}
        if topic_filter and topic_filter.strip():
            tf = topic_filter.strip().lower()
            allowed = {i for i in allowed if tf in self.chunks[i].topic_tags}
        return allowed

    def _compute_metadata_boosts(
        self,
        query: str,
        allowed: set[int],
        *,
        platform_filter: str | None = None,
    ) -> dict[int, float]:
        q_tokens = set(tokenize_for_bm25(query))
        if not q_tokens and not platform_filter:
            return {}
        pf = (
            platform_filter.strip().lower()
            if platform_filter and platform_filter.strip().lower() != "all"
            else None
        )
        boosts: dict[int, float] = {}
        for idx in allowed:
            chunk = self.chunks[idx]
            boost = 0.0
            if pf and pf in chunk.platforms:
                boost += 0.003
            elif any(p in q_tokens for p in chunk.platforms):
                boost += 0.0025
            if chunk.section_title:
                sec_tokens = set(tokenize_for_bm25(chunk.section_title))
                overlap = len(q_tokens & sec_tokens)
                if overlap:
                    boost += min(0.003, 0.001 * overlap)
            if any(
                tag_tok in q_tokens
                for tag in chunk.topic_tags
                for tag_tok in tag.split("_")
            ):
                boost += 0.0015
            if boost > 0:
                boosts[idx] = boost
        return boosts

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_filter: str | None = None,
        doc_type_filter: str | None = None,
        platform_filter: str | None = None,
        topic_filter: str | None = None,
        include_general_platforms: bool = False,
        candidate_k: int = 20,
    ) -> list[RetrievedChunk]:
        if not self.chunks or top_k < 1 or not query.strip():
            return []

        allowed = self._filter_indices(
            doc_filter=doc_filter,
            doc_type_filter=doc_type_filter,
            platform_filter=platform_filter,
            topic_filter=topic_filter,
            include_general_platforms=include_general_platforms,
        )
        if not allowed:
            return []

        q_vec = np.ascontiguousarray(
            self._embedder.embed_query(query).reshape(1, -1), dtype=np.float32
        )
        if q_vec.shape[1] != self._index.d:
            self._rebuild_vectors_with_current_embedder()
            q_vec = np.ascontiguousarray(
                self._embedder.embed_query(query).reshape(1, -1), dtype=np.float32
            )

        has_filter = bool(
            (doc_filter and doc_filter.strip())
            or (doc_type_filter and doc_type_filter.strip())
            or (platform_filter and platform_filter.strip() and platform_filter.strip().lower() != "all")
            or (topic_filter and topic_filter.strip())
        )
        k_search = (
            len(self.chunks)
            if has_filter
            else min(len(self.chunks), max(candidate_k, top_k * 3))
        )
        v_scores, v_indices = self._index.search(q_vec, k_search)

        vector_ranked: list[tuple[int, float]] = []
        for idx_raw, score_raw in zip(v_indices[0], v_scores[0]):
            idx = int(idx_raw)
            if idx < 0 or idx not in allowed:
                continue
            vector_ranked.append((idx, float(score_raw)))

        bm25_ranked: list[tuple[int, float]] = []
        if self._bm25 is not None:
            q_tokens = tokenize_for_bm25(query)
            if q_tokens:
                raw_bm25 = self._bm25.get_scores(q_tokens)
                candidates = [
                    (idx, float(raw_bm25[idx]))
                    for idx in allowed
                    if float(raw_bm25[idx]) > 0.0
                ]
                candidates.sort(key=lambda item: (-item[1], item[0]))
                bm25_ranked = candidates[: max(candidate_k, top_k * 3)]

        boosts = self._compute_metadata_boosts(
            query, allowed, platform_filter=platform_filter
        )
        fused = reciprocal_rank_fusion(
            vector_ranked,
            bm25_ranked,
            rrf_k=self.rrf_k,
            top_k=top_k,
            metadata_boosts=boosts,
        )
        results: list[RetrievedChunk] = []
        for idx, rrf_score, v_rank, b_rank, v_score, b_score in fused:
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    citation=chunk.citation,
                    text=chunk.text,
                    section_title=chunk.section_title,
                    doc_type=chunk.doc_type,
                    platforms=chunk.platforms,
                    topic_tags=chunk.topic_tags,
                    rrf_score=rrf_score,
                    vector_rank=v_rank,
                    bm25_rank=b_rank,
                    vector_score=round(v_score, 6) if v_score is not None else None,
                    bm25_score=round(b_score, 6) if b_score is not None else None,
                )
            )
        return results


def build_or_load_brand_index(
    settings: Settings,
    *,
    embedder: EmbeddingBackend | None = None,
    rebuild: bool = False,
    ensure_samples: bool = True,
) -> HybridBrandIndex:
    """Ensure sample brand PDFs exist (if empty), then load or build the FAISS+BM25 RRF index."""
    if ensure_samples:
        ensure_sample_brand_pdfs(settings.brand_docs_dir)

    backend = embedder or build_embedding_backend(settings)
    fingerprint = _directory_fingerprint(
        settings.brand_docs_dir,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )

    manifest_file = settings.rag_index_dir / "manifest.json"
    faiss_file = settings.rag_index_dir / "faiss.index"
    chunks_file = settings.rag_index_dir / "chunks.json"

    if (
        not rebuild
        and manifest_file.is_file()
        and faiss_file.is_file()
        and chunks_file.is_file()
    ):
        try:
            saved = json.loads(manifest_file.read_text(encoding="utf-8"))
            same_schema = saved.get("schema_version") == _INDEX_SCHEMA_VERSION
            same_docs = saved.get("digest") == fingerprint["digest"]
            same_embedder = (
                saved.get("embedder_name") == getattr(backend, "name", "")
                or settings.embedding_provider == "auto"
            )
            if same_schema and same_docs and same_embedder:
                return HybridBrandIndex.load(
                    settings.rag_index_dir, backend, rrf_k=settings.rag_rrf_k
                )
        except Exception:
            pass

    chunks = ingest_pdf_directory(
        settings.brand_docs_dir,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    index = HybridBrandIndex.from_chunks(
        chunks,
        backend,
        rrf_k=settings.rag_rrf_k,
        manifest=fingerprint,
    )
    index.save(settings.rag_index_dir)
    return index
