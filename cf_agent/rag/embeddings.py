"""Embedding backends for Hybrid Brand RAG (Gemini Embeddings + deterministic local fallback)."""
import hashlib
import logging
import re
from typing import Any, Protocol

import numpy as np
from google import genai
from google.genai import types

from cf_agent.config import Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9#]+")


class RAGEmbeddingError(RuntimeError):
    """Raised when an embedding backend fails to generate vectors."""


class EmbeddingBackend(Protocol):
    name: str
    dimension: int

    def embed_texts(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> np.ndarray:
        ...

    def embed_query(self, query: str) -> np.ndarray:
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


class LocalHashEmbeddingBackend:
    """Zero-cost deterministic offline feature-hashing embeddings (L2-normalized)."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.name = f"local_hash_{dimension}"

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.5))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.5))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.2))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % self.dimension
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return vec

    def embed_texts(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> np.ndarray:
        _ = task_type
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = np.stack([self._encode_one(t) for t in texts], axis=0)
        return _l2_normalize(mat)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY")[0]


class GeminiEmbeddingBackend:
    """Official google-genai embedding backend (e.g. `gemini-embedding-001`)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        *,
        batch_size: int = 32,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._batch_size = batch_size
        self._client = client or genai.Client(api_key=api_key)
        self.name = f"gemini:{model}"
        self.dimension = 0

    def embed_texts(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension or 1), dtype=np.float32)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                resp = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
            except Exception as exc:
                raise RAGEmbeddingError(
                    f"Gemini embedding request failed ({self._model}): {exc}"
                ) from exc

            embeddings = getattr(resp, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise RAGEmbeddingError(
                    f"Expected {len(batch)} embeddings, received {len(embeddings)}."
                )
            for emb in embeddings:
                values = getattr(emb, "values", None)
                if not values:
                    raise RAGEmbeddingError("Gemini embedding returned empty values.")
                vectors.append(list(values))

        arr = _l2_normalize(np.asarray(vectors, dtype=np.float32))
        self.dimension = int(arr.shape[1])
        return arr

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY")[0]


class FallbackEmbeddingBackend:
    """Try primary embedding backend; transparently fall back to local hash embeddings."""

    def __init__(
        self,
        primary: EmbeddingBackend,
        fallback: EmbeddingBackend | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback or LocalHashEmbeddingBackend()
        self._use_fallback = False
        self.name = getattr(primary, "name", "primary")
        self.dimension = getattr(primary, "dimension", 0)

    def embed_texts(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> np.ndarray:
        if not self._use_fallback:
            try:
                arr = self._primary.embed_texts(texts, task_type=task_type)
                self.name = self._primary.name
                self.dimension = int(arr.shape[1]) if arr.size else self._primary.dimension
                return arr
            except RAGEmbeddingError as exc:
                logger.warning("Falling back to local embeddings: %s", exc)
                self._use_fallback = True

        arr = self._fallback.embed_texts(texts, task_type=task_type)
        self.name = self._fallback.name
        self.dimension = self._fallback.dimension
        return arr

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY")[0]


def build_embedding_backend(settings: Settings) -> EmbeddingBackend:
    """Select embedding backend from settings (`auto`, `gemini`, `local`)."""
    gemini_key = settings.secret_value("gemini_api_key")
    if settings.embedding_provider == "local":
        return LocalHashEmbeddingBackend()
    if settings.embedding_provider == "gemini":
        if not gemini_key:
            raise RAGEmbeddingError(
                "EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY in .env."
            )
        return GeminiEmbeddingBackend(
            api_key=gemini_key, model=settings.gemini_embedding_model
        )

    if gemini_key:
        return FallbackEmbeddingBackend(
            GeminiEmbeddingBackend(
                api_key=gemini_key, model=settings.gemini_embedding_model
            ),
            LocalHashEmbeddingBackend(),
        )
    return LocalHashEmbeddingBackend()
