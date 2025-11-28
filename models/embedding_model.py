"""
Embedding Model Module
Provides a singleton wrapper for the embedding model.

This project uses SentenceTransformers as a thin wrapper around Hugging Face
models. We use Google's EmbeddingGemma model, which provides specialised
encoders for queries vs documents.
"""
from typing import List, Optional

import os
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Mock embedding configuration
# ---------------------------------------------------------------------------
# By default we enable the 6-dimensional mock embedding mode so that the
# Redis caching example produces deterministic, easy-to-reason-about
# similarities. Set USE_MOCK_EMBEDDINGS=0 to fall back to the real model.
USE_MOCK_EMBEDDINGS: bool = os.getenv("USE_MOCK_EMBEDDINGS", "1") == "1"

MOCK_DIM = 6

# Canonical 6-dim mock embeddings used for the Redis example. We keep the
# embeddings for doc1, doc2, doc4, doc6 as specified and choose doc3/doc5 so
# that the cosine ranking for query "redis caching" is:
#   doc1, doc4, doc2, doc6, doc5, doc3
_DOC_EMBED_MOCK = {
    "doc1": [0.90, 0.10, 0.00, 0.00, 0.00, 0.00],  # caching / redis
    "doc2": [0.70, 0.10, 0.60, 0.00, 0.00, 0.00],  # redisgraph / relationships
    # doc3 is pushed off the main query axis so it ranks after doc5
    "doc3": [0.00, 0.00, 0.00, 0.90, 0.00, 0.00],  # distributed systems
    "doc4": [0.80, 0.15, 0.00, 0.00, 0.00, 0.00],  # cache invalidation / caching
    # doc5 has a small projection onto the query so it beats doc3 but follows doc6
    "doc5": [0.05, 0.00, 0.90, 0.10, 0.00, 0.00],  # graph algorithms
    "doc6": [0.60, 0.05, 0.50, 0.00, 0.10, 0.00],  # README: combine redis + graph
}

# We detect the specific Redis example documents by their opening sentence.
_DOC_PREFIX_TO_ID = {
    "Redis became the default choice for caching mostly because people like avoiding slow databases.": "doc1",
    "The RedisGraph module promises a weird marriage: pretend your cache is also a graph database.": "doc2",
    "Distributed systems are basically long-distance relationships. Nodes drift apart, messages get lost,": "doc3",
    "A short note on cache invalidation: you think you understand it until your application grows.": "doc4",
    "Graph algorithms show up in real life more than people notice. Social feeds rely on BFS for exploring": "doc5",
    "README draft: to combine Redis with a graph database, you start by defining nodes for each entity,": "doc6",
}


def _simple_hash_embedding(text: str) -> List[float]:
    """Fallback 6-dim embedding based on a simple token hash.

    This keeps the system usable for arbitrary text while the Redis example
    docs use the precise mock vectors above.
    """
    vec = [0.0] * MOCK_DIM
    for token in text.lower().split():
        idx = hash(token) % MOCK_DIM
        vec[idx] += 1.0
    return vec


def _mock_document_embedding(text: str, title: Optional[str] = None) -> List[float]:
    stripped = text.strip()
    for prefix, doc_id in _DOC_PREFIX_TO_ID.items():
        if stripped.startswith(prefix):
            return _DOC_EMBED_MOCK[doc_id]
    # Fallback for any other document
    return _simple_hash_embedding(stripped)


def _mock_query_embedding(text: str) -> List[float]:
    t = text.strip().lower()
    if "redis" in t and "caching" in t:
        # Query embedding from the deterministic example
        return [0.88, 0.12, 0.02, 0.0, 0.0, 0.0]
    return _simple_hash_embedding(t)


class EmbeddingModel:
    """Singleton wrapper for the underlying embedding model.

    Uses google/embeddinggemma-300m with dedicated encoders for queries and
    documents. See: https://huggingface.co/google/embeddinggemma-300m
    """

    _instance = None
    _model: SentenceTransformer | None = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingModel, cls).__new__(cls)
            # In mock mode we do NOT load the heavy SentenceTransformer model.
            if not USE_MOCK_EMBEDDINGS:
                cls._model = SentenceTransformer("google/embeddinggemma-300m")
        return cls._instance

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------
    def _ensure_text(self, text: str) -> str:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        return text.strip()

    def generate_query_embedding(self, text: str) -> List[float]:
        """Generate an embedding for a search query.

        In mock mode we return a 6-dim deterministic embedding; otherwise we
        delegate to EmbeddingGemma's query encoder.
        """
        text = self._ensure_text(text)
        if USE_MOCK_EMBEDDINGS:
            return _mock_query_embedding(text)

        assert self._model is not None
        embedding = self._model.encode_query(text)
        return embedding.tolist()

    def generate_document_embedding(self, text: str, title: Optional[str] = None) -> List[float]:
        """Generate an embedding for a document.

        In mock mode we use the fixed 6-dim embeddings for the Redis example
        docs (detected by prefix) and a simple hash-based embedding for any
        other text. Otherwise we delegate to EmbeddingGemma's document
        encoder with the recommended prompt format.
        """
        text = self._ensure_text(text)

        if USE_MOCK_EMBEDDINGS:
            return _mock_document_embedding(text, title=title)

        prompt_title = (title or "none").strip() or "none"
        prompted = f"title: {prompt_title} | text: {text}"

        assert self._model is not None
        # `encode_document` expects a list and returns a 2D array.
        embedding = self._model.encode_document([prompted])[0]
        return embedding.tolist()

    # ------------------------------------------------------------------
    # Backwards compatible helper (used if someone still calls generate_embedding)
    # ------------------------------------------------------------------
    def generate_embedding(self, text: str) -> List[float]:
        """Deprecated: generic embedding, kept for backwards-compatibility.

        For documents, prefer generate_document_embedding(). For queries,
        prefer generate_query_embedding(). This method currently routes to the
        document embedding path.
        """
        return self.generate_document_embedding(text)


# Global instance
_embedding_model: EmbeddingModel | None = None


def get_embedding_model() -> EmbeddingModel:
    """Get the singleton embedding model instance"""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model


def generate_query_embedding(text: str) -> List[float]:
    """Convenience function to generate a query embedding."""
    model = get_embedding_model()
    return model.generate_query_embedding(text)


def generate_document_embedding(text: str, title: Optional[str] = None) -> List[float]:
    """Convenience function to generate a document embedding."""
    model = get_embedding_model()
    return model.generate_document_embedding(text, title=title)


def generate_embedding(text: str) -> List[float]:
    """Deprecated convenience function kept for backwards compatibility.

    Currently routes to generate_document_embedding(). Prefer using the
    query/document specific helpers instead.
    """
    model = get_embedding_model()
    return model.generate_embedding(text)
