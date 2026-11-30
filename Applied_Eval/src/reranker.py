"""
Cross-encoder reranker.

Retrieval (bi-encoder) fetches `fetch_k` candidates cheaply; the cross-encoder
scores each (query, chunk) pair jointly and we keep the best `top_n`.
"""

from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=2)
def get_reranker(model_name: str = DEFAULT_RERANKER) -> CrossEncoder:
    return CrossEncoder(model_name)


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_n: int,
    model_name: str = DEFAULT_RERANKER,
) -> list[dict[str, Any]]:
    """
    `candidates` are dicts with at least a `content` key. Each returned dict gets
    `rerank_score` and `rerank_rank` added, and keeps its original `retrieval_rank`.
    """
    if not candidates:
        return []
    model = get_reranker(model_name)
    scores = model.predict([(query, c["content"]) for c in candidates])
    scored = [dict(c, rerank_score=float(s)) for c, s in zip(candidates, scores)]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    for i, c in enumerate(scored, start=1):
        c["rerank_rank"] = i
    return scored[:top_n]
