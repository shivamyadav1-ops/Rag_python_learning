"""
Shared retrieval + rerank step, used by the chat UI and by the evaluation runners
so that both measure exactly the same pipeline.
"""

import time
from typing import Any, Optional

from src.reranker import rerank


def doc_to_candidate(doc, distance: float, rank: int) -> dict[str, Any]:
    md = doc.metadata or {}
    return {
        "content": doc.page_content,
        "source": md.get("source", "Unknown"),
        "doc_type": md.get("doc_type", "unknown"),
        "content_type": md.get("content_type", md.get("doc_type", "text")),
        "distance": float(distance),
        "similarity": 1.0 - float(distance),  # collection uses cosine space
        "retrieval_rank": rank,
        "page": md.get("page"),
        "image_url": md.get("image_url") or md.get("cloudinary_url", ""),
        "cloudinary_url": md.get("cloudinary_url") or md.get("image_url", ""),
    }


def retrieve_and_rank(
    vs,
    query: str,
    fetch_k: int,
    top_n: int,
    rerank_enabled: bool,
    rerank_model: str,
    query_vec: Optional[list[float]] = None,
) -> dict[str, Any]:
    """
    Returns {query_vec, candidates, kept, timings{embed_s, retrieval_s, rerank_s}, reranker_error}.
    `candidates` is the full vector-search list; `kept` is what goes to the LLM.
    """
    timings: dict[str, float] = {}
    if query_vec is None:
        t = time.perf_counter()
        query_vec = vs.embeddings.embed_query(query)
        timings["embed_s"] = time.perf_counter() - t

    t = time.perf_counter()
    results = vs.similarity_search_by_vector_with_relevance_scores(query_vec, k=fetch_k)
    timings["retrieval_s"] = time.perf_counter() - t
    candidates = [doc_to_candidate(doc, dist, i) for i, (doc, dist) in enumerate(results, start=1)]

    reranker_error = None
    if rerank_enabled and candidates:
        t = time.perf_counter()
        try:
            kept = rerank(query, candidates, top_n=top_n, model_name=rerank_model)
        except Exception as err:  # model download / load failure
            reranker_error = str(err)
            kept = candidates[:top_n]
        timings["rerank_s"] = time.perf_counter() - t
    else:
        kept = candidates[:top_n]

    return {
        "query_vec": query_vec,
        "candidates": candidates,
        "kept": kept,
        "timings": timings,
        "reranker_error": reranker_error,
    }
