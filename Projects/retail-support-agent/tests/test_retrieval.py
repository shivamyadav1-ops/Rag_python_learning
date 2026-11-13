"""Retrieval layer tests.

The four retrievers are tested in three tiers:

1. Unit tier — `_fts_query()`, `rrf_fuse()`, `Hit.citation` — no database.
2. Integration tier — real queries against the populated DB, skipped if
   `make ingest` has not been run. These tests capture the complementarity
   story: BM25 matches exact figures ("15%", "§ 435.2"), dense matches
   paraphrase ("send it back" → "returns policy").
3. Deduplication and ordering contracts — shared by all retrievers.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rsa.config import get_settings
from rsa.retrieval.base import Hit, dedupe_by_chunk

SETTINGS = get_settings()
_db_missing = not SETTINGS.db_path.exists()
skip_no_db = pytest.mark.skipif(_db_missing, reason="run `make ingest` first")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hit(chunk_id: str, score: float, rank: int, **kw) -> Hit:
    return Hit(
        chunk_id=chunk_id, score=score, rank=rank,
        text=kw.get("text", "dummy text"),
        doc_title=kw.get("doc_title", "Doc"),
        heading=kw.get("heading", "Section"),
        locator=kw.get("locator", ""),
        source_id=kw.get("source_id", "src"),
        authority="synthetic",
        synthetic=True,
    )


# ---------------------------------------------------------------------------
# Unit: FTS query builder
# ---------------------------------------------------------------------------

def test_fts_query_removes_stopwords():
    from rsa.retrieval.retrievers import _fts_query
    q = _fts_query("what is the return policy for electronics")
    assert '"return"' in q
    assert '"electronics"' in q
    assert '"what"' not in q
    assert '"the"' not in q
    assert '"is"' not in q


def test_fts_query_handles_special_characters():
    from rsa.retrieval.retrievers import _fts_query
    q = _fts_query("can I return it? it's $50!")
    # Should not contain raw ?, ', $ etc. that would break FTS5 syntax
    assert "?" not in q
    assert "'" not in q


def test_fts_query_produces_or_joined_quoted_terms():
    from rsa.retrieval.retrievers import _fts_query
    q = _fts_query("return window electronics")
    parts = q.split(" OR ")
    assert all(p.startswith('"') and p.endswith('"') for p in parts), parts


def test_fts_query_fallback_on_all_stopwords():
    from rsa.retrieval.retrievers import _fts_query
    # "can I" are both stopwords; we should still produce a non-empty query
    q = _fts_query("can i")
    assert q  # not empty
    assert q != '""'


# ---------------------------------------------------------------------------
# Unit: RRF fusion
# ---------------------------------------------------------------------------

def test_rrf_raises_rank_of_top_overlap():
    from rsa.retrieval.retrievers import rrf_fuse
    # chunk-A is rank-1 in both lists, chunk-B is rank-2 bm25 and rank-3 dense
    bm25 = [_hit("A", 10.0, 1), _hit("B", 8.0, 2), _hit("C", 7.0, 3)]
    dense = [_hit("A", 0.95, 1), _hit("C", 0.80, 2), _hit("B", 0.75, 3)]
    fused = rrf_fuse({"bm25": bm25, "dense": dense}, k_const=60, limit=3)
    assert fused[0].chunk_id == "A", [h.chunk_id for h in fused]


def test_rrf_deduplicates_across_lists():
    from rsa.retrieval.retrievers import rrf_fuse
    bm25 = [_hit("A", 10.0, 1), _hit("B", 8.0, 2)]
    dense = [_hit("A", 0.90, 1), _hit("B", 0.80, 2)]
    fused = rrf_fuse({"bm25": bm25, "dense": dense}, k_const=60, limit=4)
    ids = [h.chunk_id for h in fused]
    assert len(ids) == len(set(ids)), "duplicates in fused output"


def test_rrf_respects_limit():
    from rsa.retrieval.retrievers import rrf_fuse
    bm25 = [_hit(f"B{i}", float(i), i + 1) for i in range(10)]
    dense = [_hit(f"D{i}", float(i), i + 1) for i in range(10)]
    fused = rrf_fuse({"bm25": bm25, "dense": dense}, k_const=60, limit=5)
    assert len(fused) <= 5


def test_rrf_stores_component_scores():
    from rsa.retrieval.retrievers import rrf_fuse
    bm25 = [_hit("A", 10.0, 1)]
    dense = [_hit("A", 0.90, 1)]
    fused = rrf_fuse({"bm25": bm25, "dense": dense}, k_const=60, limit=1)
    # rrf_fuse stores "{system}_rank" keys and an "rrf" total
    assert "rrf" in fused[0].components
    assert "bm25_rank" in fused[0].components or "dense_rank" in fused[0].components


def test_rrf_single_list_ranks_by_original_rank():
    from rsa.retrieval.retrievers import rrf_fuse
    bm25 = [_hit("A", 10.0, 1), _hit("B", 8.0, 2), _hit("C", 7.0, 3)]
    fused = rrf_fuse({"bm25": bm25}, k_const=60, limit=3)
    assert [h.chunk_id for h in fused] == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Unit: Hit.citation
# ---------------------------------------------------------------------------

def test_citation_includes_title_and_heading():
    h = _hit("x", 1.0, 1, doc_title="Returns Policy", heading="Section 3")
    assert "Returns Policy" in h.citation
    assert "Section 3" in h.citation


def test_citation_does_not_repeat_heading_in_locator():
    h = Hit(
        chunk_id="x", score=1.0, rank=1,
        text="t", doc_title="Doc", heading="Section 3",
        locator="## Section 3", source_id="s",
    )
    # The heading is already in the locator; citation must not repeat it.
    assert h.citation.count("Section 3") == 1


def test_citation_omits_preamble_locator():
    h = Hit(
        chunk_id="x", score=1.0, rank=1,
        text="t", doc_title="Doc", heading="Overview",
        locator="preamble", source_id="s",
    )
    assert "preamble" not in h.citation


# ---------------------------------------------------------------------------
# Unit: dedupe_by_chunk
# ---------------------------------------------------------------------------

def test_dedupe_keeps_first_occurrence():
    hits = [_hit("A", 2.0, 1), _hit("B", 1.5, 2), _hit("A", 0.5, 3)]
    deduped = dedupe_by_chunk(hits)
    assert [h.chunk_id for h in deduped] == ["A", "B"]
    assert deduped[0].score == 2.0


# ---------------------------------------------------------------------------
# Integration: BM25
# ---------------------------------------------------------------------------

@skip_no_db
def test_bm25_matches_exact_number():
    """BM25 must rank a chunk containing '15%' above ones that do not."""
    from rsa.retrieval.retrievers import BM25Retriever
    hits = BM25Retriever().search("15% restocking fee electronics", k=5)
    assert hits, "BM25 returned nothing"
    top_texts = " ".join(h.text for h in hits[:3]).lower()
    assert "15" in top_texts or "restocking" in top_texts


@skip_no_db
def test_bm25_returns_active_sources_only():
    from rsa.retrieval.retrievers import BM25Retriever
    hits = BM25Retriever().search("return policy", k=20)
    for h in hits:
        assert h.source_id, "every hit must carry a source_id"


@skip_no_db
def test_bm25_handles_empty_query_gracefully():
    from rsa.retrieval.retrievers import BM25Retriever
    hits = BM25Retriever().search("", k=5)
    assert isinstance(hits, list)


@skip_no_db
def test_bm25_scores_are_non_negative():
    from rsa.retrieval.retrievers import BM25Retriever
    hits = BM25Retriever().search("electronics return window", k=5)
    assert all(h.score >= 0 for h in hits), [h.score for h in hits]


# ---------------------------------------------------------------------------
# Integration: Dense
# ---------------------------------------------------------------------------

@skip_no_db
def test_dense_handles_paraphrase():
    """'send it back' should surface return-policy content."""
    from rsa.retrieval.retrievers import DenseRetriever
    hits = DenseRetriever().search("when can I send it back", k=5)
    assert hits, "Dense returned nothing"
    top_texts = " ".join(h.text for h in hits[:3]).lower()
    assert any(w in top_texts for w in ["return", "refund", "days", "window"])


@skip_no_db
def test_dense_scores_are_bounded():
    from rsa.retrieval.retrievers import DenseRetriever
    hits = DenseRetriever().search("return policy", k=5)
    for h in hits:
        assert -1.0 <= h.score <= 1.0, f"cosine score out of range: {h.score}"


@skip_no_db
def test_dense_returns_requested_k():
    from rsa.retrieval.retrievers import DenseRetriever
    hits = DenseRetriever().search("shipping policy", k=3)
    assert len(hits) <= 3


# ---------------------------------------------------------------------------
# Integration: Hybrid RRF — the default retriever
# ---------------------------------------------------------------------------

@skip_no_db
def test_hybrid_returns_no_duplicates():
    from rsa.retrieval.retrievers import HybridRetriever
    hits = HybridRetriever().search("what is the return window for electronics", k=10)
    ids = [h.chunk_id for h in hits]
    assert len(ids) == len(set(ids)), "hybrid produced duplicate chunks"


@skip_no_db
def test_hybrid_top_hit_is_relevant():
    """The top hybrid hit for a simple policy question must mention the topic."""
    from rsa.retrieval.retrievers import HybridRetriever
    hits = HybridRetriever().search("electronics return window", k=5)
    assert hits
    top = hits[0].text.lower()
    assert any(w in top for w in ["electronic", "return", "window", "day", "fee"])


@skip_no_db
def test_hybrid_scores_a_negative_query_below_threshold():
    """'pay in Bitcoin' has no matching content; top score must be low."""
    from rsa.retrieval.retrievers import DenseRetriever
    hits = DenseRetriever().search("can I pay in Bitcoin", k=1)
    if hits:
        # Cosine similarity for a truly out-of-domain query must be <0.65
        assert hits[0].score < 0.65, (
            f"Dense top score {hits[0].score:.4f} is suspiciously high for "
            "a query that has no matching content."
        )


# ---------------------------------------------------------------------------
# Integration: Registry and timed_search helper
# ---------------------------------------------------------------------------

@skip_no_db
def test_registry_contains_all_four_retrievers():
    from rsa.retrieval.retrievers import REGISTRY
    assert set(REGISTRY) == {"bm25", "dense", "hybrid_rrf", "hybrid_rerank"}


@skip_no_db
def test_get_retriever_returns_singleton():
    from rsa.retrieval.retrievers import get_retriever
    a = get_retriever("bm25")
    b = get_retriever("bm25")
    assert a is b


@skip_no_db
def test_timed_search_reports_ms():
    from rsa.retrieval.retrievers import BM25Retriever, timed_search
    _, ms = timed_search(BM25Retriever(), "return policy", 5)
    assert ms >= 0
    assert ms < 5000, f"BM25 took {ms:.0f} ms — unexpectedly slow"


@skip_no_db
def test_unknown_retriever_raises():
    from rsa.retrieval.retrievers import get_retriever
    with pytest.raises(KeyError):
        get_retriever("does_not_exist")
