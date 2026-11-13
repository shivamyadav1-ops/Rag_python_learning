"""Four retrieval approaches, compared head to head in `evals/run_retrieval_eval.py`.

* `BM25Retriever`   — SQLite FTS5 BM25. Exact terms, numbers and section
                      references ("§ 435.2", "15%", "RMA") are its strength;
                      it fails on vocabulary mismatch.
* `DenseRetriever`  — BGE-small cosine similarity. Handles paraphrase
                      ("can I send it back" → "returns policy"); it blurs exact
                      figures and rare identifiers.
* `HybridRetriever` — Reciprocal Rank Fusion over both. RRF is used instead of
                      score interpolation because BM25 scores and cosine scores
                      live on different, unnormalised scales, and tuning a
                      weight between them would overfit to this corpus. RRF
                      only needs the rank ordering.
* `RerankRetriever` — Hybrid candidates re-scored by a cross-encoder, which
                      reads query and passage together instead of comparing two
                      independent vectors. Most accurate, slowest.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rsa.config import get_settings
from rsa.ingest import store
from rsa.retrieval.base import Hit

_FTS_SAFE = re.compile(r"[^\w\s]")
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "i", "my", "me", "we", "you", "your", "it", "this", "that", "to", "of", "for",
    "and", "or", "if", "in", "on", "at", "be", "been", "have", "has", "had", "how",
    "what", "when", "where", "which", "who", "will", "would", "should", "about",
}


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR-query.

    FTS5 treats punctuation as syntax, so a raw question mark or a hyphen raises
    `sqlite3.OperationalError`. Terms are quoted and OR-ed; stopwords are dropped
    so a long question does not dilute the match.
    """
    cleaned = _FTS_SAFE.sub(" ", query.lower())
    terms = [t for t in cleaned.split() if len(t) > 1 and t not in _STOP]
    if not terms:
        terms = [t for t in cleaned.split() if t]
    if not terms:
        return '""'
    return " OR ".join(f'"{t}"' for t in terms)


class _Base:
    def __init__(self, db_path: Path | None = None) -> None:
        s = get_settings()
        self.db_path = db_path or s.db_path
        self.settings = s

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _hit(row: sqlite3.Row, score: float, rank: int, **components: float) -> Hit:
        return Hit(
            chunk_id=row["chunk_id"],
            score=score,
            rank=rank,
            text=row["text"],
            doc_title=row["doc_title"],
            heading=row["heading"],
            locator=row["locator"],
            source_id=row["source_id"],
            authority=row["authority"] if "authority" in row.keys() else "",
            synthetic=bool(row["synthetic"]) if "synthetic" in row.keys() else False,
            fmt=row["fmt"] if "fmt" in row.keys() else "",
            components=dict(components),
        )


# ---------------------------------------------------------------------------
# A. Lexical
# ---------------------------------------------------------------------------

class BM25Retriever(_Base):
    name = "bm25"

    def search(self, query: str, k: int = 5, **_: Any) -> list[Hit]:
        match = _fts_query(query)
        sql = """
            SELECT c.*, s.authority, s.synthetic, s.fmt,
                   bm25(chunks_fts, 2.0, 1.0, 0.5) AS raw
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            JOIN sources s ON s.source_id = c.source_id
            WHERE chunks_fts MATCH ? AND s.status = 'active'
            ORDER BY raw
            LIMIT ?
        """
        with self._conn() as conn:
            try:
                rows = conn.execute(sql, (match, k)).fetchall()
            except sqlite3.OperationalError:
                return []
        # FTS5 bm25() returns a negative number; lower is better. Flip the sign
        # so every retriever in this module agrees that higher means better.
        return [self._hit(r, -float(r["raw"]), i + 1, bm25=-float(r["raw"]))
                for i, r in enumerate(rows)]


# ---------------------------------------------------------------------------
# B. Dense
# ---------------------------------------------------------------------------

class DenseRetriever(_Base):
    name = "dense"

    def __init__(self, db_path: Path | None = None) -> None:
        super().__init__(db_path)
        self._ids: list[str] | None = None
        self._matrix: np.ndarray | None = None
        self._rows: dict[str, sqlite3.Row] | None = None
        self._embedder = None

    def _load(self) -> None:
        if self._matrix is not None:
            return
        s = self.settings
        if not (s.embeddings_path.exists() and s.embedding_ids_path.exists()):
            raise FileNotFoundError(
                f"no embedding index at {s.embeddings_path}; run `make ingest` first")
        self._ids = json.loads(s.embedding_ids_path.read_text())
        self._matrix = np.load(s.embeddings_path)
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT c.*, s.authority, s.synthetic, s.fmt FROM chunks c "
                "JOIN sources s USING(source_id) WHERE s.status='active'"
            ).fetchall()
        self._rows = {r["chunk_id"]: r for r in rows}
        from rsa.retrieval.embedder import get_embedder

        self._embedder = get_embedder()

    def search(self, query: str, k: int = 5, **_: Any) -> list[Hit]:
        self._load()
        assert self._matrix is not None and self._ids is not None and self._rows is not None
        qv = self._embedder.encode([query], is_query=True)[0]
        scores = self._matrix @ qv
        top = np.argsort(-scores)[: k * 3]
        hits: list[Hit] = []
        for idx in top:
            cid = self._ids[int(idx)]
            row = self._rows.get(cid)
            if row is None:  # chunk tombstoned since the matrix was written
                continue
            hits.append(self._hit(row, float(scores[int(idx)]), len(hits) + 1,
                                  cosine=float(scores[int(idx)])))
            if len(hits) >= k:
                break
        return hits


# ---------------------------------------------------------------------------
# C. Hybrid — Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def rrf_fuse(
    rankings: dict[str, Sequence[Hit]], *, k_const: int = 60, limit: int = 10
) -> list[Hit]:
    """RRF: score(d) = Σ 1 / (k + rank_i(d)).

    `k_const` damps the contribution of top ranks so a single retriever cannot
    dominate the fusion on its first result alone. 60 is the value from the
    original Cormack et al. paper and is left unturned deliberately — tuning it
    on an evaluation set this small would be fitting noise.
    """
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    parts: dict[str, dict[str, float]] = {}
    for system, hits in rankings.items():
        for rank, h in enumerate(hits, start=1):
            contribution = 1.0 / (k_const + rank)
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + contribution
            parts.setdefault(h.chunk_id, {})[f"{system}_rank"] = float(rank)
            if h.chunk_id not in best:
                best[h.chunk_id] = h
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])[:limit]
    out: list[Hit] = []
    for rank, (cid, score) in enumerate(ordered, start=1):
        h = best[cid]
        out.append(
            Hit(
                chunk_id=h.chunk_id, score=score, rank=rank, text=h.text,
                doc_title=h.doc_title, heading=h.heading, locator=h.locator,
                source_id=h.source_id, authority=h.authority, synthetic=h.synthetic,
                fmt=h.fmt, components={**parts.get(cid, {}), "rrf": score},
            )
        )
    return out


class HybridRetriever(_Base):
    name = "hybrid_rrf"

    def __init__(self, db_path: Path | None = None) -> None:
        super().__init__(db_path)
        self.bm25 = BM25Retriever(db_path)
        self.dense = DenseRetriever(db_path)

    def search(self, query: str, k: int = 5, *, candidate_k: int | None = None,
               **_: Any) -> list[Hit]:
        ck = candidate_k or self.settings.candidate_k
        return rrf_fuse(
            {"bm25": self.bm25.search(query, ck), "dense": self.dense.search(query, ck)},
            k_const=self.settings.rrf_k,
            limit=k,
        )


# ---------------------------------------------------------------------------
# D. Hybrid + cross-encoder rerank
# ---------------------------------------------------------------------------

class RerankRetriever(_Base):
    name = "hybrid_rerank"

    def __init__(self, db_path: Path | None = None, model: str | None = None) -> None:
        super().__init__(db_path)
        self.hybrid = HybridRetriever(db_path)
        self.model_name = model or self.settings.rerank_model
        self._reranker = None
        self.available = True

    def _load(self):
        if self._reranker is None and self.available:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._reranker = TextCrossEncoder(model_name=self.model_name)
            except Exception:
                # No weights available: degrade to the hybrid ordering rather
                # than fail the whole retrieval path.
                self.available = False
        return self._reranker

    def search(self, query: str, k: int = 5, *, candidate_k: int | None = None,
               **_: Any) -> list[Hit]:
        ck = candidate_k or self.settings.candidate_k
        candidates = self.hybrid.search(query, ck, candidate_k=ck)
        if not candidates:
            return []
        reranker = self._load()
        if reranker is None:
            return candidates[:k]
        passages = [f"{h.doc_title} — {h.heading}\n{h.text}" for h in candidates]
        scores = list(reranker.rerank(query, passages))
        order = np.argsort(-np.array(scores))[:k]
        out: list[Hit] = []
        for rank, idx in enumerate(order, start=1):
            h = candidates[int(idx)]
            out.append(
                Hit(
                    chunk_id=h.chunk_id, score=float(scores[int(idx)]), rank=rank,
                    text=h.text, doc_title=h.doc_title, heading=h.heading,
                    locator=h.locator, source_id=h.source_id, authority=h.authority,
                    synthetic=h.synthetic, fmt=h.fmt,
                    components={**h.components, "cross_encoder": float(scores[int(idx)]),
                                "hybrid_rank": float(h.rank)},
                )
            )
        return out


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY: dict[str, type] = {
    "bm25": BM25Retriever,
    "dense": DenseRetriever,
    "hybrid_rrf": HybridRetriever,
    "hybrid_rerank": RerankRetriever,
}

_instances: dict[str, Any] = {}


def get_retriever(name: str = "hybrid_rerank"):
    if name not in REGISTRY:
        raise KeyError(f"unknown retriever {name!r}; have {sorted(REGISTRY)}")
    if name not in _instances:
        _instances[name] = REGISTRY[name]()
    return _instances[name]


def timed_search(retriever, query: str, k: int) -> tuple[list[Hit], float]:
    t0 = time.perf_counter()
    hits = retriever.search(query, k)
    return hits, (time.perf_counter() - t0) * 1000
