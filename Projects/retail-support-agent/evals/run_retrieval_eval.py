"""Compare retrieval approaches on the labelled query set.

Two things are measured, because they are two different jobs:

1. **Ranking quality on answerable queries** — Recall@k, MRR@10, nDCG@10.
   Does the right evidence come back, and does it come back near the top?

2. **Abstention on unanswerable queries** — the six negatives. A retriever
   always returns its best k chunks, so "nothing relevant" has to be a decision
   made from the scores. Scores are on different scales per approach, so the
   comparison is a *separation* measure: how cleanly does the top-1 score split
   answerable from unanswerable? That is reported as the best achievable
   threshold accuracy, together with the threshold itself, which is then what
   the agent uses as its no-evidence guard.

Run: `make eval-retrieval`
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsa.config import PROJECT_ROOT, get_settings  # noqa: E402
from rsa.retrieval.base import Hit  # noqa: E402
from rsa.retrieval.retrievers import REGISTRY, timed_search  # noqa: E402

QS_PATH = Path(__file__).resolve().parent / "retrieval_qs.yaml"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
K_VALUES = (1, 3, 5, 10)
MAX_K = 10


@dataclass
class Labelled:
    id: str
    query: str
    difficulty: str
    relevant: list[dict[str, str]] = field(default_factory=list)

    @property
    def is_negative(self) -> bool:
        return not self.relevant

    def matches(self, hit: Hit) -> bool:
        for rule in self.relevant:
            if rule.get("source_id") and rule["source_id"] != hit.source_id:
                continue
            needle = (rule.get("heading_contains") or "").lower()
            if needle and needle not in (hit.heading or "").lower():
                continue
            return True
        return False


def load_queries(path: Path = QS_PATH) -> tuple[list[Labelled], dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    qs = [
        Labelled(
            id=q["id"], query=q["query"], difficulty=q.get("difficulty", "unknown"),
            relevant=q.get("relevant") or [],
        )
        for q in data["queries"]
    ]
    return qs, data.get("meta", {})


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def recall_at_k(flags: Sequence[bool], k: int) -> float:
    """Did at least one relevant chunk appear in the top k?

    This is hit-rate (recall@k with a one-relevant-document assumption). For
    this corpus the question is "did the agent get usable evidence", not "did
    it get every passage", so hit-rate is the honest framing and is labelled as
    such rather than dressed up as full recall.
    """
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: Sequence[bool]) -> float:
    for i, ok in enumerate(flags, start=1):
        if ok:
            return 1.0 / i
    return 0.0


def ndcg_at_k(flags: Sequence[bool], k: int) -> float:
    dcg = sum((1.0 / math.log2(i + 1)) for i, ok in enumerate(flags[:k], start=1) if ok)
    n_rel = min(sum(flags), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel + 1))
    return dcg / idcg if idcg else 0.0


def best_threshold(pos: list[float], neg: list[float]) -> tuple[float, float, float, float]:
    """Best top-1-score threshold separating answerable from unanswerable.

    Returns (threshold, accuracy, true-positive rate, true-negative rate).
    """
    if not pos or not neg:
        return (0.0, 0.0, 0.0, 0.0)
    candidates = sorted(set(pos + neg))
    best = (candidates[0], 0.0, 0.0, 0.0)
    for t in candidates:
        tp = sum(1 for s in pos if s >= t)
        tn = sum(1 for s in neg if s < t)
        acc = (tp + tn) / (len(pos) + len(neg))
        if acc > best[1]:
            best = (t, acc, tp / len(pos), tn / len(neg))
    return best


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def evaluate(name: str, queries: list[Labelled]) -> dict[str, Any]:
    retriever = REGISTRY[name]()
    per_query: list[dict[str, Any]] = []
    latencies: list[float] = []
    pos_top1: list[float] = []
    neg_top1: list[float] = []

    # Warm the model so the first query does not carry load time into the mean.
    try:
        retriever.search("warm up the index", 3)
    except Exception:
        pass

    for q in queries:
        hits, ms = timed_search(retriever, q.query, MAX_K)
        latencies.append(ms)
        flags = [q.matches(h) for h in hits]
        top1 = hits[0].score if hits else float("-inf")
        (neg_top1 if q.is_negative else pos_top1).append(top1)

        row: dict[str, Any] = {
            "id": q.id,
            "difficulty": q.difficulty,
            "query": q.query,
            "latency_ms": round(ms, 1),
            "top1_score": None if top1 == float("-inf") else round(top1, 4),
            "top1_citation": hits[0].citation if hits else None,
            "n_hits": len(hits),
        }
        if not q.is_negative:
            row.update(
                {
                    "hit@1": recall_at_k(flags, 1),
                    "hit@3": recall_at_k(flags, 3),
                    "hit@5": recall_at_k(flags, 5),
                    "hit@10": recall_at_k(flags, 10),
                    "mrr@10": round(reciprocal_rank(flags), 4),
                    "ndcg@10": round(ndcg_at_k(flags, 10), 4),
                    "first_relevant_rank": next(
                        (i for i, ok in enumerate(flags, 1) if ok), None),
                }
            )
        per_query.append(row)

    answerable = [r for r in per_query if r["difficulty"] != "negative"]

    def mean(key: str) -> float:
        vals = [r[key] for r in answerable if r.get(key) is not None]
        return round(statistics.fmean(vals), 4) if vals else 0.0

    thr, acc, tpr, tnr = best_threshold(pos_top1, neg_top1)
    by_difficulty: dict[str, Any] = {}
    for d in sorted({r["difficulty"] for r in answerable}):
        subset = [r for r in answerable if r["difficulty"] == d]
        by_difficulty[d] = {
            "n": len(subset),
            "hit@3": round(statistics.fmean(r["hit@3"] for r in subset), 3),
            "mrr@10": round(statistics.fmean(r["mrr@10"] for r in subset), 3),
        }

    return {
        "retriever": name,
        "n_answerable": len(answerable),
        "n_negative": len(per_query) - len(answerable),
        "hit@1": mean("hit@1"),
        "hit@3": mean("hit@3"),
        "hit@5": mean("hit@5"),
        "hit@10": mean("hit@10"),
        "mrr@10": mean("mrr@10"),
        "ndcg@10": mean("ndcg@10"),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1),
            "median": round(statistics.median(latencies), 1),
            "p95": round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 1),
            "max": round(max(latencies), 1),
        },
        "abstention": {
            "threshold": round(thr, 4),
            "accuracy": round(acc, 3),
            "answerable_kept": round(tpr, 3),
            "negatives_rejected": round(tnr, 3),
            "mean_top1_answerable": round(statistics.fmean(pos_top1), 4) if pos_top1 else None,
            "mean_top1_negative": round(statistics.fmean(neg_top1), 4) if neg_top1 else None,
        },
        "by_difficulty": by_difficulty,
        "per_query": per_query,
    }


def render_markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    s = get_settings()
    lines = [
        "# Retrieval comparison",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Embedding model: `{s.embed_model}`  ·  Reranker: `{s.rerank_model}`",
        f"- Query set: {results[0]['n_answerable']} answerable + "
        f"{results[0]['n_negative']} negative",
        "",
        "## Ranking quality (answerable queries)",
        "",
        "| Approach | hit@1 | hit@3 | hit@5 | MRR@10 | nDCG@10 | mean ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['retriever']}` | {r['hit@1']:.3f} | {r['hit@3']:.3f} | "
            f"{r['hit@5']:.3f} | {r['mrr@10']:.3f} | {r['ndcg@10']:.3f} | "
            f"{r['latency_ms']['mean']:.0f} | {r['latency_ms']['p95']:.0f} |"
        )

    lines += [
        "",
        "## Knowing when to abstain (negative queries)",
        "",
        "Best achievable top-1 score threshold separating answerable from "
        "unanswerable queries. The agent uses this threshold as its "
        "no-evidence guard.",
        "",
        "| Approach | threshold | accuracy | answerable kept | negatives rejected | "
        "mean top1 (answerable) | mean top1 (negative) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        a = r["abstention"]
        lines.append(
            f"| `{r['retriever']}` | {a['threshold']} | {a['accuracy']:.3f} | "
            f"{a['answerable_kept']:.3f} | {a['negatives_rejected']:.3f} | "
            f"{a['mean_top1_answerable']} | {a['mean_top1_negative']} |"
        )

    lines += ["", "## By query difficulty (hit@3)", "",
              "| Approach | " + " | ".join(sorted(results[0]["by_difficulty"])) + " |",
              "|---" * (len(results[0]["by_difficulty"]) + 1) + "|"]
    for r in results:
        cells = [f"{r['by_difficulty'][d]['hit@3']:.2f}"
                 for d in sorted(r["by_difficulty"])]
        lines.append(f"| `{r['retriever']}` | " + " | ".join(cells) + " |")

    lines += ["", "## Per-query first relevant rank", "",
              "`-` means no relevant chunk appeared in the top 10.", "",
              "| Query | " + " | ".join(f"`{r['retriever']}`" for r in results) + " |",
              "|---" * (len(results) + 1) + "|"]
    answerable_ids = [r["id"] for r in results[0]["per_query"]
                      if r["difficulty"] != "negative"]
    index = {r["retriever"]: {q["id"]: q for q in r["per_query"]} for r in results}
    for qid in answerable_ids:
        label = index[results[0]["retriever"]][qid]["query"][:58]
        cells = []
        for r in results:
            rank = index[r["retriever"]][qid].get("first_relevant_rank")
            cells.append(str(rank) if rank else "—")
        lines.append(f"| {qid} {label} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    only = [a for a in argv if not a.startswith("-")]
    names = only or list(REGISTRY)

    queries, meta = load_queries()
    print(f"Evaluating {len(names)} approaches on {len(queries)} labelled queries "
          f"({sum(q.is_negative for q in queries)} negative)\n")

    results = []
    for name in names:
        t0 = time.perf_counter()
        print(f"  running {name} ...", end="", flush=True)
        res = evaluate(name, queries)
        results.append(res)
        print(f" done in {time.perf_counter() - t0:.1f}s  "
              f"(hit@3={res['hit@3']:.3f}, mrr={res['mrr@10']:.3f}, "
              f"{res['latency_ms']['mean']:.0f} ms/query)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval_comparison.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    md = render_markdown(results, meta)
    (RESULTS_DIR / "retrieval_comparison.md").write_text(md, encoding="utf-8")

    print("\n" + md.split("## Knowing when to abstain")[0])
    print(f"Full report -> {RESULTS_DIR / 'retrieval_comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
