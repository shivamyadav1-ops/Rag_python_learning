"""
Evaluation runners used by the Streamlit "Evaluation" tab.

1. Retrieval eval (free, no LLM calls) over goldens/goldens.json
   - source hit@k / MRR      : is a chunk from the golden's `source` file ranked in the top k?
     (coarse: the corpus has few source files, so read it together with coverage)
   - answer coverage@k       : share of the expected answer's content words that appear in the
                               top-k chunks (a lexical stand-in for contextual recall)
   - top-1 similarity        : cosine similarity of the best chunk (used to calibrate the
                               low-confidence threshold)
   - latency                 : retrieval (+ rerank) time per question

2. LLM-judge eval (costs judge calls) using deepeval metrics with the NVIDIA judge, run on
   the *same* pipeline and settings as the chat.

Results are written to evals/results/*.json so runs can be compared over time.
"""

import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from src.grounding import check_grounding, content_words
from src.rag_engine import retrieve_and_rank

RESULTS_DIR = Path("evals/results")
JUDGE_METRICS = [
    "Faithfulness",
    "Answer Relevancy",
    "Contextual Precision",
    "Contextual Recall",
    "Contextual Relevancy",
    "G-Eval Correctness",
    "G-Eval Completeness",
    "G-Eval Tone & Style",
]


def load_goldens(path: str = "goldens/goldens.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _p95(values: list[float]) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def _save(kind: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def list_results(kind: str) -> list[dict]:
    out = []
    for p in sorted(RESULTS_DIR.glob(f"{kind}_*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data["_file"] = p.name
            out.append(data)
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# 1. Retrieval eval
# ---------------------------------------------------------------------------
def coverage(expected: str, chunks: list[str]) -> float:
    target = content_words(expected)
    if not target:
        return 0.0
    found = set().union(*(content_words(c) for c in chunks)) if chunks else set()
    return len(target & found) / len(target)


def evaluate_retrieval(
    vs,
    goldens: list[dict],
    variants: list[dict],
    ks: tuple[int, ...] = (1, 3, 5),
    progress: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """
    variants: [{"name", "rerank_enabled", "rerank_model", "fetch_k"}]; each keeps max(ks) chunks.
    """
    top_n = max(ks)
    total = len(goldens) * len(variants)
    done = 0
    summary, rows = {}, []

    for variant in variants:
        per_q = []
        for g in goldens:
            t = time.perf_counter()
            res = retrieve_and_rank(
                vs, g["input"], fetch_k=max(variant["fetch_k"], top_n), top_n=top_n,
                rerank_enabled=variant["rerank_enabled"], rerank_model=variant["rerank_model"],
            )
            latency = time.perf_counter() - t
            kept = res["kept"]
            sources = [c["source"] for c in kept]
            first = next((i for i, s in enumerate(sources, start=1) if s == g.get("source")), None)
            row = {
                "variant": variant["name"],
                "question": g["input"],
                "expected_source": g.get("source"),
                "top1_source": sources[0] if sources else None,
                "first_relevant_rank": first,
                "mrr": 1.0 / first if first else 0.0,
                "top1_similarity": kept[0]["similarity"] if kept else None,
                "latency_s": latency,
            }
            for k in ks:
                row[f"hit@{k}"] = 1.0 if first and first <= k else 0.0
                row[f"coverage@{k}"] = coverage(g["expected_output"], [c["content"] for c in kept[:k]])
            per_q.append(row)
            rows.append(row)
            done += 1
            if progress:
                progress(done / total, f"{variant['name']}: {done}/{total}")

        lat = [r["latency_s"] for r in per_q]
        sims = [r["top1_similarity"] for r in per_q if r["top1_similarity"] is not None]
        summary[variant["name"]] = {
            **{f"hit@{k}": statistics.fmean(r[f"hit@{k}"] for r in per_q) for k in ks},
            "mrr": statistics.fmean(r["mrr"] for r in per_q),
            **{f"coverage@{k}": statistics.fmean(r[f"coverage@{k}"] for r in per_q) for k in ks},
            "top1_similarity_mean": statistics.fmean(sims) if sims else None,
            "top1_similarity_min": min(sims) if sims else None,
            "latency_mean_s": statistics.fmean(lat),
            "latency_p95_s": _p95(lat),
        }

    payload = {
        "kind": "retrieval",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_questions": len(goldens),
        "ks": list(ks),
        "variants": variants,
        "summary": summary,
        "rows": rows,
    }
    payload["file"] = str(_save("retrieval", payload))
    return payload


# ---------------------------------------------------------------------------
# 2. LLM-judge eval
# ---------------------------------------------------------------------------
def _build_metrics(names: list[str], threshold: float, judge) -> dict[str, Any]:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )
    from evals.geval_metrics import get_geval_metrics

    common = dict(threshold=threshold, model=judge, include_reason=True, async_mode=False)
    factories = {
        "Faithfulness": lambda: FaithfulnessMetric(**common),
        "Answer Relevancy": lambda: AnswerRelevancyMetric(**common),
        "Contextual Precision": lambda: ContextualPrecisionMetric(**common),
        "Contextual Recall": lambda: ContextualRecallMetric(**common),
        "Contextual Relevancy": lambda: ContextualRelevancyMetric(**common),
    }
    metrics = {n: factories[n]() for n in names if n in factories}
    geval_wanted = [n for n in names if n.startswith("G-Eval")]
    if geval_wanted:
        correctness, completeness, tone = get_geval_metrics(threshold=threshold, judge=judge)
        for m in (correctness, completeness, tone):
            m.verbose_mode = False
        mapping = {"G-Eval Correctness": correctness, "G-Eval Completeness": completeness,
                   "G-Eval Tone & Style": tone}
        metrics.update({n: mapping[n] for n in geval_wanted})
    return metrics


def evaluate_with_judge(
    vs,
    goldens: list[dict],
    settings: dict,
    metric_names: list[str],
    threshold: float = 0.5,
    progress: Optional[Callable[[float, str], None]] = None,
) -> dict:
    from deepeval.test_case import LLMTestCase

    from evals.judge import NvidiaJudge
    from src.generator import generate_answer

    judge = NvidiaJudge()
    metrics = _build_metrics(metric_names, threshold, judge)
    steps = len(goldens) * (1 + len(metrics))
    step = 0
    rows = []

    for g in goldens:
        res = retrieve_and_rank(
            vs, g["input"], fetch_k=settings["fetch_k"], top_n=settings["top_n"],
            rerank_enabled=settings["rerank_enabled"], rerank_model=settings["rerank_model"],
        )
        context = [c["content"] for c in res["kept"]]
        t = time.perf_counter()
        try:
            answer = generate_answer(g["input"], context, model=settings["model"])
        except Exception as err:
            answer = f"Error communicating with LLM API: {err}"
        gen_s = time.perf_counter() - t
        step += 1
        if progress:
            progress(step / steps, f"Generated answer {len(rows) + 1}/{len(goldens)}")

        case = LLMTestCase(input=g["input"], actual_output=answer,
                           expected_output=g["expected_output"], retrieval_context=context)
        grounding = check_grounding(answer, context, embed_fn=vs.embeddings.embed_documents).as_dict()
        row = {"question": g["input"], "answer": answer, "generation_s": gen_s,
               "lexical_grounding": grounding["score"], "scores": {}, "reasons": {}, "passed": {},
               "judge_seconds": {}, "errors": {}}
        for name, metric in metrics.items():
            t = time.perf_counter()
            try:
                metric.measure(case)
                row["scores"][name] = metric.score
                row["reasons"][name] = metric.reason
                row["passed"][name] = bool(metric.is_successful())
            except Exception as err:
                row["scores"][name] = None
                row["errors"][name] = str(err)[:500]
            row["judge_seconds"][name] = time.perf_counter() - t
            step += 1
            if progress:
                progress(step / steps, f"Q{len(rows) + 1}: {name}")
        rows.append(row)

    summary = {}
    for name in metrics:
        vals = [r["scores"][name] for r in rows if r["scores"].get(name) is not None]
        summary[name] = {
            "mean": statistics.fmean(vals) if vals else None,
            "pass_rate": statistics.fmean(1.0 if r["passed"].get(name) else 0.0 for r in rows if name in r["passed"])
            if any(name in r["passed"] for r in rows) else None,
            "n_scored": len(vals),
            "n_errors": sum(1 for r in rows if name in r["errors"]),
        }
    lex = [r["lexical_grounding"] for r in rows if r["lexical_grounding"] is not None]
    summary["Lexical grounding (offline)"] = {"mean": statistics.fmean(lex) if lex else None,
                                             "pass_rate": None, "n_scored": len(lex), "n_errors": 0}

    payload = {
        "kind": "judge",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "judge_model": judge.get_model_name(),
        "threshold": threshold,
        "settings": {k: settings[k] for k in ("model", "fetch_k", "top_n", "rerank_enabled", "rerank_model")},
        "n_questions": len(goldens),
        "summary": summary,
        "rows": rows,
    }
    payload["file"] = str(_save("judge", payload))
    return payload


# ---------------------------------------------------------------------------
# Knowledge-base health
# ---------------------------------------------------------------------------
def knowledge_base_stats(chunks: list, vectorstore_count: int) -> dict:
    lengths = [len(c.page_content) for c in chunks]
    by_source: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for c in chunks:
        md = c.metadata or {}
        by_source[md.get("source", "Unknown")] = by_source.get(md.get("source", "Unknown"), 0) + 1
        ctype = md.get("content_type", md.get("doc_type", "text"))
        by_type[ctype] = by_type.get(ctype, 0) + 1
    with_images = sum(1 for c in chunks if (c.metadata or {}).get("image_url") or (c.metadata or {}).get("cloudinary_url"))
    vision_cache = Path("data/.cache/vision_cache.json")
    try:
        vision_entries = len(json.loads(vision_cache.read_text(encoding="utf-8"))) if vision_cache.is_file() else 0
    except Exception:
        vision_entries = 0
    return {
        "chunks_json": len(chunks),
        "vectorstore": vectorstore_count,
        "in_sync": len(chunks) == vectorstore_count,
        "sources": len(by_source),
        "by_source": by_source,
        "by_type": by_type,
        "with_images": with_images,
        "chars_mean": statistics.fmean(lengths) if lengths else None,
        "chars_median": statistics.median(lengths) if lengths else None,
        "chars_min": min(lengths) if lengths else None,
        "chars_max": max(lengths) if lengths else None,
        "lengths": lengths,
        "vision_cache_entries": vision_entries,
    }
