
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

os.environ.setdefault("DEEPEVAL_DISABLE_TIMEOUTS", "true")

from deepeval.evaluate import evaluate, AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from evals.geval_metrics import get_geval_metrics
from evals.load_goldens import load_goldens
from evals.judge import NvidiaJudge

from src.rag_pipeline import run_rag
from src.retriever import build_vectorstore


def build_rag_test_cases(vectorstore, goldens, k=5):
    """Run the RAG pipeline and create DeepEval test cases."""
    cases = []

    for golden in goldens:
        result = run_rag(
            question=golden["input"],
            vectorstore=vectorstore,
            k=k,
        )

        cases.append(
            LLMTestCase(
                input=golden["input"],
                actual_output=result["answer"],
                expected_output=golden["expected_output"],
                retrieval_context=result["retrieved_chunks"],
            )
        )

    return cases


def get_rag_metrics(threshold=0.5, geval_threshold=0.7):
    """Create all five standard metrics and three G-Eval metrics."""
    judge = NvidiaJudge()

    # Standard RAG evaluation metrics
    standard_metrics = [
        AnswerRelevancyMetric(
            threshold=threshold,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        ContextualPrecisionMetric(
            threshold=threshold,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        ContextualRecallMetric(
            threshold=threshold,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        ContextualRelevancyMetric(
            threshold=threshold,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        FaithfulnessMetric(
            threshold=threshold,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
    ]

    # G-Eval metrics: correctness, completeness, and tone/style
    geval_metrics = get_geval_metrics(
        threshold=geval_threshold,
        judge=judge,
    )

    metrics = standard_metrics + geval_metrics

    # Fail early if a metric is missing or has a duplicate name.
    metric_names = [getattr(metric, "__name__", getattr(metric, "name", str(metric))) for metric in metrics]

    if len(metric_names) != len(set(metric_names)):
        raise ValueError(
            f"Duplicate metric names detected: {metric_names}"
        )

    print("\nConfigured metrics:")
    for index, name in enumerate(metric_names, start=1):
        print(f"{index}. {name}")

    print(f"Total configured metrics: {len(metrics)}")

    if len(metrics) != 8:
        raise ValueError(
            f"Expected 8 metrics, but configured {len(metrics)}. "
            "Check evals/geval_metrics.py."
        )

    return metrics


def summarize(result, configured_metrics):
    """Average scores while retaining metrics with missing scores."""
    totals = {
        getattr(metric, "__name__", getattr(metric, "name", str(metric))): []
        for metric in configured_metrics
    }

    for test_result in result.test_results:
        for metric_result in test_result.metrics_data:
            name = metric_result.name
            score = metric_result.score

            if name in totals and score is not None:
                totals[name].append(score)

    summary = {}

    for metric in configured_metrics:
        name = getattr(metric, "__name__", getattr(metric, "name", str(metric)))
        scores = totals[name]

        summary[name] = (
            round(sum(scores) / len(scores), 3)
            if scores
            else None
        )

    return summary


def run_rag_eval(limit=2, k=5):
    print("Loading vector store...")
    vectorstore = build_vectorstore()

    goldens = load_goldens()

    if limit is not None:
        goldens = goldens[:limit]

    if not goldens:
        raise ValueError(
            "No golden questions found. Check evals/load_goldens.py."
        )

    print(f"Evaluating {len(goldens)} golden questions...")

    cases = build_rag_test_cases(
        vectorstore=vectorstore,
        goldens=goldens,
        k=k,
    )

    metrics = get_rag_metrics(
        threshold=0.5,
        geval_threshold=0.7,
    )

    print("\nRunning DeepEval metrics...")

    result = evaluate(
        test_cases=cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
    )

    scores = summarize(result, metrics)

    print("\nRAG EVALUATION SUMMARY")
    print("=" * 60)

    for metric_name, score in scores.items():
        if score is None:
            print(f"{metric_name:<38} NOT SCORED")
        else:
            print(f"{metric_name:<38} {score:.3f}")

    print("=" * 60)
    print(f"Test cases evaluated: {len(cases)}")
    print(f"Metrics configured:   {len(metrics)}")

    return scores


if __name__ == "__main__":
    run_rag_eval(limit=2, k=2)
