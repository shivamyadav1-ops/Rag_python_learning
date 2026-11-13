
import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from evals.judge import NvidiaJudge
from src.generator import generate_answer


def main():
    print("Starting generator evaluation...", flush=True)

    question = "What is an embedding?"

    # Test evidence. In the real evaluation, use context
    # retrieved from your own transcript collection.
    retrieval_context = [
        (
            "An embedding represents text as a numerical vector. "
            "Text with similar semantic meaning tends to have "
            "similar vector representations."
        )
    ]

    print("Generating answer...", flush=True)
    actual_output = generate_answer(question, retrieval_context)

    print(f"\nQuestion: {question}")
    print(f"Generated answer: {actual_output}")

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=retrieval_context,
        expected_output=(
            "An embedding is a numerical vector representation "
            "of text that captures semantic meaning."
        ),
    )

    judge = NvidiaJudge()

    metrics = [
        FaithfulnessMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
            async_mode=False,
            verbose_mode=True,
        ),
        AnswerRelevancyMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
            async_mode=False,
            verbose_mode=True,
        ),
    ]

    print("\nRunning DeepEval metrics...", flush=True)

    for metric in metrics:
        metric.measure(test_case)
        print(f"\n{metric.__class__.__name__}")
        print(f"Score: {metric.score}")
        print(f"Passed: {metric.is_successful()}")
        print(f"Reason: {metric.reason}")


if __name__ == "__main__":
    main()
