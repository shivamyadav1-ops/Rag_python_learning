import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams as LLMTestCaseParams

from evals.judge import NvidiaJudge
from evals.load_goldens import load_goldens


def get_geval_metrics(threshold=0.7, judge=None):
    if judge is None:
        judge = NvidiaJudge()

    correctness = GEval(
        name="G-Eval Answer Correctness",
        criteria="""
        Evaluate factual correctness by comparing the actual answer
        with the expected answer in the context of the user's question.

        Accept valid paraphrases, alternative explanations, and
        different wording. Do not require the answer to reproduce
        every detail in the expected answer. Penalize omissions
        according to their importance to factual accuracy, not simply
        their presence.

        Do not confuse factual correctness with completeness.
        An answer can be correct even if it could provide more detail.
        Do not reward unsupported claims or overlook contradictions.
        """,
        evaluation_steps=[
            "Read the question and identify the facts needed to answer it.",
            "Compare the actual output with the expected output for meaning and factual accuracy.",
            "Identify factual contradictions, incorrect claims, and important inaccuracies.",
            "Determine whether any omitted information affects correctness or is merely useful additional detail.",
            "Accept semantically equivalent wording and valid alternative explanations.",
            "Assign an integer score between 0 and 10 based on the rubric, and briefly explain the main reason.",
        ],
        rubric=[
            Rubric(
                score_range=(0, 1),
                expected_outcome="Fundamentally incorrect, contradictory, or irrelevant.",
            ),
            Rubric(
                score_range=(2, 4),
                expected_outcome="Significant factual errors or a substantially incorrect understanding of the question.",
            ),
            Rubric(
                score_range=(5, 6),
                expected_outcome="Partially correct, with a notable factual error or omission affecting an important aspect of the answer.",
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome="Mostly correct, with minor inaccuracies or omissions that do not substantially affect usefulness.",
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome="The core answer is correct, with no significant factual errors. Minor omissions are acceptable.",
            ),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        threshold=threshold,
        model=judge,
        verbose_mode=True,
        async_mode=False,
    )

    completeness = GEval(
        name="G-Eval Answer Completeness",
        criteria="""
        Evaluate how thoroughly the actual answer addresses the
        user's question and its essential requirements.

        Judge completeness relative to what the question actually asks.
        A simple question may be answered completely in one sentence.
        Do not penalize brevity when the answer sufficiently addresses
        the question. Do not require every optional sentence or example
        from the expected answer.

        Do not reward irrelevant extra content as a substitute for
        missing essential information.
        """,
        evaluation_steps=[
            "Identify the distinct requirements in the user's question.",
            "Determine which requirements the actual answer addresses meaningfully.",
            "Check whether all essential parts of the question are answered.",
            "Distinguish essential omissions from optional explanations, examples, and background details.",
            "Accept concise answers when they sufficiently address the question.",
            "Assign an integer score between 0 and 10 based on the rubric, and explain any meaningful omissions.",
        ],
        rubric=[
            Rubric(
                score_range=(0, 1),
                expected_outcome="Fails to address most or all essential requirements, or is completely irrelevant.",
            ),
            Rubric(
                score_range=(2, 4),
                expected_outcome="Leaves multiple important requirements unanswered.",
            ),
            Rubric(
                score_range=(5, 6),
                expected_outcome="Answers the main question but misses an important requested component or supporting detail.",
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome="Covers the main requirements, with a minor omission that does not substantially reduce usefulness.",
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome="Covers all essential requirements. Minor optional details may be missing.",
            ),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=threshold,
        model=judge,
        verbose_mode=True,
        async_mode=False,
    )

    tone_style = GEval(
        name="G-Eval Tone & Style Consistency",
        criteria="""
        Evaluate the clarity, readability, organization, and
        appropriateness of the actual answer for the user's question.

        Accept different writing styles when they communicate
        effectively. A technical answer may use technical language
        when appropriate. Do not require unnecessary definitions,
        headings, examples, or elaborate explanations.

        Do not penalize an answer for being brief if it is clear
        and suitable for the question. Evaluate communication
        quality rather than factual correctness or completeness.
        """,
        evaluation_steps=[
            "Evaluate whether the response is clear and easy to follow.",
            "Check whether its organization and terminology suit the question.",
            "Assess whether the tone is respectful and appropriate.",
            "Identify substantial confusion, unnecessary repetition, or poor organization.",
            "Do not penalize concise responses or effective technical language.",
            "Assign an integer score between 0 and 10 based on the rubric, and explain any meaningful style issues.",
        ],
        rubric=[
            Rubric(
                score_range=(0, 1),
                expected_outcome="Extremely unclear, disorganized, unprofessional, or inappropriate.",
            ),
            Rubric(
                score_range=(2, 4),
                expected_outcome="Difficult to follow because of substantial clarity, organization, or communication problems.",
            ),
            Rubric(
                score_range=(5, 6),
                expected_outcome="Understandable but noticeably confusing, poorly organized, repetitive, or mismatched to the user.",
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome="Generally clear and understandable, with minor style or organization issues.",
            ),
            Rubric(
                score_range=(9, 10),
                expected_outcome="Clear, natural, well-organized, and appropriate tone and terminology.",
            ),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        threshold=threshold,
        model=judge,
        verbose_mode=True,
        async_mode=False,
    )

    return [correctness, completeness, tone_style]


def build_geval_test_cases(goldens=None, actual_outputs=None, limit=None):
    """Build LLMTestCase objects from the golden dataset for G-Eval metrics."""
    if goldens is None:
        goldens = load_goldens()

    if limit is not None:
        goldens = goldens[:limit]

    cases = []
    for i, g in enumerate(goldens):
        actual = (
            actual_outputs[i]
            if actual_outputs is not None and i < len(actual_outputs)
            else g.get("actual_output", g["expected_output"])
        )
        cases.append(
            LLMTestCase(
                input=g["input"],
                actual_output=actual,
                expected_output=g["expected_output"],
            )
        )
    return cases


def run_geval_eval(limit=2, threshold=0.7):
    """Run standalone G-Eval evaluation on the golden dataset."""
    from deepeval.evaluate import evaluate, AsyncConfig

    goldens = load_goldens()
    if limit is not None:
        goldens = goldens[:limit]

    print(f"Loaded {len(goldens)} goldens for G-Eval evaluation.")
    cases = build_geval_test_cases(goldens=goldens)
    metrics = get_geval_metrics(threshold=threshold)

    result = evaluate(
        test_cases=cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
    )
    return result


if __name__ == "__main__":
    test_cases = build_geval_test_cases(limit=3)
    print(f"Built {len(test_cases)} G-Eval test cases from the golden dataset.")
    for index, tc in enumerate(test_cases, 1):
        print(f"\n--- Case {index} ---")
        print(f"Input:    {tc.input}")
        print(f"Expected: {tc.expected_output[:90]}...")
        print(f"Actual:   {tc.actual_output[:90]}...")
