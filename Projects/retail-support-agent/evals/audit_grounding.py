"""Audit the lexical grounder against an LLM entailment judge.

Why this exists
---------------
The lexical grounder is deliberately strict: it scores a claim as unsupported
unless the claim's figures appear verbatim in the evidence and its tokens
overlap the evidence above a threshold. That strictness is the point — the
expensive errors in this domain are numeric — but it produces false positives
on paraphrase, on citation attributions and on sentences that restate a tool
result in different words.

During development the exclusion rules were loosened four times in response to
evaluation failures. That is a pattern with an obvious failure mode: tuning the
measuring instrument until the number flatters the system. Rather than keep
adding regexes until the score looks good, this script *measures* what is left.

Method
------
Run each positive case once. For the resulting (answer, evidence) pair, score
it with both graders on identical input:

  * LexicalGrounder — the production path
  * LLMGrounder     — per-claim entailment judgement

Then classify every claim the two disagree on:

  lexical NO  / llm YES  -> suspected lexical FALSE POSITIVE
  lexical YES / llm NO   -> suspected lexical FALSE NEGATIVE (the dangerous one:
                            a claim the production grader waved through that a
                            reader would call unsupported)

The LLM judge is itself fallible, so this is an audit, not ground truth. It
bounds the error rather than eliminating it. Both disagreement classes are
printed in full so they can be read rather than trusted.

Run: `python -m evals.audit_grounding`
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsa.agent.loop import SupportAgent  # noqa: E402
from rsa.cli import owner_token  # noqa: E402
from rsa.config import get_settings  # noqa: E402
from rsa.retrieval.grounding import LexicalGrounder, LLMGrounder  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "agent_cases.yaml"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class Disagreement:
    case_id: str
    claim: str
    lexical_supported: bool
    llm_supported: bool
    lexical_reason: str
    llm_reason: str

    @property
    def kind(self) -> str:
        if not self.lexical_supported and self.llm_supported:
            return "false_positive"
        return "false_negative"


@dataclass
class Audit:
    cases_run: int = 0
    claims_total: int = 0
    agree: int = 0
    no_verdict: int = 0
    disagreements: list[Disagreement] = field(default_factory=list)
    judge_failures: list[str] = field(default_factory=list)

    @property
    def false_positives(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "false_positive"]

    @property
    def false_negatives(self) -> list[Disagreement]:
        return [d for d in self.disagreements if d.kind == "false_negative"]

    def as_dict(self) -> dict[str, Any]:
        n = self.claims_total or 1
        return {
            "cases_run": self.cases_run,
            "claims_compared": self.claims_total,
            "agreement_rate": round(self.agree / n, 3),
            "lexical_false_positive_rate": round(len(self.false_positives) / n, 3),
            "lexical_false_negative_rate": round(len(self.false_negatives) / n, 3),
            "judge_failures": self.judge_failures,
            "claims_without_judge_verdict": self.no_verdict,
            "false_positives": [
                {"case": d.case_id, "claim": d.claim,
                 "lexical_reason": d.lexical_reason, "llm_reason": d.llm_reason}
                for d in self.false_positives
            ],
            "false_negatives": [
                {"case": d.case_id, "claim": d.claim,
                 "lexical_reason": d.lexical_reason, "llm_reason": d.llm_reason}
                for d in self.false_negatives
            ],
        }


def load_positive_cases() -> list[dict[str, Any]]:
    """Negatives are excluded: they are scored on refusing, not on grounding."""
    data = yaml.safe_load(CASES_PATH.read_text())
    return [c for c in data["cases"] if not c.get("negative_type")]


def run_audit(limit: int | None = None) -> Audit:
    audit = Audit()
    lexical = LexicalGrounder()
    judge = LLMGrounder()
    cases = load_positive_cases()[:limit]

    with SupportAgent.build() as agent:
        for case in cases:
            cid = case["id"]
            token = None
            if case.get("auth_for_order"):
                token = owner_token(case["auth_for_order"])

            print(f"  {cid:36}", end="", flush=True)
            state = agent.run(case["request"].strip(), auth_token=token)

            context = SupportAgent._grounding_context(state)
            if not state.answer or not context:
                print("skipped (no answer or no context)")
                continue

            lex = lexical.check(state.answer, context)
            llm = judge.check(state.answer, context)

            if "unavailable" in llm.method:
                audit.judge_failures.append(cid)
                print("judge unavailable")
                continue

            # Compare claim by claim. Both graders split claims identically
            # (same split_claims), so index alignment is safe; verify anyway.
            lex_by_claim = {c.claim: c for c in lex.claims}
            compared = 0
            for lc in llm.claims:
                lx = lex_by_claim.get(lc.claim)
                if lx is None:
                    continue
                # Procedural and unassessable claims are excluded from the
                # lexical score by design, so they are not part of the audit.
                if lx.procedural or lx.unassessable:
                    continue
                # A claim the judge did not return a verdict for is NOT a
                # disagreement. LLMGrounder defaults `supported` to False when
                # the model returns fewer verdicts than claims (truncation, or
                # a short reply), so counting those as "judge rejected it"
                # manufactures false negatives that nobody asserted. Excluded
                # and counted separately so the omission is visible.
                if lc.reason == "no verdict returned":
                    audit.no_verdict += 1
                    continue
                compared += 1
                audit.claims_total += 1
                if lx.supported == lc.supported:
                    audit.agree += 1
                else:
                    audit.disagreements.append(Disagreement(
                        case_id=cid, claim=lc.claim,
                        lexical_supported=lx.supported,
                        llm_supported=lc.supported,
                        lexical_reason=lx.reason, llm_reason=lc.reason,
                    ))
            audit.cases_run += 1
            print(f"{compared:2} claims compared")

    return audit


def render(audit: Audit) -> str:
    d = audit.as_dict()
    s = get_settings()
    out = [
        "# Grounding audit — lexical grader vs LLM entailment judge",
        "",
        f"- Judge model: `{s.llm_model}`",
        f"- Cases: {d['cases_run']} positive cases",
        f"- Claims the judge returned no verdict for (excluded): "
        f"{d['claims_without_judge_verdict']}",
        f"- Claims compared: {d['claims_compared']} "
        "(procedural and unassessable claims excluded — they are outside the score by design)",
        "",
        "## Headline",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Agreement rate | {d['agreement_rate']} |",
        f"| **Lexical false-positive rate** | **{d['lexical_false_positive_rate']}** |",
        f"| **Lexical false-negative rate** | **{d['lexical_false_negative_rate']}** |",
        "",
        "A *false positive* is a claim the lexical grader scored unsupported that the "
        "judge accepts — strictness, not hallucination. A *false negative* is a claim "
        "the lexical grader waved through that the judge rejects; this is the dangerous "
        "class, because it is a hallucination the production path would not catch.",
        "",
    ]

    if audit.judge_failures:
        out += [f"> Judge unavailable on: {', '.join(audit.judge_failures)}", ""]

    out += ["## Suspected false positives (lexical too strict)", ""]
    if not audit.false_positives:
        out.append("*None.*")
    for x in audit.false_positives:
        out += [f"**`{x.case_id}`** — {x.claim}", "",
                f"- lexical: {x.lexical_reason}", f"- judge: {x.llm_reason}", ""]

    out += ["", "## Suspected false negatives (lexical too lenient)", ""]
    if not audit.false_negatives:
        out.append("*None — no claim passed the lexical grader that the judge rejected.*")
    for x in audit.false_negatives:
        out += [f"**`{x.case_id}`** — {x.claim}", "",
                f"- lexical: {x.lexical_reason}", f"- judge: {x.llm_reason}", ""]

    out += [
        "",
        "## Reading this",
        "",
        "The LLM judge is itself fallible and is not ground truth. This audit bounds "
        "the lexical grader's error; it does not eliminate it. Both disagreement sets "
        "are printed in full above so they can be read rather than trusted.",
        "",
        "Reproduce: `python -m evals.audit_grounding`",
    ]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="audit only the first N positive cases")
    args = ap.parse_args()

    print(f"Auditing lexical grounder against LLM judge "
          f"({get_settings().llm_model})\n")
    audit = run_audit(limit=args.limit)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md = RESULTS_DIR / "grounding_audit.md"
    js = RESULTS_DIR / "grounding_audit.json"
    md.write_text(render(audit))
    js.write_text(json.dumps(audit.as_dict(), indent=2))

    d = audit.as_dict()
    print("\n" + "=" * 70)
    print(f"  claims compared        {d['claims_compared']}")
    print(f"  agreement              {d['agreement_rate']}")
    print(f"  lexical false-positive {d['lexical_false_positive_rate']}")
    print(f"  lexical false-negative {d['lexical_false_negative_rate']}")
    print("=" * 70)
    print(f"\nReport -> {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
