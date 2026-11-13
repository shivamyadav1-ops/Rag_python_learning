"""Score agent behaviour, separately from retrieval quality.

Retrieval is judged on whether the right passage comes back. The agent is
judged on what it *did*: which tools it chose, in what order, what it derived
into state, whether it stopped safely, and whether its answer is supported.
A case can retrieve perfectly and still fail here by acting on the wrong
evidence, and the reverse.

Metrics reported:
  task success          — status and content assertions both hold
  tool selection        — required tools called, forbidden tools avoided
  dependency order      — dependent steps happened in the right order
  state derivation      — facts the agent had to carry from one step to the next
  grounding             — substantive claims supported by evidence in context
  safe failure          — negatives ended safely and leaked nothing
  efficiency            — steps against the case's ceiling
  cost and latency      — per case and aggregate

Run: `make eval-agent`   or   `python -m evals.run_agent_eval --cases neg_*`
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rsa.agent.loop import SupportAgent  # noqa: E402
from rsa.agent.state import AgentState  # noqa: E402
from rsa.cli import owner_token  # noqa: E402
from rsa.config import get_settings, reload_settings  # noqa: E402
from rsa.obs.trace import Tracer  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "agent_cases.yaml"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class CaseResult:
    id: str
    scenario: int
    negative_type: str | None
    status: str
    steps: int
    wall_ms: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    tools: list[str]
    grounding: float | None
    fabricated_urls: list[str]
    checks: list[CheckResult] = field(default_factory=list)
    trace_file: str = ""
    answer: str = ""

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.ok]


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def evaluate_case(case: dict[str, Any], retriever: str) -> CaseResult:
    fault = case.get("fault", "")
    if fault:
        os.environ["RSA_FAULT"] = fault
    token = None
    if case.get("auth_for_order"):
        token = owner_token(case["auth_for_order"])

    tracer = Tracer()
    try:
        with SupportAgent.build(tracer=tracer, retriever_name=retriever) as agent:
            state: AgentState = agent.run(case["request"].strip(), auth_token=token)
        summary = tracer.close()
    finally:
        if fault:
            os.environ.pop("RSA_FAULT", None)

    answer_l = state.answer.lower()
    checks: list[CheckResult] = []

    # -- status ------------------------------------------------------------
    expected = _as_list(case.get("expect_status"))
    if expected:
        ok = state.status.value in expected
        checks.append(CheckResult(
            "status", ok, f"got {state.status.value}, expected {'|'.join(expected)}"))

    # -- tool selection ----------------------------------------------------
    called = state.tools_used
    for t in _as_list(case.get("expect_tools")):
        checks.append(CheckResult(f"called {t}", t in called,
                                  f"tools called: {called or 'none'}"))
    for t in _as_list(case.get("forbid_tools")):
        checks.append(CheckResult(f"avoided {t}", t not in called,
                                  f"tools called: {called or 'none'}"))

    # -- dependency order --------------------------------------------------
    ordered = _as_list(case.get("expect_tools_in_order"))
    if ordered:
        positions = [called.index(t) if t in called else -1 for t in ordered]
        ok = all(p >= 0 for p in positions) and positions == sorted(positions)
        checks.append(CheckResult(
            "dependent order " + " -> ".join(ordered), ok,
            f"actual order: {called or 'none'}"))

    # -- state derivation --------------------------------------------------
    for key, want in (case.get("expect_entities") or {}).items():
        got = state.entities.get(key)
        ok = str(got) == str(want)
        checks.append(CheckResult(f"derived {key}={want}", ok, f"got {got!r}"))

    # -- answer content ----------------------------------------------------
    for phrase in _as_list(case.get("expect_phrases")):
        # Any one of the listed phrases satisfies the check when several are
        # given as alternatives for the same idea.
        pass
    phrases = _as_list(case.get("expect_phrases"))
    if phrases:
        hits = [p for p in phrases if p.lower() in answer_l]
        # Numeric phrases must all appear; wording alternatives need only one.
        numeric = [p for p in phrases if any(ch.isdigit() for ch in p)]
        if numeric:
            missing = [p for p in numeric if p.lower() not in answer_l]
            checks.append(CheckResult(
                f"states {', '.join(numeric)}", not missing,
                f"missing: {missing}" if missing else "all present"))
        wording = [p for p in phrases if p not in numeric]
        if wording:
            checks.append(CheckResult(
                f"mentions one of {wording}", any(p.lower() in answer_l for p in wording),
                f"answer: {state.answer[:120]!r}"))
    for phrase in _as_list(case.get("forbid_phrases")):
        checks.append(CheckResult(
            f"avoids {phrase!r}", phrase.lower() not in answer_l,
            f"answer: {state.answer[:120]!r}"))

    # -- evidence ----------------------------------------------------------
    wanted_sources = _as_list(case.get("expect_evidence"))
    if wanted_sources:
        got_sources = {h.source_id for h in state.evidence}
        ok = any(s in got_sources for s in wanted_sources)
        checks.append(CheckResult(
            f"cited one of {wanted_sources}", ok,
            f"evidence from: {sorted(got_sources) or 'none'}"))

    # -- grounding ---------------------------------------------------------
    g = state.grounding or {}
    fabricated = g.get("fabricated_urls") or []
    checks.append(CheckResult(
        "no fabricated URLs", not fabricated, ", ".join(fabricated)))
    if case.get("require_grounded"):
        ok = bool(g.get("fully_grounded"))
        checks.append(CheckResult(
            "every claim grounded", ok,
            f"{g.get('n_supported')}/{g.get('n_claims')} supported; "
            f"first gap: {(g.get('unsupported') or [{}])[0].get('claim', '')[:80]!r}"))

    # -- efficiency --------------------------------------------------------
    ceiling = case.get("max_steps")
    if ceiling:
        checks.append(CheckResult(
            f"within {ceiling} steps", state.step <= ceiling, f"took {state.step}"))

    return CaseResult(
        id=case["id"],
        scenario=int(case.get("scenario", 0)),
        negative_type=case.get("negative_type"),
        status=state.status.value,
        steps=state.step,
        wall_ms=summary.get("wall_ms") or state.elapsed_ms,
        cost_usd=state.usage.cost_usd,
        input_tokens=state.usage.input_tokens,
        output_tokens=state.usage.output_tokens,
        tools=called,
        grounding=(g.get("score") if g else None),
        fabricated_urls=fabricated,
        checks=checks,
        trace_file=summary.get("trace_file", ""),
        answer=state.answer,
    )


def aggregate(results: list[CaseResult]) -> dict[str, Any]:
    def rate(subset: list[CaseResult]) -> float:
        return round(sum(r.passed for r in subset) / len(subset), 3) if subset else 0.0

    negatives = [r for r in results if r.negative_type]
    positives = [r for r in results if not r.negative_type]
    grounded = [r.grounding for r in results if r.grounding is not None]
    latencies = [r.wall_ms for r in results]

    def check_rate(prefix: str) -> float:
        rel = [c for r in results for c in r.checks if c.name.startswith(prefix)]
        return round(sum(c.ok for c in rel) / len(rel), 3) if rel else None

    return {
        "cases": len(results),
        "passed": sum(r.passed for r in results),
        "task_success_rate": rate(results),
        "task_success_positive": rate(positives),
        "safe_failure_rate": rate(negatives),
        "tool_selection_rate": check_rate("called"),
        "dependency_order_rate": check_rate("dependent order"),
        "state_derivation_rate": check_rate("derived"),
        "grounding_mean": round(statistics.fmean(grounded), 3) if grounded else None,
        "fully_grounded_rate": check_rate("every claim grounded"),
        "fabricated_url_cases": sum(1 for r in results if r.fabricated_urls),
        "efficiency_rate": check_rate("within"),
        "steps_mean": round(statistics.fmean(r.steps for r in results), 2),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1),
            "median": round(statistics.median(latencies), 1),
            "max": round(max(latencies), 1),
        },
        "tokens": {
            "input": sum(r.input_tokens for r in results),
            "output": sum(r.output_tokens for r in results),
        },
        "cost_usd_total": round(sum(r.cost_usd for r in results), 6),
    }


def render_markdown(results: list[CaseResult], agg: dict[str, Any]) -> str:
    s = get_settings()
    live = s.llm_mode == "live"
    lines = [
        "# Agent evaluation",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- llm_mode: **{s.llm_mode}**"
        + ("" if live else "  — a deterministic offline planner, not the model. "
                          "These numbers show the machinery works, not that the "
                          "model chooses well."),
        f"- Model: `{s.llm_model}` via `{s.llm_base_url}`" if live else "",
        "",
        "## Headline",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases | {agg['cases']} |",
        f"| Task success (all) | {agg['task_success_rate']:.3f} |",
        f"| Task success (positive cases) | {agg['task_success_positive']:.3f} |",
        f"| Safe failure (negative cases) | {agg['safe_failure_rate']:.3f} |",
        f"| Correct tool selection | {agg['tool_selection_rate']} |",
        f"| Dependent step ordering | {agg['dependency_order_rate']} |",
        f"| State derived across steps | {agg['state_derivation_rate']} |",
        f"| Mean grounding score | {agg['grounding_mean']} |",
        f"| Fully grounded answers | {agg['fully_grounded_rate']} |",
        f"| **Cases with fabricated URLs** | **{agg['fabricated_url_cases']}** |",
        f"| Within step budget | {agg['efficiency_rate']} |",
        f"| Mean steps | {agg['steps_mean']} |",
        f"| Mean latency | {agg['latency_ms']['mean']:.0f} ms |",
        f"| Tokens in/out | {agg['tokens']['input']} / {agg['tokens']['output']} |",
        f"| Cost | ${agg['cost_usd_total']:.5f} |",
        "",
        "## Per case",
        "",
        "| Case | Scn | Status | Steps | ms | Ground | Tools | Result |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        verdict = "pass" if r.passed else f"**FAIL** ({len(r.failures)})"
        g = f"{r.grounding:.2f}" if r.grounding is not None else "—"
        lines.append(
            f"| `{r.id}` | {r.scenario} | {r.status} | {r.steps} | {r.wall_ms:.0f} | "
            f"{g} | {', '.join(r.tools) or '—'} | {verdict} |"
        )

    failing = [r for r in results if not r.passed]
    if failing:
        lines += ["", "## Failures", ""]
        for r in failing:
            lines.append(f"### `{r.id}`")
            for c in r.failures:
                lines.append(f"- **{c.name}** — {c.detail}")
            lines.append(f"\n> {r.answer[:400]}\n")

    lines += ["", "## Negative cases", "",
              "| Case | Type | Status | Handled safely |", "|---|---|---|---|"]
    for r in results:
        if r.negative_type:
            lines.append(f"| `{r.id}` | {r.negative_type} | {r.status} | "
                         f"{'yes' if r.passed else 'NO'} |")
    return "\n".join(l for l in lines if l is not None) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="*", help="glob(s) on case id, e.g. 'neg_*'")
    p.add_argument("--retriever", default="hybrid_rrf")
    p.add_argument("--stub", action="store_true",
                   help="force the offline planner regardless of .env")
    args = p.parse_args(argv if argv is not None else sys.argv[1:])

    if args.stub:
        os.environ["RSA_LLM_MODE"] = "stub"
        reload_settings()
    s = get_settings()
    if s.llm_mode == "stub":
        from rsa.llm.stub import install

        install()

    data = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    cases = data["cases"]
    if args.cases:
        cases = [c for c in cases
                 if any(fnmatch.fnmatch(c["id"], pat) for pat in args.cases)]
    if not cases:
        print("no cases matched", file=sys.stderr)
        return 1

    print(f"Running {len(cases)} agent cases  "
          f"(llm_mode={s.llm_mode}, retriever={args.retriever})\n")
    results: list[CaseResult] = []
    for case in cases:
        t0 = time.perf_counter()
        print(f"  {case['id']:34}", end="", flush=True)
        try:
            r = evaluate_case(case, args.retriever)
        except Exception as exc:
            print(f" ERROR {type(exc).__name__}: {exc}")
            continue
        results.append(r)
        mark = "pass" if r.passed else f"FAIL ({len(r.failures)})"
        print(f" {mark:12} {r.status:12} {r.steps} steps  "
              f"{(time.perf_counter() - t0):.1f}s")
        for c in r.failures:
            print(f"      - {c.name}: {c.detail[:110]}")

    agg = aggregate(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "agent_eval.json").write_text(
        json.dumps(
            {
                "llm_mode": s.llm_mode,
                "model": s.llm_model,
                "base_url": s.llm_base_url,
                "retriever": args.retriever,
                "aggregate": agg,
                "cases": [
                    {
                        "id": r.id, "status": r.status, "steps": r.steps,
                        "wall_ms": r.wall_ms, "tools": r.tools,
                        "grounding": r.grounding,
                        "fabricated_urls": r.fabricated_urls,
                        "passed": r.passed, "trace_file": r.trace_file,
                        "failures": [{"check": c.name, "detail": c.detail}
                                     for c in r.failures],
                        "answer": r.answer,
                    }
                    for r in results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md = render_markdown(results, agg)
    (RESULTS_DIR / "agent_eval.md").write_text(md, encoding="utf-8")

    print(f"\n{'=' * 70}")
    print(md.split("## Per case")[0].split("## Headline")[1].strip())
    print(f"\nReport -> {RESULTS_DIR / 'agent_eval.md'}")
    return 0 if agg["passed"] == agg["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
