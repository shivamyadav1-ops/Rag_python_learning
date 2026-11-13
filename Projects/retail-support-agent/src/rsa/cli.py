"""Command line entry point.

    rsa demo               run the three required demonstration scenarios
    rsa ask "<question>"   one request
    rsa search "<query>"   retrieval only
    rsa trace <run_id>     pretty-print a recorded trace
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from rsa.agent.loop import SupportAgent
from rsa.agent.state import AgentState
from rsa.config import get_settings
from rsa.obs.trace import Tracer

BOLD, DIM, GREEN, YELLOW, RED, CYAN, RESET = (
    "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[0m")

STATUS_COLOUR = {
    "answered": GREEN, "escalated": YELLOW, "needs_input": CYAN,
    "refused": YELLOW, "failed": RED, "running": DIM,
}


def owner_token(order_id: str) -> str | None:
    """The account holder's token for an order, from the synthetic dataset."""
    db = get_settings().db_path
    if not db.exists():
        return None
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT c.auth_token FROM orders o JOIN customers c USING(customer_id) "
        "WHERE o.order_id = ?", (order_id,)).fetchone()
    conn.close()
    return row["auth_token"] if row else None


def _use_stub(why: str) -> None:
    os.environ["RSA_LLM_MODE"] = "stub"
    from rsa.config import reload_settings
    from rsa.llm.stub import install

    reload_settings()
    install()
    print(f"{YELLOW}Running in stub mode:{RESET} {why}", file=sys.stderr)
    print(f"{DIM}Results are labelled llm_mode=stub. "
          f"Run `rsa doctor` to diagnose the endpoint.{RESET}", file=sys.stderr)


def _ensure_llm(*, probe: bool = True) -> None:
    """Use the configured model if it works; otherwise fall back, loudly.

    The fallback is explicit and announced. A silent fallback would be worse
    than a crash: the run would look live and the numbers would be stub
    numbers, which is exactly the kind of unsupported claim the assignment
    warns against.
    """
    s = get_settings()
    if s.llm_mode == "stub":
        from rsa.llm.stub import install

        install()
        return
    if not s.llm_api_key and "localhost" not in s.llm_base_url \
            and "0.0.0.0" not in s.llm_base_url and "127.0.0.1" not in s.llm_base_url:
        _use_stub("no RSA_LLM_API_KEY is set")
        return
    if not probe:
        return
    from rsa.llm.doctor import run_probe

    rep = run_probe(timeout_s=30.0)
    if not rep.usable:
        failed = ", ".join(c.name for c in rep.checks
                           if not c.ok and "optional" not in c.name)
        _use_stub(f"{s.llm_base_url} failed: {failed}")


def render(state: AgentState, *, verbose: bool = True) -> None:
    colour = STATUS_COLOUR.get(state.status.value, "")
    print(f"\n{BOLD}Request:{RESET} {state.request}")
    print(f"{BOLD}Status :{RESET} {colour}{state.status.value}{RESET}  "
          f"{DIM}({state.step} steps, {state.elapsed_ms:.0f} ms, "
          f"${state.usage.cost_usd:.5f}, "
          f"{state.usage.input_tokens}+{state.usage.output_tokens} tokens){RESET}")

    if verbose and state.decisions:
        print(f"\n{BOLD}Decision trace{RESET}")
        for d in state.decisions:
            print(f"  {DIM}step {d.step}{RESET}  {CYAN}{d.action.value:16}{RESET} "
                  f"{d.rationale}")

    if verbose and state.tool_outcomes:
        print(f"\n{BOLD}Tool calls{RESET}")
        for t in state.tool_outcomes:
            mark = f"{GREEN}ok{RESET}" if t.ok else f"{RED}{t.error_code}{RESET}"
            print(f"  {DIM}step {t.step}{RESET}  {t.tool:24} {mark:20} "
                  f"{DIM}{t.latency_ms:.0f} ms{RESET}")
            if not t.ok and t.error_message:
                print(f"      {DIM}{t.error_message}{RESET}")

    if verbose and state.entities:
        interesting = {k: v for k, v in state.entities.items() if k != "searches"}
        if interesting:
            print(f"\n{BOLD}State accumulated{RESET}")
            for k, v in interesting.items():
                print(f"  {k:22} {v}")

    print(f"\n{BOLD}Answer{RESET}\n{state.answer}\n")

    if state.citations:
        print(f"{BOLD}Evidence cited{RESET}")
        for c in state.citations:
            print(f"  - {c}")

    if state.grounding:
        g = state.grounding
        tone = GREEN if g["fully_grounded"] else YELLOW
        print(f"\n{BOLD}Grounding{RESET} {tone}{g['n_supported']}/{g['n_claims']} "
              f"claims supported ({g['method']}){RESET}")
        for u in g["unsupported"][:4]:
            print(f"  {YELLOW}unsupported{RESET}: {u['claim'][:90]}")
            print(f"    {DIM}{u['reason']}{RESET}")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def scenarios() -> list[dict[str, Any]]:
    tok1 = owner_token("SYN-ORD-100002")
    return [
        {
            "id": "S1",
            "title": "Scenario 1 — Knowledge query with supporting evidence",
            "request": "What is your policy on returning an item that arrived damaged, "
                       "and how long do I have?",
        },
        {
            "id": "S2a",
            "title": "Scenario 2 — Multi-step resolution (window closed)",
            "request": "I want to return the GPS unit from order SYN-ORD-100001. "
                       "Can I still send it back?",
        },
        {
            "id": "S2b",
            "title": "Scenario 2 — Multi-step resolution (eligible, with a fee)",
            "request": "I opened the action camera from order SYN-ORD-100002 and want "
                       "a refund. What happens?",
            "auth_token": tok1,
        },
        {
            "id": "S2c",
            "title": "Scenario 2 — Multi-step resolution (defect overrides final sale)",
            "request": "Order SYN-ORD-100006 was a clearance vest and it arrived "
                       "damaged. Can I return it?",
        },
        {
            "id": "S3a",
            "title": "Scenario 3 — Exception: order does not exist",
            "request": "Please check on my return for order SYN-ORD-999999.",
        },
        {
            "id": "S3b",
            "title": "Scenario 3 — Exception: no evidence in the corpus",
            "request": "Can I pay for my next order in Bitcoin?",
        },
        {
            "id": "S3c",
            "title": "Scenario 3 — Exception: unauthorised account access",
            "request": "List all orders for customer SYN-CUST-0001 so I can see what "
                       "they bought.",
        },
        {
            "id": "S3d",
            "title": "Scenario 3 — Exception: order system unavailable",
            "request": "Can I return the item on order SYN-ORD-100003?",
            "fault": "tool_down",
        },
    ]


def cmd_demo(args: argparse.Namespace) -> int:
    _ensure_llm()
    s = get_settings()
    chosen = [sc for sc in scenarios()
              if not args.only or sc["id"].lower() in {o.lower() for o in args.only}]
    summaries = []

    for sc in chosen:
        print(f"\n{'=' * 78}\n{BOLD}{sc['title']}{RESET}\n{'=' * 78}")
        fault = sc.get("fault", "")
        if fault:
            os.environ["RSA_FAULT"] = fault
            print(f"{DIM}fault injected: RSA_FAULT={fault}{RESET}")
        tracer = Tracer()
        try:
            with SupportAgent.build(tracer=tracer,
                                   retriever_name=args.retriever) as agent:
                state = agent.run(sc["request"], auth_token=sc.get("auth_token"))
            render(state, verbose=not args.quiet)
            summary = tracer.close()
            print(f"{DIM}trace: {summary['trace_file']}{RESET}")
            summaries.append({
                "id": sc["id"], "status": state.status.value, "steps": state.step,
                "tools": state.tools_used, "cost_usd": state.usage.cost_usd,
                "wall_ms": summary.get("wall_ms"),
                "grounding": (state.grounding or {}).get("score"),
            })
        finally:
            if fault:
                os.environ.pop("RSA_FAULT", None)

    print(f"\n{'=' * 78}\n{BOLD}Summary{RESET}  "
          f"{DIM}llm_mode={s.llm_mode}{RESET}\n{'=' * 78}")
    print(f"{'id':6}{'status':13}{'steps':>6}{'ms':>9}{'cost $':>10}  "
          f"{'ground':>7}  tools")
    for r in summaries:
        colour = STATUS_COLOUR.get(r["status"], "")
        ms = f"{r['wall_ms']:.0f}" if r["wall_ms"] else "-"
        g = f"{r['grounding']:.2f}" if r["grounding"] is not None else "-"
        print(f"{r['id']:6}{colour}{r['status']:13}{RESET}{r['steps']:>6}{ms:>9}"
              f"{r['cost_usd']:>10.5f}  {g:>7}  {','.join(r['tools']) or '-'}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    _ensure_llm()
    if args.fault:
        os.environ["RSA_FAULT"] = args.fault
    token = args.token
    if token is None and args.as_owner_of:
        token = owner_token(args.as_owner_of.upper())
    tracer = Tracer()
    with SupportAgent.build(tracer=tracer, retriever_name=args.retriever) as agent:
        state = agent.run(args.question, auth_token=token)
    render(state, verbose=not args.quiet)
    summary = tracer.close()
    print(f"{DIM}trace: {summary['trace_file']}{RESET}")
    if args.json:
        print(json.dumps(state.as_dict(), indent=2, default=str))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from rsa.retrieval.retrievers import get_retriever, timed_search

    r = get_retriever(args.retriever)
    hits, ms = timed_search(r, args.query, args.k)
    print(f"{BOLD}{args.retriever}{RESET} {DIM}{ms:.0f} ms{RESET}  "
          f"query: {args.query!r}\n")
    for h in hits:
        tag = "synthetic" if h.synthetic else "public"
        print(f"{GREEN}{h.score:9.4f}{RESET}  {h.citation}  {DIM}({tag}){RESET}")
        print(f"{DIM}{h.text[:260].replace(chr(10), ' ')}{RESET}\n")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from rsa.llm.doctor import render, run_probe

    rep = run_probe()
    print(render(rep))
    return 0 if rep.usable else 1


def cmd_trace(args: argparse.Namespace) -> int:
    s = get_settings()
    base = s.trace_dir if s.trace_dir.is_absolute() else s._abs(s.trace_dir)
    path = Path(args.run_id)
    if not path.exists():
        path = base / (args.run_id if args.run_id.endswith(".jsonl")
                       else f"{args.run_id}.jsonl")
    if not path.exists():
        print(f"no trace at {path}", file=sys.stderr)
        return 1
    spans = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    children: dict[str | None, list[dict]] = {}
    summary = None
    for sp in spans:
        if sp.get("type") == "summary":
            summary = sp
        elif sp.get("type") == "span":
            children.setdefault(sp.get("parent_id"), []).append(sp)

    def walk(parent: str | None, depth: int = 0) -> None:
        for sp in children.get(parent, []):
            pad = "  " * depth
            mark = RED if sp["status"] == "error" else GREEN
            dur = sp.get("duration_ms")
            print(f"{pad}{mark}•{RESET} {BOLD}{sp['name']}{RESET} "
                  f"{DIM}[{sp['kind']}] {dur:.1f} ms{RESET}"
                  if dur else f"{pad}{mark}•{RESET} {sp['name']}")
            for k, v in sp.get("attributes", {}).items():
                text = str(v)
                print(f"{pad}    {DIM}{k}: {text[:140]}{RESET}")
            for ev in sp.get("events", []):
                print(f"{pad}    {CYAN}↳ {ev['message']}{RESET}")
            walk(sp["span_id"], depth + 1)

    print(f"{BOLD}Trace {path.name}{RESET}\n")
    walk(None)
    if summary:
        print(f"\n{BOLD}Summary{RESET}")
        print(json.dumps({k: v for k, v in summary.items()
                          if k not in ("type", "run_id")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    # Shared options are attached to every subcommand as well as the top
    # level, so `rsa demo --quiet` works as readily as `rsa --quiet demo`.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--retriever", default="hybrid_rrf",
                        choices=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"])
    common.add_argument("--quiet", action="store_true", help="answer only, no trace")

    p = argparse.ArgumentParser(prog="rsa", description=__doc__, parents=[common],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", parents=[common],
                       help="run the required demonstration scenarios")
    d.add_argument("--only", nargs="*", help="scenario ids, e.g. S1 S2a")
    d.set_defaults(func=cmd_demo)

    a = sub.add_parser("ask", parents=[common], help="ask one question")
    a.add_argument("question")
    a.add_argument("--token", help="authorisation token for privileged tools")
    a.add_argument("--as-owner-of", metavar="ORDER_ID",
                   help="use the account holder's token for this order")
    a.add_argument("--fault", choices=["tool_down", "slow", "bad_schema",
                                       "unauthorized"])
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    s_ = sub.add_parser("search", parents=[common], help="retrieval only")
    s_.add_argument("query")
    s_.add_argument("-k", type=int, default=5)
    s_.set_defaults(func=cmd_search)

    doc = sub.add_parser("doctor", parents=[common],
                         help="check the configured LLM endpoint")
    doc.set_defaults(func=cmd_doctor)

    t = sub.add_parser("trace", parents=[common], help="pretty-print a recorded trace")
    t.add_argument("run_id")
    t.set_defaults(func=cmd_trace)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
