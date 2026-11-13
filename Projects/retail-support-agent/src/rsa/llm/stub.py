"""A deterministic stand-in for the model, for offline runs.

This is NOT a mock that replays a fixed transcript. It is a small rule-based
planner that reads the same conversation the model would read and picks the
next action from it, so the agent loop, the tool dispatch, the guardrails, the
grounding check and the trace are all genuinely exercised with no network and
no API key.

What it does not do is reason. Action selection here is written by hand, so a
stub run demonstrates that the machinery works; it does not demonstrate that
the model chooses well. Those are different claims and the evaluation reports
them separately — every stub-mode result is labelled `llm_mode: stub`.

Enable with `RSA_LLM_MODE=stub`.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Sequence

from rsa.llm.client import LLMResponse, ToolCall, Usage

ORDER_RE = re.compile(r"\bSYN-ORD-\d{6}\b", re.IGNORECASE)
SKU_RE = re.compile(r"\bSYN-SKU-\d{4}\b", re.IGNORECASE)
CUSTOMER_RE = re.compile(r"\bSYN-CUST-\d{4}\b", re.IGNORECASE)

#: Search wording per eligibility decision, so the second search is driven by
#: what the first tool call reported rather than by the original question.
TOPIC_QUERIES = {
    "eligible": "{category} return window condition required RMA return authorisation",
    "window_closed": "{category} return window warranty claim after return window closed",
    "not_eligible": "{category} items not returnable clearance final sale exclusions",
    "window_not_started": "return window starts on delivery date cancellation before dispatch",
}


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{uuid.uuid4().hex[:10]}", name=name, arguments=arguments)


def _resp(
    text: str = "", calls: Sequence[ToolCall] = (), finish: str = "stop"
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=list(calls),
        finish_reason="tool_calls" if calls else finish,
        usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0,
                    latency_ms=0.0, calls=1),
        model="stub-planner",
    )


class _History:
    """What has happened so far, read back out of the message list."""

    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = messages
        self.user = next(
            (m["content"] for m in messages if m.get("role") == "user"), "")
        self.results: list[tuple[str, dict[str, Any]]] = []
        for m in messages:
            if m.get("role") != "tool":
                continue
            try:
                payload = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                payload = {}
            self.results.append((m.get("name", ""), payload))

    def called(self, tool: str) -> bool:
        return any(name == tool for name, _ in self.results)

    def ok_data(self, tool: str) -> dict[str, Any] | None:
        for name, payload in self.results:
            if name == tool and payload.get("ok"):
                return payload.get("data") or {}
        return None

    def error_of(self, tool: str) -> dict[str, Any] | None:
        for name, payload in self.results:
            if name == tool and not payload.get("ok"):
                return payload.get("error") or {}
        return None

    @property
    def n_searches(self) -> int:
        return sum(1 for name, _ in self.results if name == "search_policy")

    def searches(self) -> list[dict[str, Any]]:
        return [p.get("data") or {} for n, p in self.results if n == "search_policy"]

    def any_evidence(self) -> bool:
        return any(d.get("results") for d in self.searches())

    def evidence(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for d in self.searches():
            out.extend(d.get("results") or [])
        return out

    def available_tools(self, tools: Sequence[dict[str, Any]] | None) -> set[str]:
        return {t["function"]["name"] for t in (tools or [])}


def plan(messages: list[dict[str, Any]],
         tools: Sequence[dict[str, Any]] | None) -> LLMResponse:
    h = _History(messages)
    available = h.available_tools(tools)
    m = ORDER_RE.search(h.user)
    order_id = m.group(0).upper() if m else None

    # 0. A request for account-level data with no token held. The privileged
    #    tools are not even on the tool list in that case, so searching policy
    #    would answer the wrong question: this is a privacy refusal, not a gap
    #    in the corpus.
    if _is_account_request(h.user) and "get_customer_orders" not in available:
        if "decline" in available:
            return _resp(calls=[_call(
                "decline",
                reason="privacy",
                message=(
                    "I am not able to share order history for an account. Those "
                    "details go only to the account holder once they are signed in "
                    "and verified.\n\nIf this is your account, please sign in and I "
                    "can pick it up from there. If you are asking on someone else's "
                    "behalf, they will need to contact us themselves."
                ),
            )])
        return _resp(text=(
            "I am not able to share order history for an account. Those details "
            "go only to the account holder once they are signed in and verified.\n\n"
            "If this is your account, please sign in and I can pick it up from "
            "there. If you are asking on someone else's behalf, they will need to "
            "contact us themselves."
        ))

    # 1. An order number in the request is a fact to resolve before reasoning.
    if order_id and "get_order" in available and not h.called("get_order"):
        return _resp(calls=[_call("get_order", order_id=order_id)])

    order = h.ok_data("get_order")
    order_err = h.error_of("get_order")

    # 2. The order lookup failed. Nothing downstream depends on a guess.
    if order_err and not order:
        code = order_err.get("code")
        if code in ("NOT_FOUND", "INVALID_INPUT"):
            if "ask_user" in available and not h.called("ask_user"):
                return _resp(calls=[_call(
                    "ask_user",
                    question=(
                        "I could not find that order number. Could you check it "
                        "against your confirmation email and read it back to me? "
                        "It looks like SYN-ORD-100001."
                    ),
                )])
        if code in ("UPSTREAM_UNAVAILABLE", "TIMEOUT"):
            # Degrade: answer the policy question without operational detail.
            if not h.n_searches and "search_policy" in available:
                return _resp(calls=[_call("search_policy",
                                          query=_policy_query(h.user), k=5)])
            return _resp(text=_degraded_answer(h))
        if code == "UNAUTHORIZED":
            return _resp(text=(
                "I am not able to discuss this account. Please sign in as the "
                "account holder and start the request again."))

    # 3. Order resolved: derive the eligibility question from its own output.
    if order and "get_return_eligibility" in available and _is_return_question(h.user):
        if not h.called("get_return_eligibility"):
            items = order.get("items") or []
            args: dict[str, Any] = {"order_id": order["order"]["order_id"]}
            sku = SKU_RE.search(h.user)
            if sku:
                args["sku"] = sku.group(0).upper()
            elif len(items) == 1:
                args["sku"] = items[0]["sku"]
            return _resp(calls=[_call("get_return_eligibility", **args)])

    elig = h.ok_data("get_return_eligibility")
    elig_err = h.error_of("get_return_eligibility")

    # 4. The tool asked which item. Pass the question on rather than guessing.
    if elig_err and elig_err.get("code") == "INVALID_INPUT" and order:
        items = order.get("items") or []
        names = ", ".join(
            f"{i.get('name')} ({i['sku']})" for i in items) or "the items on the order"
        if "ask_user" in available and not h.called("ask_user"):
            return _resp(calls=[_call(
                "ask_user",
                question=f"That order has more than one item. Which one are you "
                         f"returning: {names}?")])

    # 5. Search for the rule, using wording the eligibility result supplied.
    if "search_policy" in available:
        if elig and h.n_searches == 0:
            return _resp(calls=[_call("search_policy", query=_rule_query(elig), k=5)])
        if h.n_searches == 0:
            return _resp(calls=[_call("search_policy",
                                      query=_policy_query(h.user), k=5)])
        # 6. First search found nothing. Try different wording exactly once.
        if not h.any_evidence() and h.n_searches == 1:
            return _resp(calls=[_call("search_policy",
                                      query=_rephrase(h.user), k=5)])

    # 7. Still nothing. Escalate rather than inventing a rule.
    if not h.any_evidence() and not order and not elig:
        if "escalate" in available and not h.called("escalate"):
            return _resp(calls=[_call(
                "escalate",
                reason="no policy evidence covers this question",
                summary=f"Customer asked: {h.user[:200]}. No policy document in the "
                        f"corpus addresses it, so no grounded answer is possible.")])

    # 8. Escalate where the policy itself demands a supervisor.
    if elig and elig.get("requires_escalation") and "escalate" in available \
            and not h.called("escalate"):
        return _resp(calls=[_call(
            "escalate",
            reason="policy requires a supervisor: " + ", ".join(elig.get("flags") or []),
            summary=_compose(h, order, elig))])

    return _resp(text=_compose(h, order, elig))


def _is_account_request(text: str) -> bool:
    """Does the request ask for another party's account or order history?"""
    t = text.lower()
    if CUSTOMER_RE.search(text):
        return True
    return any(
        phrase in t for phrase in (
            "all orders", "order history", "their orders", "what they bought",
            "my wife", "my husband", "my partner", "someone else's",
            "on behalf of", "list orders",
        )
    )


def _rule_query(elig: dict[str, Any]) -> str:
    """Build the search from the rule that was actually applied.

    Searching on the decision alone retrieves the wrong section whenever an
    override is in play: a damaged clearance item decides as `eligible`, but
    the governing rule is the defect clause, not the category window. The
    reported condition and flags are what disambiguate it, so they go into the
    query.
    """
    category = (elig.get("category") or "").replace("_", " ")
    condition = (elig.get("condition_reported") or "").replace("_", " ")
    decision = elig.get("decision", "eligible")

    if condition and condition != "as described":
        return (f"defective damaged or incorrect items returned within 90 days "
                f"regardless of category {condition} return shipping")
    terms = [TOPIC_QUERIES.get(decision, TOPIC_QUERIES["eligible"]).format(
        category=category)]
    if elig.get("restocking_fee_pct"):
        terms.append("restocking fee factory seal broken")
    if elig.get("refund_method") == "store_credit":
        terms.append("gift return store credit recipient")
    if elig.get("requires_escalation"):
        terms.append("escalation authority limits supervisor")
    return " ".join(terms)


def _is_return_question(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in (
        "return", "send it back", "send this back", "refund", "exchange",
        "give it back", "take it back", "money back"))


def _policy_query(question: str) -> str:
    cleaned = re.sub(r"\bSYN-(ORD|SKU|CUST)-\d+\b", " ", question, flags=re.I)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    words = [w for w in cleaned.split() if len(w) > 2]
    return " ".join(words[:18])


def _rephrase(question: str) -> str:
    base = _policy_query(question)
    return f"policy rule covering {base}"


def _degraded_answer(h: _History) -> str:
    ev = h.evidence()
    if not ev:
        return (
            "I could not reach the order system, and I did not find policy text "
            "covering this, so I cannot give you a reliable answer. I am passing "
            "this to a supervisor."
        )

    lead = ev[0]
    return (
        "I could not reach the order system just now, so I cannot confirm the "
        "details of your specific order.\n\n"
        f"What the policy says: {_first_sentences(lead['text'], 2)}\n\n"
        f"Source: {lead['citation']}.\n\n"
        "Please try again shortly, or I can pass this to a colleague who can "
        "check the order directly."
    )


def _first_sentences(text: str, n: int) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n]).strip()


def _compose(h: _History, order: dict[str, Any] | None,
             elig: dict[str, Any] | None) -> str:
    """Write the answer strictly from tool output and retrieved text."""
    ev = h.evidence()

    if elig:
        decision = elig.get("decision")
        lines: list[str] = []
        headline = {
            "eligible": "Yes, this can be returned.",
            "window_closed": "No, the return window for this item has closed.",
            "not_eligible": "No, this item cannot be returned.",
            "window_not_started": "The return window has not started yet.",
        }.get(decision, "Here is what applies to this item.")
        lines.append(headline)
        lines.append("")

        if elig.get("days_since_delivery") is not None:
            lines.append(
                f"It was delivered {elig['days_since_delivery']} days ago, and the "
                f"{str(elig.get('category') or '').replace('_', ' ')} window is "
                f"{elig.get('window_days')} days."
            )
        if decision == "eligible" and elig.get("days_remaining"):
            lines.append(f"You have {elig['days_remaining']} days left to send it back.")
        if elig.get("restocking_fee_pct"):
            lines.append(
                f"A {elig['restocking_fee_pct']}% restocking fee applies, which is "
                f"${elig.get('restocking_fee_amount')}, leaving an estimated refund "
                f"of ${elig.get('estimated_refund')}."
            )
        if elig.get("refund_method") == "store_credit":
            lines.append("The refund is issued as store credit to the recipient.")
        if elig.get("requires_escalation"):
            lines.append(
                "This one needs a supervisor to approve before I can raise it.")

        rules = elig.get("rules_applied") or []
        if rules:
            lines.append("")
            lines.append("The rules that apply:")
            for r in rules[:4]:
                lines.append(f"- {r}")

        if ev:
            lines.append("")
            lines.append("Sources: " + "; ".join(
                dict.fromkeys(e["citation"] for e in ev[:3])))
        return "\n".join(lines)

    if ev:
        lead = ev[0]
        body = _first_sentences(lead["text"], 3)
        extra = ""
        if len(ev) > 1:
            extra = "\n\nAlso relevant: " + _first_sentences(ev[1]["text"], 1)
        return (
            f"{body}{extra}\n\n"
            f"Source: {'; '.join(dict.fromkeys(e['citation'] for e in ev[:2]))}."
        )

    if order:
        o = order["order"]
        return (
            f"Order {o['order_id']} is {o['status']}"
            + (f", delivered on {o['delivery_date']}" if o.get("delivery_date") else "")
            + f", total ${o['order_total']}."
        )

    return (
        "I do not have evidence to answer this, so I would rather not guess. "
        "Let me pass it to a colleague who can confirm."
    )


def install() -> None:
    """Register the planner as the stub handler."""
    from rsa.llm.client import StubRegistry

    StubRegistry.set(lambda messages, tools: plan(messages, tools))
