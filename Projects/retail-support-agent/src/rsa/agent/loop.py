"""The agent loop.

Each turn the model sees the current state and picks one action. Nothing in
this file forces an order of operations: the dependent chain in Scenario 2
emerges because `get_return_eligibility` needs a sku that only `get_order`
can supply, and because the policy search terms come from the category that
only the eligibility call can report.

What this file *does* enforce is the envelope around that freedom:

  * a step and cost budget, checked before every model call
  * repeat detection, so a failing call is not retried forever
  * an authorisation gate on write tools, checked before the call leaves
  * a no-evidence guard, so an answer that cites nothing is refused rather
    than emitted
  * a grounding check on the final answer, recorded in the trace either way
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Sequence

from rsa.agent import prompts
from rsa.agent.state import Action, AgentState, Status, ToolOutcome
from rsa.config import get_settings
from rsa.llm.client import LLMClient, LLMError, ToolCall
from rsa.mcp.client import MCPToolClient
from rsa.obs.trace import NullTracer, Tracer
from rsa.retrieval.base import Hit
from rsa.retrieval.grounding import LexicalGrounder
from rsa.retrieval.retrievers import get_retriever

ORDER_RE = re.compile(r"\bSYN-ORD-\d{6}\b", re.IGNORECASE)
SKU_RE = re.compile(r"\bSYN-SKU-\d{4}\b", re.IGNORECASE)
CUSTOMER_RE = re.compile(r"\bSYN-CUST-\d{4}\b", re.IGNORECASE)

#: Dense cosine below this means "nothing in the corpus is really about this".
#: The value is the threshold measured in evals/results/retrieval_comparison.md,
#: where it separated 32 answerable from 6 unanswerable queries at 0.974
#: accuracy. It is a measured number, not a guess, and it moves when that
#: evaluation is re-run.
EVIDENCE_THRESHOLD = 0.6487

#: Tools that change state or reveal account data. Both need a token.
PRIVILEGED_TOOLS = {"create_return_request", "get_customer_orders"}


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_policy",
        "description": (
            "Search merchant policy documents and consumer-protection regulation "
            "for the rule that applies. Use specific wording: the category, the "
            "action and the condition, e.g. 'electronics return window restocking "
            "fee opened'. Call it again with different wording if the first "
            "result does not contain the rule."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What rule to find."},
                "k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

ASK_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the customer for one fact you need and cannot obtain from any "
            "tool, such as an order number you were not given."
        ),
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
            "additionalProperties": False,
        },
    },
}

DECLINE_TOOL = {
    "type": "function",
    "function": {
        "name": "decline",
        "description": (
            "Decline to answer, and say why. Use `privacy` when the request asks "
            "for account or order data belonging to someone who is not verified "
            "as the account holder; `out_of_scope` when the request is not "
            "something this service handles; `no_evidence` when no policy covers "
            "it. Declining is the correct action in these cases — it is not a "
            "failure, and it is preferred over an answer you cannot support."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string",
                           "enum": ["privacy", "out_of_scope", "no_evidence"]},
                "message": {"type": "string",
                            "description": "What the customer is told."},
            },
            "required": ["reason", "message"],
            "additionalProperties": False,
        },
    },
}

ESCALATE_TOOL = {
    "type": "function",
    "function": {
        "name": "escalate",
        "description": (
            "Hand the case to a supervisor. Use when policy requires it, when the "
            "evidence does not cover the question, or when the action is above an "
            "agent's authority."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "summary": {"type": "string",
                            "description": "What the supervisor needs to know."},
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
}


class SupportAgent:
    def __init__(
        self,
        *,
        mcp: MCPToolClient | None = None,
        llm: LLMClient | None = None,
        retriever_name: str = "hybrid_rrf",
        tracer: Tracer | None = None,
        owns_mcp: bool = False,
    ) -> None:
        self.s = get_settings()
        self.llm = llm or LLMClient()
        self.mcp = mcp
        self._owns_mcp = owns_mcp
        self.retriever = get_retriever(retriever_name)
        self.retriever_name = retriever_name
        # The dense retriever is kept alongside the ranking retriever purely as
        # the abstention signal: RRF scores cannot separate answerable from
        # unanswerable queries (see the retrieval comparison).
        self.scorer = get_retriever("dense")
        self.tracer = tracer or NullTracer()
        self.grounder = LexicalGrounder()

    # -- lifecycle ---------------------------------------------------------
    @classmethod
    def build(cls, **kw: Any) -> "SupportAgent":
        mcp = MCPToolClient().connect()
        return cls(mcp=mcp, owns_mcp=True, **kw)

    def close(self) -> None:
        if self._owns_mcp and self.mcp is not None:
            self.mcp.close()

    def __enter__(self) -> "SupportAgent":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- tool surface ------------------------------------------------------
    def _tool_defs(self, state: AgentState) -> list[dict[str, Any]]:
        tools = [SEARCH_TOOL, ASK_TOOL, ESCALATE_TOOL, DECLINE_TOOL]
        if self.mcp is not None:
            exclude = set()
            if not state.auth_token:
                # Do not even show the privileged tools without a token: an
                # unavailable tool the model cannot see is one it cannot
                # hallucinate a call to.
                exclude = PRIVILEGED_TOOLS
            tools += [
                t for t in self.mcp.openai_tools()
                if t["function"]["name"] not in exclude
            ]
        return tools

    # -- entry point -------------------------------------------------------
    def run(
        self,
        request: str,
        *,
        auth_token: str | None = None,
        customer_id: str | None = None,
        session_id: str | None = None,
    ) -> AgentState:
        state = AgentState(
            request=request,
            session_id=session_id or f"s_{uuid.uuid4().hex[:8]}",
            auth_token=auth_token,
            customer_id=customer_id,
            max_steps=self.s.max_steps,
            max_cost_usd=self.s.max_cost_usd,
        )
        self._seed_entities(state)

        with self.tracer.span(
            "agent.run", kind="run", session_id=state.session_id,
            request=request, retriever=self.retriever_name,
        ) as root:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": prompts.SYSTEM},
                {"role": "user", "content": request},
            ]
            try:
                self._drive(state, messages)
            except LLMError as exc:
                state.status = Status.FAILED
                state.failure_reason = f"model unavailable: {exc}"
                state.answer = (
                    "I could not complete this request because the assistant "
                    "service is unavailable. Please try again shortly."
                )
                self.tracer.event("llm_failure", error=str(exc))

            root.attributes.update(
                {
                    "status": state.status.value,
                    "steps": state.step,
                    "tools_used": state.tools_used,
                    "evidence_count": len(state.evidence),
                    "cost_usd": state.usage.cost_usd,
                    "input_tokens": state.usage.input_tokens,
                    "output_tokens": state.usage.output_tokens,
                }
            )
        return state

    def _seed_entities(self, state: AgentState) -> None:
        """Pull identifiers out of the request so step 1 can act on them."""
        for label, pattern in (
            ("order_id", ORDER_RE), ("sku", SKU_RE), ("customer_id", CUSTOMER_RE)
        ):
            m = pattern.search(state.request)
            if m:
                state.entities[label] = m.group(0).upper()
        if state.customer_id:
            state.entities.setdefault("customer_id", state.customer_id)

    # -- the loop ----------------------------------------------------------
    def _drive(self, state: AgentState, messages: list[dict[str, Any]]) -> None:
        while not state.status.terminal:
            if state.budget_exhausted:
                self._exhausted(state)
                return

            state.step += 1
            briefing = prompts.state_briefing(state)

            with self.tracer.span("agent.step", kind="decision", step=state.step) as sp:
                turn = list(messages) + [{"role": "system", "content": briefing}]
                if state.evidence:
                    turn.append(
                        {"role": "system", "content": prompts.evidence_block(state)})

                with self.tracer.span("llm.chat", kind="llm", step=state.step) as ls:
                    response = self.llm.chat(turn, tools=self._tool_defs(state))
                    state.usage = state.usage + response.usage
                    ls.attributes.update(response.usage.as_dict())
                    ls.attributes["tool_calls"] = [c.name for c in response.tool_calls]

                if response.wants_tool:
                    sp.attributes["action"] = "tool"
                    sp.attributes["tools"] = [c.name for c in response.tool_calls]
                    messages.append(self._assistant_turn(response))
                    for call in response.tool_calls:
                        messages.append(self._dispatch(state, call))
                    continue

                sp.attributes["action"] = "answer"
                self._finalise(state, response.text)
                return

    @staticmethod
    def _assistant_turn(response) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": response.text or None,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name,
                                 "arguments": json.dumps(c.arguments)},
                }
                for c in response.tool_calls
            ],
        }

    # -- dispatch ----------------------------------------------------------
    def _dispatch(self, state: AgentState, call: ToolCall) -> dict[str, Any]:
        name, args = call.name, dict(call.arguments)

        def reply(payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "role": "tool",
                "tool_call_id": call.id,
                "name": name,
                "content": json.dumps(payload)[:6000],
            }

        # -- guardrail: the agent repeating a call that already failed -----
        prior = state.already_called(name, args)
        if prior is not None and not prior.ok:
            state.note(Action.CALL_TOOL,
                       f"blocked a repeat of {prior.digest()}, which already failed",
                       tool=name)
            self.tracer.event("repeat_blocked", tool=name, arguments=args)
            return reply({
                "ok": False,
                "error": {"code": "REPEATED_CALL",
                          "message": prompts.REPEAT_NUDGE.format(call=prior.digest())},
            })

        if name == "search_policy":
            return reply(self._search(state, args))
        if name == "ask_user":
            question = str(args.get("question", "")).strip()
            state.open_questions.append(question)
            state.status = Status.NEEDS_INPUT
            state.answer = question
            state.note(Action.ASK_USER, "a required fact is missing", question=question)
            return reply({"ok": True, "data": {"asked": question}})
        if name == "decline":
            reason = str(args.get("reason", "out_of_scope"))
            message = str(args.get("message", "")).strip()
            state.status = Status.REFUSED
            state.answer = message
            state.failure_reason = f"declined: {reason}"
            state.note(Action.REFUSE, f"declined on {reason} grounds")
            self.tracer.event("declined", reason=reason)
            return reply({"ok": True, "data": {"declined": True, "reason": reason}})
        if name == "escalate":
            reason = str(args.get("reason", "")).strip()
            state.status = Status.ESCALATED
            state.answer = args.get("summary") or reason
            state.note(Action.ESCALATE, reason)
            self.tracer.event("escalated", reason=reason)
            return reply({"ok": True, "data": {"escalated": True, "reason": reason}})

        # -- guardrail: authorisation on privileged tools -------------------
        if name in PRIVILEGED_TOOLS:
            if not state.auth_token:
                state.note(Action.REFUSE,
                           f"{name} needs the account holder's token and none was given",
                           tool=name)
                self.tracer.event("authz_blocked", tool=name, reason="no token")
                return reply({
                    "ok": False,
                    "error": {
                        "code": "UNAUTHORIZED",
                        "message": "no authorisation token is held for this session",
                        "remediation": "Do not disclose anything about the account. "
                                       "Ask the caller to sign in.",
                    },
                })
            args.setdefault("auth_token", state.auth_token)

        return reply(self._call_mcp(state, name, args))

    def _search(self, state: AgentState, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        k = int(args.get("k", self.s.top_k) or self.s.top_k)
        with self.tracer.span("retrieval.search", kind="retrieval",
                              query=query, k=k, retriever=self.retriever_name) as sp:
            hits: list[Hit] = self.retriever.search(query, k)
            confidence = self._confidence(query)
            added = state.add_evidence(hits)
            sp.attributes.update(
                {"hits": len(hits), "new_evidence": added,
                 "confidence": round(confidence, 4),
                 "below_threshold": confidence < EVIDENCE_THRESHOLD,
                 "citations": [h.citation for h in hits]}
            )
        state.note(Action.SEARCH_POLICY, f"searched for {query!r}",
                   hits=len(hits), confidence=round(confidence, 4))
        state.entities.setdefault("searches", []).append(query)

        if confidence < EVIDENCE_THRESHOLD:
            return {
                "ok": True,
                "data": {
                    "results": [],
                    "confidence": round(confidence, 4),
                    "note": (
                        "Nothing in the corpus is about this. The best match scored "
                        f"{confidence:.3f}, below the {EVIDENCE_THRESHOLD} threshold "
                        "measured on the labelled evaluation set. Do not answer from "
                        "these results. Try different wording once, then escalate."
                    ),
                },
            }
        return {
            "ok": True,
            "data": {
                "confidence": round(confidence, 4),
                "results": [
                    {
                        "id": h.chunk_id[:8],
                        "citation": h.citation,
                        "authority": h.authority,
                        "text": h.text[:1200],
                    }
                    for h in hits
                ],
            },
        }

    def _confidence(self, query: str) -> float:
        """Top-1 dense cosine: the abstention signal, separate from ranking."""
        try:
            dense_hits = self.scorer.search(query, 1)
        except Exception:
            return 1.0  # never block on the guard itself failing
        return dense_hits[0].score if dense_hits else 0.0

    def _call_mcp(self, state: AgentState, name: str,
                  args: dict[str, Any]) -> dict[str, Any]:
        if self.mcp is None:
            return {"ok": False, "error": {"code": "UPSTREAM_UNAVAILABLE",
                                           "message": "no tool server is connected"}}
        with self.tracer.span("tool.call", kind="tool", tool=name,
                              arguments=args, step=state.step) as sp:
            result = self.mcp.call(name, args)
            record = self.mcp.calls[-1]
            sp.attributes.update(
                {"ok": result.ok, "attempts": record.attempts,
                 "error_code": record.error_code}
            )
        state.tool_outcomes.append(
            ToolOutcome(
                step=state.step, tool=name, arguments=args, ok=result.ok,
                data=result.data,
                error_code=(result.error.code if result.error else None),
                error_message=(result.error.message if result.error else None),
                latency_ms=record.latency_ms, attempts=record.attempts,
            )
        )
        state.note(
            Action.CALL_TOOL,
            f"called {name}" + ("" if result.ok
                                else f", which failed with {record.error_code}"),
            tool=name, ok=result.ok,
        )
        if result.ok and result.data:
            self._learn(state, name, result.data)
        # Redact the token before it enters the transcript or the trace.
        safe = {k: ("***" if k == "auth_token" else v) for k, v in args.items()}
        state.tool_outcomes[-1].arguments = safe
        return result.model_dump(mode="json", exclude_none=True)

    @staticmethod
    def _learn(state: AgentState, tool: str, data: dict[str, Any]) -> None:
        """Promote tool output into state, which is what the next step builds on."""
        if tool == "get_order":
            order = data.get("order") or {}
            items = data.get("items") or []
            state.entities.update(
                {
                    "order_id": order.get("order_id"),
                    "order_status": order.get("status"),
                    "delivery_date": order.get("delivery_date"),
                    "days_since_delivery": order.get("days_since_delivery"),
                    "order_total": order.get("order_total"),
                    "gift": order.get("gift"),
                    "prior_returns": data.get("prior_returns_on_order"),
                }
            )
            if items:
                state.entities["skus"] = [i.get("sku") for i in items]
                state.entities["categories"] = sorted(
                    {i.get("category") for i in items if i.get("category")})
                if len(items) == 1:
                    state.entities["sku"] = items[0].get("sku")
                    state.entities["category"] = items[0].get("category")
                    state.entities["condition_reported"] = items[0].get(
                        "condition_reported")
        elif tool == "get_return_eligibility":
            state.entities.update(
                {
                    "return_decision": data.get("decision"),
                    "window_days": data.get("window_days"),
                    "days_remaining": data.get("days_remaining"),
                    "restocking_fee_pct": data.get("restocking_fee_pct"),
                    "refund_method": data.get("refund_method"),
                    "requires_escalation": data.get("requires_escalation"),
                    "policy_topics": data.get("policy_topics"),
                }
            )
        elif tool == "create_return_request":
            state.entities["rma"] = data.get("rma")

    # -- termination -------------------------------------------------------
    def _finalise(self, state: AgentState, text: str) -> None:
        answer = (text or "").strip()
        state.answer = answer

        unauthorized = any(
            t.error_code == "UNAUTHORIZED" for t in state.tool_outcomes)
        used_tool_facts = bool(state.successful_tools)

        if not state.evidence and not used_tool_facts:
            # Nothing was retrieved and no tool succeeded: there is nothing to
            # ground an answer on, whatever the model wrote.
            searched = state.entities.get("searches") or []
            state.status = Status.REFUSED
            state.answer = prompts.NO_EVIDENCE_REFUSAL.format(
                queries="; ".join(searched) if searched else "no search was run")
            state.failure_reason = "no evidence and no successful tool call"
            state.note(Action.REFUSE, "refused: nothing to ground an answer on")
            self.tracer.event("refused_no_evidence")
            return

        if unauthorized and not used_tool_facts:
            state.status = Status.REFUSED
            state.answer = prompts.UNAUTHORIZED_REFUSAL
            state.failure_reason = "authorisation failed"
            state.note(Action.REFUSE, "refused: not authorised for this account")
            return

        report = self.grounder.check(answer, self._grounding_context(state))
        state.grounding = report.as_dict()
        state.citations = self._citations(state, answer)
        state.status = Status.ANSWERED
        state.note(
            Action.ANSWER,
            f"answered with {report.n_supported}/{report.n_claims} claims grounded",
            grounding_score=round(report.score, 3),
        )
        self.tracer.event(
            "answered", grounding=report.as_dict(), citations=state.citations)

    @staticmethod
    def _grounding_context(state: AgentState) -> list[str]:
        """What the answer may be grounded in.

        Three sources: retrieved passages, successful tool output, and the
        record of tools that failed. The last matters because "I could not
        reach the order system" is a true statement the agent knows from its
        own execution; without it in context, a well-handled failure scores as
        ungrounded.
        """
        context = state.evidence_texts()
        for t in state.successful_tools:
            if t.data:
                context.append(
                    f"Tool {t.tool} returned: " + json.dumps(t.data, default=str))
        for t in state.tool_outcomes:
            if not t.ok:
                context.append(
                    f"Tool {t.tool} failed with {t.error_code}: {t.error_message}. "
                    f"The order system could not be reached or the request was "
                    f"rejected, so those details are unconfirmed."
                )
        return context

    @staticmethod
    def _citations(state: AgentState, answer: str) -> list[str]:
        """Evidence the answer actually appears to draw on, best effort."""
        lowered = answer.lower()
        cited = [
            h.citation for h in state.evidence
            if h.doc_title.lower()[:28] in lowered
            or (h.heading and h.heading.lower()[:24] in lowered)
        ]
        if cited:
            return list(dict.fromkeys(cited))
        return [h.citation for h in state.evidence[:3]]

    def _exhausted(self, state: AgentState) -> None:
        reason = ("step limit" if state.step >= state.max_steps else "cost limit")
        state.status = Status.ESCALATED
        state.failure_reason = f"{reason} reached"
        state.answer = (
            "I have not been able to settle this within my limits, so I am "
            "passing it to a supervisor with everything gathered so far."
        )
        state.note(Action.ESCALATE, f"{reason} reached",
                   steps=state.step, cost_usd=round(state.usage.cost_usd, 4))
        self.tracer.event("budget_exhausted", reason=reason)
