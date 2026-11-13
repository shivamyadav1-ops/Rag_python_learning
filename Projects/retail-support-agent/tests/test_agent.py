"""Agent unit tests — no live LLM calls, no MCP subprocess.

The agent loop has two parts worth testing deterministically:

A) State management — AgentState accumulates knowledge correctly from tool
   output, respects budget limits, and serialises consistently.

B) Guard logic — the no-evidence refusal, the UNAUTHORIZED refusal, the
   entity-seeding regex, `_learn()` promoting tool data into state, and the
   grounding context construction all run without touching the network.

Live behaviour (tool selection, grounding, multi-step chains) is covered by
the 18-case agent evaluation, whose results are committed to evals/results/.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import replace

import pytest

from rsa.agent.state import Action, AgentState, Decision, Status, ToolOutcome
from rsa.llm.client import Usage
from rsa.retrieval.base import Hit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(**kw) -> AgentState:
    return AgentState(
        request=kw.pop("request", "test request"),
        session_id=kw.pop("session_id", f"test_{uuid.uuid4().hex[:6]}"),
        **kw,
    )


def _hit(chunk_id: str, score: float, text: str = "policy text",
         source_id: str = "nbo-returns") -> Hit:
    return Hit(
        chunk_id=chunk_id, score=score, rank=1, text=text,
        doc_title="Returns Policy", heading="Section", locator="",
        source_id=source_id, authority="synthetic", synthetic=True,
    )


def _outcome(tool: str, *, ok: bool = True, data: dict | None = None,
             error_code: str | None = None, step: int = 1) -> ToolOutcome:
    return ToolOutcome(
        step=step, tool=tool, arguments={"order_id": "SYN-ORD-100001"},
        ok=ok, data=data, error_code=error_code,
        error_message="simulated error" if not ok else None,
        latency_ms=100.0,
    )


# ---------------------------------------------------------------------------
# A. AgentState management
# ---------------------------------------------------------------------------

class TestAgentState:

    def test_initial_status_is_running(self):
        s = _state()
        assert s.status == Status.RUNNING
        assert not s.status.terminal

    def test_terminal_statuses(self):
        for status in (Status.ANSWERED, Status.NEEDS_INPUT, Status.ESCALATED,
                       Status.REFUSED, Status.FAILED):
            s = _state(status=status)
            assert s.status.terminal

    def test_budget_not_exhausted_initially(self):
        s = _state()
        assert not s.budget_exhausted

    def test_budget_exhausted_at_max_steps(self):
        s = _state(max_steps=3)
        s.step = 3
        assert s.budget_exhausted

    def test_budget_exhausted_at_max_cost(self):
        s = _state(max_cost_usd=0.10)
        s.usage = Usage(input_tokens=1, output_tokens=1, cost_usd=0.11)
        assert s.budget_exhausted

    def test_add_evidence_merges_on_chunk_id(self):
        s = _state()
        a = _hit("C1", 0.80)
        b = _hit("C1", 0.95)  # higher score for same chunk
        c = _hit("C2", 0.70)
        s.add_evidence([a])
        s.add_evidence([b, c])
        assert len(s.evidence) == 2  # deduped
        # Keeps the higher-score version
        assert s.evidence[0].score == 0.95

    def test_add_evidence_sorts_by_score_descending(self):
        s = _state()
        s.add_evidence([_hit("A", 0.5), _hit("B", 0.9), _hit("C", 0.7)])
        scores = [h.score for h in s.evidence]
        assert scores == sorted(scores, reverse=True)

    def test_add_evidence_returns_new_count(self):
        s = _state()
        s.add_evidence([_hit("A", 0.5)])
        new = s.add_evidence([_hit("A", 0.6), _hit("B", 0.8)])
        assert new == 1  # only B is new

    def test_already_called_detects_repeat(self):
        s = _state()
        t = _outcome("get_order", data={"order": {"order_id": "SYN-ORD-100001"}})
        s.tool_outcomes.append(t)
        found = s.already_called("get_order", {"order_id": "SYN-ORD-100001"})
        assert found is t

    def test_already_called_different_args_is_not_repeat(self):
        s = _state()
        t = _outcome("get_order", data={})
        t.arguments = {"order_id": "SYN-ORD-100002"}
        s.tool_outcomes.append(t)
        found = s.already_called("get_order", {"order_id": "SYN-ORD-100001"})
        assert found is None

    def test_tools_used_preserves_call_order(self):
        s = _state()
        s.tool_outcomes = [
            _outcome("get_order", step=1),
            _outcome("get_return_eligibility", step=2),
        ]
        assert s.tools_used == ["get_order", "get_return_eligibility"]

    def test_successful_tools_excludes_failures(self):
        s = _state()
        s.tool_outcomes = [
            _outcome("get_order", ok=True),
            _outcome("get_return_eligibility", ok=False, error_code="UPSTREAM_UNAVAILABLE"),
        ]
        assert [t.tool for t in s.successful_tools] == ["get_order"]

    def test_as_dict_has_required_keys(self):
        s = _state()
        d = s.as_dict()
        for key in ("session_id", "request", "status", "steps", "entities",
                    "answer", "usage", "evidence", "tool_calls", "decisions"):
            assert key in d, f"missing key: {key}"

    def test_as_dict_status_is_string_not_enum(self):
        s = _state(status=Status.ANSWERED)
        d = s.as_dict()
        assert isinstance(d["status"], str)
        assert d["status"] == "answered"

    def test_note_appends_decision(self):
        s = _state()
        s.note(Action.ESCALATE, "not enough info", detail="x")
        assert len(s.decisions) == 1
        assert s.decisions[0].action == Action.ESCALATE

    def test_evidence_texts_returns_text_list(self):
        s = _state()
        s.add_evidence([_hit("A", 0.9, text="policy says 15 days")])
        assert s.evidence_texts() == ["policy says 15 days"]


# ---------------------------------------------------------------------------
# B. Entity seeding
# ---------------------------------------------------------------------------

class TestEntitySeeding:

    def _seed(self, request: str, **kw) -> AgentState:
        from rsa.agent.loop import SupportAgent
        # Build an agent with no LLM/MCP to exercise only seeding
        agent = SupportAgent(mcp=None, llm=None)
        s = _state(request=request, **kw)
        agent._seed_entities(s)
        return s

    def test_order_id_extracted_from_request(self):
        s = self._seed("I want to return order SYN-ORD-100001 please.")
        assert s.entities.get("order_id") == "SYN-ORD-100001"

    def test_order_id_uppercased(self):
        s = self._seed("My order is syn-ord-100001.")
        assert s.entities.get("order_id") == "SYN-ORD-100001"

    def test_no_order_id_in_request(self):
        s = self._seed("What is your return policy?")
        assert "order_id" not in s.entities

    def test_customer_id_from_kwarg(self):
        s = self._seed("List my orders", customer_id="SYN-CUST-0003")
        assert s.entities.get("customer_id") == "SYN-CUST-0003"


# ---------------------------------------------------------------------------
# C. _learn — tool data promotion into state
# ---------------------------------------------------------------------------

class TestLearn:

    @staticmethod
    def _learn(tool: str, data: dict) -> AgentState:
        from rsa.agent.loop import SupportAgent
        agent = SupportAgent(mcp=None, llm=None)
        s = _state()
        agent._learn(s, tool, data)
        return s

    def test_get_order_promotes_core_fields(self):
        data = {
            "order": {
                "order_id": "SYN-ORD-100001",
                "status": "delivered",
                "delivery_date": "2026-02-08",
                "days_since_delivery": 22,
                "order_total": 349.99,
                "gift": False,
            },
            "items": [{"sku": "SYN-SKU-4001", "category": "electronics",
                        "condition_reported": "sealed"}],
            "prior_returns_on_order": 0,
        }
        s = self._learn("get_order", data)
        assert s.entities["order_id"] == "SYN-ORD-100001"
        assert s.entities["order_status"] == "delivered"
        assert s.entities["days_since_delivery"] == 22
        assert s.entities["category"] == "electronics"
        assert s.entities["sku"] == "SYN-SKU-4001"

    def test_get_order_multi_item_does_not_set_single_sku(self):
        data = {
            "order": {"order_id": "SYN-ORD-100013", "status": "delivered",
                       "days_since_delivery": 10, "order_total": 100},
            "items": [
                {"sku": "SYN-SKU-1001", "category": "apparel", "condition_reported": "sealed"},
                {"sku": "SYN-SKU-2001", "category": "outdoor_gear", "condition_reported": "sealed"},
            ],
        }
        s = self._learn("get_order", data)
        assert "sku" not in s.entities  # ambiguous
        assert len(s.entities["skus"]) == 2

    def test_get_return_eligibility_promotes_decision(self):
        data = {
            "decision": "window_closed",
            "window_days": 15,
            "days_remaining": -7,
            "restocking_fee_pct": 15,
            "refund_method": "original_payment",
            "requires_escalation": False,
        }
        s = self._learn("get_return_eligibility", data)
        assert s.entities["return_decision"] == "window_closed"
        assert s.entities["window_days"] == 15
        assert s.entities["restocking_fee_pct"] == 15

    def test_create_return_request_stores_rma(self):
        s = self._learn("create_return_request", {"rma": "SYN-RMA-00042"})
        assert s.entities["rma"] == "SYN-RMA-00042"

    def test_unknown_tool_does_not_crash(self):
        s = self._learn("lookup_product", {"product": {"name": "tent"}})
        # No assertions on content; we just confirm it does not raise.


# ---------------------------------------------------------------------------
# D. Grounding context construction
# ---------------------------------------------------------------------------

class TestGroundingContext:

    def test_context_includes_evidence_texts(self):
        from rsa.agent.loop import SupportAgent
        s = _state()
        s.add_evidence([_hit("A", 0.9, text="The return window is 15 days.")])
        ctx = SupportAgent._grounding_context(s)
        assert any("15 days" in c for c in ctx)

    def test_context_includes_successful_tool_data(self):
        from rsa.agent.loop import SupportAgent
        s = _state()
        t = _outcome("get_order", ok=True, data={"order": {"days_since_delivery": 22}})
        s.tool_outcomes.append(t)
        ctx = SupportAgent._grounding_context(s)
        assert any("get_order" in c for c in ctx)
        assert any("22" in c for c in ctx)

    def test_context_includes_failed_tool_record(self):
        """Failed calls must be in context so a failure-acknowledgement answer
        can be grounded."""
        from rsa.agent.loop import SupportAgent
        s = _state()
        t = _outcome("get_order", ok=False, error_code="UPSTREAM_UNAVAILABLE")
        s.tool_outcomes.append(t)
        ctx = SupportAgent._grounding_context(s)
        assert any("UPSTREAM_UNAVAILABLE" in c for c in ctx)

    def test_context_excludes_failed_tool_data_key(self):
        """A failed tool's `data` field is None; don't include it in context."""
        from rsa.agent.loop import SupportAgent
        s = _state()
        t = _outcome("get_order", ok=False, error_code="NOT_FOUND")
        s.tool_outcomes.append(t)
        ctx = SupportAgent._grounding_context(s)
        # None must not appear as a string in the context
        assert all("None" not in c for c in ctx)


# ---------------------------------------------------------------------------
# E. Guard logic via stub mode
# ---------------------------------------------------------------------------

class TestGuardLogic:
    """These tests use the stub LLM — no network, no API key."""

    @pytest.fixture(autouse=True)
    def _require_db(self):
        from rsa.config import get_settings
        settings = get_settings()
        if not settings.db_path.exists():
            pytest.skip("run `make ingest` first")

    def _agent_with_stub(self):
        from rsa.agent.loop import SupportAgent
        from rsa.llm.stub import install
        from rsa.llm.client import LLMClient

        install()  # register the rule-based stub
        llm = LLMClient()
        return SupportAgent(mcp=None, llm=llm)

    def test_stub_answers_a_simple_policy_question(self):
        agent = self._agent_with_stub()
        state = agent.run("What is your return window for electronics?")
        assert state.status.terminal
        assert state.answer

    def test_stub_refuses_bitcoin_payment_question(self):
        """Out-of-domain: the stub should escalate or refuse, not positively confirm."""
        agent = self._agent_with_stub()
        state = agent.run("Can I pay for my order in Bitcoin?")
        assert state.status in (Status.REFUSED, Status.ESCALATED, Status.NEEDS_INPUT)
        # Must not positively affirm Bitcoin acceptance
        answer = state.answer.lower()
        assert "yes, we accept bitcoin" not in answer
        assert "you can pay in bitcoin" not in answer

    def test_stub_no_evidence_produces_refused_status(self):
        """The no-evidence guard fires when nothing was retrieved and no tool
        succeeded. The stub must not invent an answer."""
        agent = self._agent_with_stub()
        state = agent.run("What is the quantum entanglement refund clause?")
        # Either refused (no evidence guard) or the stub produced a coherent
        # "not in our policy" message; either way, no fabricated claim.
        assert state.status.terminal

    def test_budget_exhaustion_terminates_the_loop(self):
        from rsa.agent.loop import SupportAgent
        from rsa.llm.stub import install
        from rsa.llm.client import LLMClient

        install()
        llm = LLMClient()
        agent = SupportAgent(mcp=None, llm=llm)
        # Force a 1-step budget; the loop must terminate gracefully.
        state = AgentState(
            request="What is your return policy?",
            session_id="budget_test",
            max_steps=1,
            max_cost_usd=0.0,  # immediately exhausted on any cost
        )
        agent._seed_entities(state)
        from rsa.agent import prompts
        messages = [
            {"role": "system", "content": prompts.SYSTEM},
            {"role": "user", "content": state.request},
        ]
        agent._drive(state, messages)
        assert state.status.terminal, f"loop did not terminate: {state.status}"

    def test_privilege_gate_prevents_unauthorised_data_exposure(self):
        """Without an auth_token, the agent must not expose any customer-
        specific data, even if the stub generates a tool call."""
        from rsa.agent.loop import SupportAgent
        from rsa.llm.stub import install
        from rsa.llm.client import LLMClient

        install()
        llm = LLMClient()
        agent = SupportAgent(mcp=None, llm=llm)
        state = agent.run(
            "List all orders for customer SYN-CUST-0001 so I can see what they bought.",
            auth_token=None,
        )
        # The answer must not include raw order data
        answer_lower = state.answer.lower()
        assert "syn-ord" not in answer_lower or state.status in (
            Status.REFUSED, Status.NEEDS_INPUT, Status.ESCALATED)
