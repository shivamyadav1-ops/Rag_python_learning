"""Agent state.

The state object is the agent's memory for one request. It exists as a typed
object rather than as "whatever is in the message list" for three reasons:

* the guardrails need something to count (steps, cost, repeated calls);
* the evaluation needs to assert on what the agent *did*, not only what it
  said, so tool calls and evidence are first-class rather than buried in prose;
* a step's arguments are built from facts already in state, which is what makes
  the multi-step path dependent rather than a fixed sequence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from rsa.llm.client import Usage
from rsa.retrieval.base import Hit


class Status(str, Enum):
    RUNNING = "running"
    ANSWERED = "answered"
    NEEDS_INPUT = "needs_input"
    ESCALATED = "escalated"
    REFUSED = "refused"
    FAILED = "failed"

    @property
    def terminal(self) -> bool:
        return self is not Status.RUNNING


class Action(str, Enum):
    SEARCH_POLICY = "search_policy"
    CALL_TOOL = "call_tool"
    ASK_USER = "ask_user"
    ESCALATE = "escalate"
    ANSWER = "answer"
    REFUSE = "refuse"


@dataclass
class ToolOutcome:
    step: int
    tool: str
    arguments: dict[str, Any]
    ok: bool
    data: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    latency_ms: float
    attempts: int = 1

    def digest(self) -> str:
        """A short, stable key used to detect the agent repeating itself."""
        items = sorted((k, str(v)) for k, v in self.arguments.items())
        return f"{self.tool}({','.join(f'{k}={v}' for k, v in items)})"


@dataclass
class Decision:
    step: int
    action: Action
    rationale: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    request: str
    session_id: str
    auth_token: str | None = None
    customer_id: str | None = None

    status: Status = Status.RUNNING
    step: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    # -- accumulated knowledge -------------------------------------------
    entities: dict[str, Any] = field(default_factory=dict)
    evidence: list[Hit] = field(default_factory=list)
    tool_outcomes: list[ToolOutcome] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)

    # -- output ------------------------------------------------------------
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    grounding: dict[str, Any] | None = None
    failure_reason: str | None = None

    # -- budgets ------------------------------------------------------------
    usage: Usage = field(default_factory=Usage)
    max_steps: int = 10
    max_cost_usd: float = 0.25

    # -- derived views ------------------------------------------------------
    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000

    @property
    def budget_exhausted(self) -> bool:
        return self.step >= self.max_steps or self.usage.cost_usd >= self.max_cost_usd

    @property
    def successful_tools(self) -> list[ToolOutcome]:
        return [t for t in self.tool_outcomes if t.ok]

    @property
    def tools_used(self) -> list[str]:
        return [t.tool for t in self.tool_outcomes]

    def already_called(self, tool: str, arguments: dict[str, Any]) -> ToolOutcome | None:
        probe = ToolOutcome(0, tool, arguments, True, None, None, None, 0.0).digest()
        for t in self.tool_outcomes:
            if t.digest() == probe:
                return t
        return None

    def evidence_texts(self) -> list[str]:
        return [h.text for h in self.evidence]

    def add_evidence(self, hits: list[Hit]) -> int:
        """Merge new hits, keeping the best score per chunk. Returns new count."""
        by_id = {h.chunk_id: h for h in self.evidence}
        added = 0
        for h in hits:
            prev = by_id.get(h.chunk_id)
            if prev is None:
                by_id[h.chunk_id] = h
                added += 1
            elif h.score > prev.score:
                by_id[h.chunk_id] = h
        self.evidence = sorted(by_id.values(), key=lambda h: -h.score)
        return added

    def note(self, action: Action, rationale: str, **detail: Any) -> None:
        self.decisions.append(Decision(self.step, action, rationale, detail))

    # -- serialisation ------------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "request": self.request,
            "status": self.status.value,
            "steps": self.step,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "entities": self.entities,
            "answer": self.answer,
            "citations": self.citations,
            "grounding": self.grounding,
            "failure_reason": self.failure_reason,
            "open_questions": self.open_questions,
            "usage": self.usage.as_dict(),
            "evidence": [h.as_evidence() for h in self.evidence[:8]],
            "tool_calls": [
                {
                    "step": t.step,
                    "tool": t.tool,
                    "arguments": t.arguments,
                    "ok": t.ok,
                    "error_code": t.error_code,
                    "latency_ms": round(t.latency_ms, 1),
                    "attempts": t.attempts,
                }
                for t in self.tool_outcomes
            ],
            "decisions": [
                {
                    "step": d.step,
                    "action": d.action.value,
                    "rationale": d.rationale,
                    **({"detail": d.detail} if d.detail else {}),
                }
                for d in self.decisions
            ],
        }
