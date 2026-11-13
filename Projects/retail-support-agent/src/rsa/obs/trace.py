"""Execution tracing.

Every run writes one JSONL file: a flat list of spans with parent links, so a
trace can be replayed as a tree without any external service. Each span carries
its own latency, and LLM spans also carry tokens and cost.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from rsa.config import get_settings


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(slots=True)
class Span:
    span_id: str
    parent_id: str | None
    name: str
    kind: str  # run | llm | tool | retrieval | decision | error
    started_at: str
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    ended_at: str | None = None
    duration_ms: float | None = None
    status: str = "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": None if self.duration_ms is None else round(self.duration_ms, 2),
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    """One tracer per run. Thread-safe append; flushes on close."""

    def __init__(self, run_id: str | None = None, trace_dir: Path | None = None) -> None:
        s = get_settings()
        self.run_id = run_id or f"run_{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"
        base = trace_dir or (s.trace_dir if s.trace_dir.is_absolute() else Path(s._abs(s.trace_dir)))
        base.mkdir(parents=True, exist_ok=True)
        self.path = base / f"{self.run_id}.jsonl"
        self._spans: list[Span] = []
        self._stack: list[str] = []
        self._lock = threading.Lock()
        self._fh = self.path.open("w", encoding="utf-8")

    # -- span lifecycle -----------------------------------------------------
    @contextmanager
    def span(self, name: str, kind: str = "step", **attributes: Any) -> Iterator[Span]:
        sp = Span(
            span_id=uuid.uuid4().hex[:12],
            parent_id=self._stack[-1] if self._stack else None,
            name=name,
            kind=kind,
            started_at=_now_iso(),
            attributes=dict(attributes),
        )
        self._stack.append(sp.span_id)
        t0 = time.perf_counter()
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.attributes["error_type"] = type(exc).__name__
            sp.attributes["error"] = str(exc)[:500]
            raise
        finally:
            sp.duration_ms = (time.perf_counter() - t0) * 1000
            sp.ended_at = _now_iso()
            self._stack.pop()
            self._emit(sp)

    def event(self, message: str, **data: Any) -> None:
        """Attach a point-in-time note to the current span."""
        rec = {"at": _now_iso(), "message": message, **data}
        if self._stack:
            for sp in reversed(self._spans):
                if sp.span_id == self._stack[-1]:
                    sp.events.append(rec)
                    return
        self._write({"run_id": self.run_id, "type": "event", **rec})

    def _emit(self, sp: Span) -> None:
        with self._lock:
            self._spans.append(sp)
        self._write({"run_id": self.run_id, "type": "span", **sp.as_dict()})

    def _write(self, obj: dict[str, Any]) -> None:
        with self._lock:
            self._fh.write(json.dumps(obj, default=str) + "\n")
            self._fh.flush()

    # -- rollups ------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, dict[str, Any]] = {}
        total_cost = 0.0
        total_in = total_out = 0
        for sp in self._spans:
            agg = by_kind.setdefault(sp.kind, {"count": 0, "total_ms": 0.0, "errors": 0})
            agg["count"] += 1
            agg["total_ms"] += sp.duration_ms or 0.0
            if sp.status == "error":
                agg["errors"] += 1
            total_cost += float(sp.attributes.get("cost_usd", 0.0) or 0.0)
            total_in += int(sp.attributes.get("input_tokens", 0) or 0)
            total_out += int(sp.attributes.get("output_tokens", 0) or 0)
        for agg in by_kind.values():
            agg["total_ms"] = round(agg["total_ms"], 2)
        root = next((sp for sp in self._spans if sp.parent_id is None), None)
        return {
            "run_id": self.run_id,
            "trace_file": str(self.path),
            "wall_ms": round(root.duration_ms, 2) if root and root.duration_ms else None,
            "spans": len(self._spans),
            "by_kind": by_kind,
            "tokens": {"input": total_in, "output": total_out},
            "cost_usd": round(total_cost, 6),
        }

    def close(self) -> dict[str, Any]:
        summary = self.summary()
        self._write({"run_id": self.run_id, "type": "summary", **summary})
        self._fh.close()
        return summary


class NullTracer(Tracer):
    """Tracer that keeps spans in memory and writes to os.devnull."""

    def __init__(self) -> None:  # noqa: D107
        self.run_id = "null"
        self.path = Path(os.devnull)
        self._spans = []
        self._stack = []
        self._lock = threading.Lock()
        self._fh = open(os.devnull, "w", encoding="utf-8")
