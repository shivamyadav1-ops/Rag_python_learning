"""Shared retrieval types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


@dataclass(slots=True)
class Hit:
    chunk_id: str
    score: float
    rank: int
    text: str
    doc_title: str
    heading: str
    locator: str
    source_id: str
    authority: str = ""
    synthetic: bool = False
    fmt: str = ""
    components: dict[str, float] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        bits = [self.doc_title]
        if self.heading and self.heading != self.doc_title:
            bits.append(self.heading)
        # For a Markdown section the locator is just "## " + the heading, so
        # appending it would repeat what is already there.
        locator = (self.locator or "").strip()
        redundant = (
            locator in ("preamble", "whole document", "")
            or (self.heading and self.heading.strip() in locator)
        )
        if not redundant:
            bits.append(locator)
        return " — ".join(dict.fromkeys(b for b in bits if b))

    def as_evidence(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "citation": self.citation,
            "source_id": self.source_id,
            "authority": self.authority,
            "synthetic": self.synthetic,
            "score": round(self.score, 4),
            "text": self.text,
        }


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5, **kw: Any) -> list[Hit]: ...


def dedupe_by_chunk(hits: Sequence[Hit]) -> list[Hit]:
    seen: set[str] = set()
    out: list[Hit] = []
    for h in hits:
        if h.chunk_id in seen:
            continue
        seen.add(h.chunk_id)
        out.append(h)
    return out
