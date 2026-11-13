"""Chunking.

A chunk is the retrieval unit. Three rules shape it:

1. **Never cross a heading.** A chunk belongs to exactly one section, so its
   citation is unambiguous.
2. **Split on paragraph then sentence boundaries**, never mid-word, so a quoted
   span reads as written.
3. **Keep a table whole where it fits.** Markdown tables carry the category
   rules; splitting one leaves a row without its header and the answer becomes
   unciteable.

Every chunk carries the offsets it came from, so a citation can be verified
against the source file at any time.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from rsa.ingest.loaders import LoadedDoc, Section

DEFAULT_MAX_CHARS = 1400
DEFAULT_MIN_CHARS = 180
DEFAULT_OVERLAP = 180

_SENT = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(§\"'])")
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    source_id: str
    doc_title: str
    heading: str
    locator: str
    text: str
    ordinal: int
    part: int
    n_parts: int
    char_start: int
    char_end: int
    content_sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        bits = [self.doc_title]
        if self.heading and self.heading != self.doc_title:
            bits.append(self.heading)
        if self.locator and self.locator not in ("preamble", "whole document"):
            bits.append(self.locator)
        return " — ".join(dict.fromkeys(bits))

    def embedding_text(self) -> str:
        """What actually gets embedded: heading context plus body.

        Prefixing the title and heading lifts recall noticeably on short
        chunks, because a bare table row carries almost no topical signal.
        """
        return f"{self.doc_title}\n{self.heading}\n\n{self.text}"


def _is_table_block(block: str) -> bool:
    lines = [ln for ln in block.split("\n") if ln.strip()]
    return len(lines) >= 2 and sum(bool(_TABLE_LINE.match(ln)) for ln in lines) >= len(lines) - 1


def _split_blocks(text: str) -> list[str]:
    """Paragraph blocks, with consecutive table lines fused into one block."""
    raw = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    out: list[str] = []
    buf: list[str] = []
    for block in raw:
        if _is_table_block(block):
            buf.append(block)
            continue
        if buf:
            out.append("\n".join(buf))
            buf = []
        out.append(block)
    if buf:
        out.append("\n".join(buf))
    return out


def _pack(blocks: list[str], max_chars: int, overlap: int) -> Iterator[str]:
    """Greedily fill chunks up to `max_chars`, carrying `overlap` chars forward."""
    current = ""
    for block in blocks:
        if len(block) > max_chars and not _is_table_block(block):
            # Oversized prose block: break it on sentence boundaries.
            if current:
                yield current
                current = ""
            sentences = _SENT.split(block)
            buf = ""
            for sent in sentences:
                if buf and len(buf) + len(sent) + 1 > max_chars:
                    yield buf
                    buf = (buf[-overlap:] + " " if overlap else "") + sent
                else:
                    buf = f"{buf} {sent}".strip()
            if buf:
                current = buf
            continue

        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                yield current
            current = block
    if current:
        yield current


def chunk_section(
    doc: LoadedDoc,
    section: Section,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    blocks = _split_blocks(section.text)
    pieces = [p for p in _pack(blocks, max_chars, overlap) if p.strip()]

    # Fold a trailing runt back into its predecessor rather than emit a chunk
    # too small to carry meaning on its own.
    if len(pieces) > 1 and len(pieces[-1]) < min_chars:
        pieces[-2] = f"{pieces[-2]}\n\n{pieces[-1]}"
        pieces.pop()

    chunks: list[Chunk] = []
    cursor = 0
    for part, piece in enumerate(pieces, start=1):
        start = section.text.find(piece[:80], cursor)
        if start < 0:
            start = cursor
        end = start + len(piece)
        cursor = max(cursor, end - overlap)
        digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()
        chunk_id = hashlib.sha256(
            f"{doc.source_id}|{section.ordinal}|{part}|{digest}".encode()
        ).hexdigest()[:20]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                source_id=doc.source_id,
                doc_title=doc.title,
                heading=section.heading,
                locator=section.locator,
                text=piece,
                ordinal=section.ordinal,
                part=part,
                n_parts=len(pieces),
                char_start=start,
                char_end=end,
                content_sha256=digest,
                metadata={**section.extra},
            )
        )
    return chunks


def chunk_document(doc: LoadedDoc, **kw: Any) -> list[Chunk]:
    out: list[Chunk] = []
    for section in doc.sections:
        out.extend(chunk_section(doc, section, **kw))
    return out
