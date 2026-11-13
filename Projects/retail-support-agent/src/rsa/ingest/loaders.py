"""Format loaders.

Each loader turns one file into an ordered list of `Section`s. A section is the
smallest unit that still carries a meaningful heading, because the heading is
what makes a retrieved chunk citable ("Returns Policy § 2, Category return
windows") rather than an anonymous block of prose.

Supported: eCFR XML, PDF, Markdown (with YAML front matter), CSV, JSONL.
"""

from __future__ import annotations

import csv
import io
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from lxml import etree

warnings.filterwarnings("ignore", message=".*fontTools.*")


@dataclass(slots=True)
class Section:
    """One addressable region of a document."""

    ordinal: int
    heading: str
    text: str
    locator: str  # human-readable: "p. 3", "§ 435.2", "## 2. Category return windows"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LoadedDoc:
    source_id: str
    title: str
    path: Path
    fmt: str
    sections: list[Section]
    front_matter: dict[str, Any] = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return sum(len(s.text) for s in self.sections)


_WS = re.compile(r"[ \t ]+")
_BLANKS = re.compile(r"\n{3,}")


def normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("—", "—").replace("’", "'")
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


# ---------------------------------------------------------------------------
# eCFR XML
# ---------------------------------------------------------------------------

def _xml_text(el: etree._Element) -> str:
    return normalise("".join(el.itertext()))


def load_ecfr_xml(path: Path, source_id: str) -> LoadedDoc:
    tree = etree.parse(str(path))
    root = tree.getroot()
    part_head = root.find("HEAD")
    part_title = normalise(_xml_text(part_head)) if part_head is not None else source_id

    sections: list[Section] = []
    ordinal = 0

    for auth in root.findall("AUTH"):
        ordinal += 1
        sections.append(
            Section(ordinal, f"{part_title} — Authority", _xml_text(auth), "Authority note")
        )
    for src in root.findall("SOURCE"):
        ordinal += 1
        sections.append(
            Section(ordinal, f"{part_title} — Source", _xml_text(src), "Source note")
        )

    for div in root.iter("DIV8"):
        head_el = div.find("HEAD")
        heading = normalise(_xml_text(head_el)) if head_el is not None else f"§ {div.get('N')}"
        body_parts = [
            _xml_text(child) for child in div if child.tag != "HEAD"
        ]
        body = normalise("\n\n".join(p for p in body_parts if p))
        if not body:
            continue
        ordinal += 1
        sections.append(
            Section(
                ordinal=ordinal,
                heading=heading,
                text=body,
                locator=f"§ {div.get('N')}",
                extra={"cfr_section": div.get("N"), "part": root.get("N")},
            )
        )

    return LoadedDoc(
        source_id=source_id,
        title=part_title,
        path=path,
        fmt="xml",
        sections=sections,
        front_matter={"cfr_part": root.get("N"), "citation": f"16 CFR Part {root.get('N')}"},
    )


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def load_pdf(path: Path, source_id: str) -> LoadedDoc:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    meta_title = (reader.metadata.title if reader.metadata else None) or path.stem
    sections: list[Section] = []
    for i, page in enumerate(reader.pages, start=1):
        text = normalise(page.extract_text() or "")
        if len(text) < 40:
            continue
        # First non-trivial line doubles as the page heading.
        first = next((ln for ln in text.split("\n") if len(ln.strip()) > 8), f"Page {i}")
        sections.append(
            Section(
                ordinal=i,
                heading=first[:120],
                text=text,
                locator=f"p. {i}",
                extra={"page": i, "n_pages": len(reader.pages)},
            )
        )
    return LoadedDoc(
        source_id=source_id,
        title=str(meta_title),
        path=path,
        fmt="pdf",
        sections=sections,
        front_matter={"pages": len(reader.pages)},
    )


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_H2 = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def load_markdown(path: Path, source_id: str) -> LoadedDoc:
    raw = path.read_text(encoding="utf-8")
    front: dict[str, Any] = {}
    m = _FRONT.match(raw)
    if m:
        try:
            front = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            front = {}
        raw = raw[m.end():]

    title = front.get("title") or source_id
    h1 = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
    if h1:
        title = h1.group(1).strip()

    # Split on level-2 headings; the preamble becomes section 0.
    marks = list(_H2.finditer(raw))
    sections: list[Section] = []
    if marks:
        preamble = normalise(raw[: marks[0].start()])
        preamble = re.sub(r"^#\s+.+$", "", preamble, count=1, flags=re.MULTILINE).strip()
        if len(preamble) > 40:
            sections.append(Section(0, f"{title} — overview", preamble, "preamble"))
        for i, mk in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
            heading = mk.group(1).strip()
            body = normalise(raw[mk.end(): end])
            if not body:
                continue
            sections.append(
                Section(
                    ordinal=i + 1,
                    heading=heading,
                    text=body,
                    locator=f"## {heading}",
                )
            )
    else:
        sections.append(Section(0, title, normalise(raw), "whole document"))

    return LoadedDoc(
        source_id=source_id, title=title, path=path, fmt="markdown",
        sections=sections, front_matter=front,
    )


# ---------------------------------------------------------------------------
# CSV / JSONL  (row-oriented; one section per row, rendered as readable text)
# ---------------------------------------------------------------------------

def _row_to_text(row: dict[str, Any]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in row.items() if v not in (None, ""))


def load_csv(path: Path, source_id: str, *, title_cols: tuple[str, ...] = ()) -> LoadedDoc:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sections = []
    for i, row in enumerate(rows, start=1):
        label = " — ".join(str(row[c]) for c in title_cols if c in row) or f"row {i}"
        sections.append(
            Section(i, label, _row_to_text(row), f"row {i}", extra={"row": row})
        )
    return LoadedDoc(
        source_id=source_id, title=path.stem, path=path, fmt="csv",
        sections=sections, front_matter={"columns": list(rows[0]) if rows else []},
    )


def load_jsonl(path: Path, source_id: str, *, title_key: str | None = None) -> LoadedDoc:
    sections = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            label = str(obj.get(title_key, f"record {i}")) if title_key else f"record {i}"
            sections.append(
                Section(i, label, _row_to_text(obj), f"line {i}", extra={"row": obj})
            )
    return LoadedDoc(
        source_id=source_id, title=path.stem, path=path, fmt="jsonl", sections=sections
    )


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

LoaderFn = Callable[[Path, str], LoadedDoc]

_BY_SUFFIX: dict[str, LoaderFn] = {
    ".xml": load_ecfr_xml,
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".csv": load_csv,
    ".jsonl": load_jsonl,
}


class UnsupportedFormat(ValueError):
    pass


def load(path: Path, source_id: str | None = None) -> LoadedDoc:
    fn = _BY_SUFFIX.get(path.suffix.lower())
    if fn is None:
        raise UnsupportedFormat(f"no loader for {path.suffix!r} ({path.name})")
    return fn(path, source_id or path.stem)
