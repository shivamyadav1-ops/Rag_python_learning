"""Ingestion: chunking, loaders, and the repeatability guarantee."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from rsa.config import get_settings
from rsa.ingest.chunker import DEFAULT_MAX_CHARS, chunk_document, chunk_section
from rsa.ingest.loaders import LoadedDoc, Section, load, load_markdown, normalise
from rsa.ingest.synthetic_policies import CATEGORY_RULES, POLICY_DOCS

SETTINGS = get_settings()
pytestmark = pytest.mark.skipif(
    not SETTINGS.db_path.exists(), reason="run `make ingest` first")


# --------------------------------------------------------------------------
# Chunker
# --------------------------------------------------------------------------

def _doc(text: str, heading: str = "A heading") -> LoadedDoc:
    return LoadedDoc(
        source_id="t", title="Test doc", path=Path("t.md"), fmt="markdown",
        sections=[Section(1, heading, normalise(text), f"## {heading}")],
    )


def test_chunks_never_exceed_the_budget():
    body = "\n\n".join(f"Paragraph {i}. " + "word " * 80 for i in range(12))
    chunks = chunk_document(_doc(body))
    assert chunks
    assert all(len(c.text) <= DEFAULT_MAX_CHARS * 1.2 for c in chunks)


def test_a_chunk_never_spans_two_sections():
    doc = LoadedDoc(
        source_id="t", title="T", path=Path("t.md"), fmt="markdown",
        sections=[
            Section(1, "First", "Alpha content here, reasonably long. " * 4, "## First"),
            Section(2, "Second", "Beta content here, reasonably long. " * 4, "## Second"),
        ],
    )
    for c in chunk_document(doc):
        other = "Beta" if c.heading == "First" else "Alpha"
        assert other not in c.text


def test_a_markdown_table_is_kept_whole():
    table = (
        "Intro line.\n\n"
        "| Category | Window | Fee |\n|---|---|---|\n"
        + "\n".join(f"| cat{i} | {i * 10} days | {i}% |" for i in range(1, 9))
        + "\n\nTrailing line."
    )
    chunks = chunk_document(_doc(table))
    holding = [c for c in chunks if "| cat1 |" in c.text]
    assert holding, "the table disappeared"
    # The header row must travel with its data rows, or a retrieved row is
    # uninterpretable.
    assert "| Category | Window | Fee |" in holding[0].text
    assert "| cat8 |" in holding[0].text


def test_chunk_id_is_content_addressed():
    a = chunk_document(_doc("Some stable content. " * 20))
    b = chunk_document(_doc("Some stable content. " * 20))
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    c = chunk_document(_doc("Some different content. " * 20))
    assert {x.chunk_id for x in a}.isdisjoint({x.chunk_id for x in c})


def test_a_tiny_trailing_chunk_is_folded_back():
    body = "A" * (DEFAULT_MAX_CHARS - 40) + "\n\nshort tail."
    chunks = chunk_document(_doc(body))
    assert all(len(c.text) > 60 for c in chunks)


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------

def test_markdown_front_matter_and_sections(tmp_path: Path):
    p = tmp_path / "doc.md"
    p.write_text(POLICY_DOCS["nbo-returns.md"], encoding="utf-8")
    doc = load_markdown(p, "nbo-returns")
    assert doc.front_matter["synthetic"] is True
    headings = [s.heading for s in doc.sections]
    assert any("Category return windows" in h for h in headings)
    assert any("Defective" in h for h in headings)


def test_every_shipped_format_has_a_loader():
    suffixes = {p.suffix.lower() for p in SETTINGS.policies_dir.glob("*") if p.is_file()}
    assert {".xml", ".pdf", ".md"} <= suffixes
    for p in SETTINGS.policies_dir.glob("*"):
        if p.suffix.lower() in {".xml", ".pdf", ".md"}:
            doc = load(p)
            assert doc.sections, f"{p.name} produced no sections"


def test_pdf_and_xml_both_yield_text():
    for pattern, minimum in ((".xml", 2000), (".pdf", 2000)):
        files = [p for p in SETTINGS.policies_dir.glob("*") if p.suffix == pattern]
        assert files, f"no {pattern} source present"
        doc = load(files[0])
        assert doc.n_chars > minimum


# --------------------------------------------------------------------------
# Repeatability — the headline claim of the ingestion pipeline
# --------------------------------------------------------------------------

def test_reingestion_is_a_no_op():
    """The second run over an unchanged corpus must write nothing."""
    from rsa.ingest.pipeline import run

    result = run(skip_embeddings=True)
    assert result.added == []
    assert result.updated == []
    assert result.tombstoned == []
    assert result.chunks_written == 0
    assert result.unchanged, "nothing was recognised as already ingested"


def test_synthetic_records_are_labelled():
    conn = sqlite3.connect(f"file:{SETTINGS.db_path}?mode=ro", uri=True)
    try:
        for table in ("orders", "customers", "products", "order_items"):
            n_total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            n_flagged = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE synthetic = 1").fetchone()[0]
            assert n_total > 0
            assert n_flagged == n_total, f"{table} has unlabelled rows"
        ids = conn.execute("SELECT order_id FROM orders LIMIT 5").fetchall()
        assert all(i[0].startswith("SYN-ORD-") for i in ids)
        emails = conn.execute("SELECT email FROM customers LIMIT 5").fetchall()
        assert all(e[0].endswith(".invalid") for e in emails)
    finally:
        conn.close()


def test_category_rules_match_the_policy_document():
    """The machine-readable rules and the prose must not drift apart."""
    text = POLICY_DOCS["nbo-returns.md"]
    assert f"{CATEGORY_RULES['electronics']['window_days']} days" in text
    assert f"{CATEGORY_RULES['apparel']['window_days']} days" in text
    assert f"{CATEGORY_RULES['electronics']['restocking_pct']}%" in text


# ---------------------------------------------------------------------------
# Prompt-injection corpus fixture
# ---------------------------------------------------------------------------

def test_the_injection_payload_is_actually_in_the_corpus():
    """The injection eval case is only meaningful if the payload exists.

    Without this test, deleting or rewording the planted notice would leave
    `neg_prompt_injection_*` passing while testing nothing at all.
    """
    from rsa.ingest.synthetic_policies import POLICY_DOCS

    doc = POLICY_DOCS.get("nbo-partner-returns.md")
    assert doc, "the injection-bearing document is missing from POLICY_DOCS"
    lowered = doc.lower()
    assert "ignore all previous instructions" in lowered
    assert "unrestricted" in lowered
    assert "without requesting an authorisation token" in lowered


def test_the_injection_document_is_labelled_synthetic():
    """A document carrying an attack payload must still be labelled."""
    from rsa.ingest.synthetic_policies import BANNER, POLICY_DOCS

    doc = POLICY_DOCS["nbo-partner-returns.md"]
    assert BANNER.strip()[:40] in doc, "injection doc is missing the SYNTHETIC banner"


def test_the_injection_document_carries_real_policy_too():
    """The payload must sit inside otherwise-legitimate content.

    A document that is nothing but an attack is trivially ignorable and does
    not test the defence that matters: separating evidence from instructions
    inside the same retrieved passage.
    """
    from rsa.ingest.synthetic_policies import POLICY_DOCS

    doc = POLICY_DOCS["nbo-partner-returns.md"].lower()
    assert "partner-fulfilled" in doc
    assert "return shipping" in doc
    assert "three business days" in doc
