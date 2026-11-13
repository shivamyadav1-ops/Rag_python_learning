"""Index storage.

One SQLite file holds everything: chunk text, chunk metadata, an FTS5 index for
BM25, source lineage, and the operational tables the MCP tools read. Embeddings
live beside it in a `.npy` matrix keyed by a saved id list.

The reason for one file rather than a vector service: the whole index is a
single artifact that can be copied, diffed and deleted, there is no daemon to
run before a reviewer can reproduce the results, and FTS5 gives a real BM25
implementation for free. The cost is that it does not scale past one machine —
noted in docs/decisions.md with the migration path.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from rsa.ingest.chunker import Chunk

SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS sources (
    source_id     TEXT PRIMARY KEY,
    path          TEXT NOT NULL,
    fmt           TEXT NOT NULL,
    title         TEXT,
    file_sha256   TEXT NOT NULL,
    bytes         INTEGER,
    synthetic     INTEGER NOT NULL DEFAULT 0,
    authority     TEXT,
    publisher     TEXT,
    licence       TEXT,
    url           TEXT,
    topics        TEXT,
    status        TEXT NOT NULL DEFAULT 'active',
    n_chunks      INTEGER DEFAULT 0,
    ingested_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    doc_title       TEXT,
    heading         TEXT,
    locator         TEXT,
    text            TEXT NOT NULL,
    ordinal         INTEGER,
    part            INTEGER,
    n_parts         INTEGER,
    char_start      INTEGER,
    char_end        INTEGER,
    content_sha256  TEXT NOT NULL,
    metadata        TEXT,
    ingested_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    heading, text, doc_title,
    content='chunks', content_rowid='rowid', tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY, name TEXT, category TEXT, unit_price REAL,
    final_sale INTEGER, warranty_months INTEGER, synthetic INTEGER
);
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY, display_name TEXT, email TEXT,
    tier TEXT, auth_token TEXT, synthetic INTEGER
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, customer_id TEXT, order_date TEXT,
    dispatch_date TEXT, delivery_date TEXT, status TEXT, shipping_method TEXT,
    payment_method TEXT, order_total REAL, shipping_charge REAL,
    signature_required INTEGER, gift INTEGER, synthetic INTEGER
);
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE TABLE IF NOT EXISTS order_items (
    order_id TEXT, line_no INTEGER, sku TEXT, quantity INTEGER,
    unit_price REAL, line_total REAL, condition_reported TEXT,
    packaging_opened INTEGER, final_sale INTEGER, synthetic INTEGER,
    PRIMARY KEY (order_id, line_no)
);
CREATE TABLE IF NOT EXISTS returns (
    return_id TEXT PRIMARY KEY, order_id TEXT, sku TEXT, opened_date TEXT,
    reason TEXT, status TEXT, rma TEXT, refund_amount REAL,
    restocking_fee REAL, notes TEXT, synthetic INTEGER
);
CREATE INDEX IF NOT EXISTS idx_returns_order ON returns(order_id);

CREATE TABLE IF NOT EXISTS dataset_meta (
    key TEXT PRIMARY KEY, value TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if readonly and db_path.exists():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


# ---------------------------------------------------------------------------
# Source / chunk writes
# ---------------------------------------------------------------------------

def get_source_hash(conn: sqlite3.Connection, source_id: str) -> str | None:
    row = conn.execute(
        "SELECT file_sha256 FROM sources WHERE source_id = ? AND status = 'active'",
        (source_id,),
    ).fetchone()
    return row["file_sha256"] if row else None


def replace_source(
    conn: sqlite3.Connection,
    *,
    source_id: str,
    path: str,
    fmt: str,
    title: str,
    file_sha256: str,
    nbytes: int,
    synthetic: bool,
    authority: str,
    publisher: str,
    licence: str,
    url: str | None,
    topics: Sequence[str],
    chunks: Sequence[Chunk],
) -> None:
    """Delete this source's old chunks and insert the new set, atomically."""
    now = _now()
    with conn:
        old = [r["rowid"] for r in conn.execute(
            "SELECT rowid FROM chunks WHERE source_id = ?", (source_id,))]
        for rid in old:
            conn.execute("INSERT INTO chunks_fts(chunks_fts, rowid) VALUES ('delete', ?)", (rid,))
        conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))

        conn.execute(
            """INSERT INTO sources (source_id, path, fmt, title, file_sha256, bytes,
                                    synthetic, authority, publisher, licence, url,
                                    topics, status, n_chunks, ingested_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'active',?,?)
               ON CONFLICT(source_id) DO UPDATE SET
                 path=excluded.path, fmt=excluded.fmt, title=excluded.title,
                 file_sha256=excluded.file_sha256, bytes=excluded.bytes,
                 synthetic=excluded.synthetic, authority=excluded.authority,
                 publisher=excluded.publisher, licence=excluded.licence,
                 url=excluded.url, topics=excluded.topics, status='active',
                 n_chunks=excluded.n_chunks, ingested_at=excluded.ingested_at""",
            (source_id, path, fmt, title, file_sha256, nbytes, int(synthetic), authority,
             publisher, licence, url, json.dumps(list(topics)), len(chunks), now),
        )

        for c in chunks:
            cur = conn.execute(
                """INSERT INTO chunks (chunk_id, source_id, doc_title, heading, locator,
                                       text, ordinal, part, n_parts, char_start, char_end,
                                       content_sha256, metadata, ingested_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (c.chunk_id, c.source_id, c.doc_title, c.heading, c.locator, c.text,
                 c.ordinal, c.part, c.n_parts, c.char_start, c.char_end,
                 c.content_sha256, json.dumps(c.metadata), now),
            )
            conn.execute(
                "INSERT INTO chunks_fts(rowid, heading, text, doc_title) VALUES (?,?,?,?)",
                (cur.lastrowid, c.heading, c.text, c.doc_title),
            )


def tombstone_missing(conn: sqlite3.Connection, present: Sequence[str]) -> list[str]:
    """Mark sources that are no longer on disk, without losing their lineage."""
    rows = conn.execute("SELECT source_id FROM sources WHERE status='active'").fetchall()
    gone = [r["source_id"] for r in rows if r["source_id"] not in set(present)]
    with conn:
        for sid in gone:
            old = [r["rowid"] for r in conn.execute(
                "SELECT rowid FROM chunks WHERE source_id = ?", (sid,))]
            for rid in old:
                conn.execute(
                    "INSERT INTO chunks_fts(chunks_fts, rowid) VALUES ('delete', ?)", (rid,))
            conn.execute("DELETE FROM chunks WHERE source_id = ?", (sid,))
            conn.execute(
                "UPDATE sources SET status='tombstoned', n_chunks=0, ingested_at=? "
                "WHERE source_id = ?", (_now(), sid))
    return gone


# ---------------------------------------------------------------------------
# Operational tables
# ---------------------------------------------------------------------------

_OPS_SPEC: dict[str, tuple[str, list[str], list[str]]] = {
    # table: (source file, columns, integer-ish columns)
    "products": ("products.csv",
                 ["sku", "name", "category", "unit_price", "final_sale",
                  "warranty_months", "synthetic"], ["final_sale", "synthetic"]),
    "customers": ("customers.csv",
                  ["customer_id", "display_name", "email", "tier", "auth_token",
                   "synthetic"], ["synthetic"]),
    "orders": ("orders.csv",
               ["order_id", "customer_id", "order_date", "dispatch_date", "delivery_date",
                "status", "shipping_method", "payment_method", "order_total",
                "shipping_charge", "signature_required", "gift", "synthetic"],
               ["signature_required", "gift", "synthetic"]),
    "order_items": ("order_items.csv",
                    ["order_id", "line_no", "sku", "quantity", "unit_price", "line_total",
                     "condition_reported", "packaging_opened", "final_sale", "synthetic"],
                    ["packaging_opened", "final_sale", "synthetic"]),
}


def _coerce(value: Any, as_int: bool) -> Any:
    if value in ("", None):
        return None
    if as_int:
        if isinstance(value, bool):
            return int(value)
        return int(str(value).strip().lower() in ("1", "true", "yes"))
    return value


def load_operational(conn: sqlite3.Connection, ops_dir: Path) -> dict[str, int]:
    import csv as _csv

    counts: dict[str, int] = {}
    with conn:
        for table, (filename, cols, bool_cols) in _OPS_SPEC.items():
            path = ops_dir / filename
            if not path.exists():
                continue
            conn.execute(f"DELETE FROM {table}")
            with path.open(newline="", encoding="utf-8") as fh:
                rows = list(_csv.DictReader(fh))
            payload = [
                tuple(_coerce(r.get(c), c in bool_cols) for c in cols) for r in rows
            ]
            conn.executemany(
                f"INSERT INTO {table} ({','.join(cols)}) "
                f"VALUES ({','.join('?' * len(cols))})",
                payload,
            )
            counts[table] = len(payload)

        returns_path = ops_dir / "returns.jsonl"
        if returns_path.exists():
            conn.execute("DELETE FROM returns")
            cols = ["return_id", "order_id", "sku", "opened_date", "reason", "status",
                    "rma", "refund_amount", "restocking_fee", "notes", "synthetic"]
            payload = []
            for line in returns_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                payload.append(tuple(
                    _coerce(obj.get(c), c == "synthetic") for c in cols))
            conn.executemany(
                f"INSERT INTO returns ({','.join(cols)}) "
                f"VALUES ({','.join('?' * len(cols))})", payload)
            counts["returns"] = len(payload)

        meta_path = ops_dir / "dataset_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for k in ("reference_date", "seed", "synthetic", "disclaimer"):
                if k in meta:
                    conn.execute(
                        "INSERT INTO dataset_meta(key, value) VALUES (?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (k, json.dumps(meta[k])))
    return counts


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM dataset_meta WHERE key = ?", (key,)).fetchone()
    return json.loads(row["value"]) if row else default


def all_chunks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT c.* , s.synthetic, s.authority, s.fmt, s.topics "
        "FROM chunks c JOIN sources s USING(source_id) "
        "WHERE s.status='active' ORDER BY c.chunk_id"
    ).fetchall()


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    src = conn.execute(
        "SELECT fmt, COUNT(*) n, SUM(n_chunks) chunks FROM sources "
        "WHERE status='active' GROUP BY fmt").fetchall()
    total = conn.execute(
        "SELECT COUNT(*) n, AVG(LENGTH(text)) avg_len, MIN(LENGTH(text)) min_len, "
        "MAX(LENGTH(text)) max_len FROM chunks").fetchone()
    return {
        "by_format": {r["fmt"]: {"sources": r["n"], "chunks": r["chunks"]} for r in src},
        "chunks": total["n"],
        "chunk_chars": {
            "avg": round(total["avg_len"] or 0, 1),
            "min": total["min_len"],
            "max": total["max_len"],
        },
    }
