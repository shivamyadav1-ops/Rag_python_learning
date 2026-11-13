"""The ingestion pipeline.

Repeatable by construction: each source's file sha256 is stored with its
chunks, so a second run over an unchanged corpus does no work and reports zero
changes. A changed file is re-chunked and re-embedded on its own; a deleted
file is tombstoned rather than silently dropped, so lineage survives.

    acquire → load → chunk → store (SQLite + FTS5) → embed → summary
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rsa.config import get_settings
from rsa.ingest import store
from rsa.ingest.acquire import sha256_file
from rsa.ingest.chunker import chunk_document
from rsa.ingest.loaders import UnsupportedFormat, load

#: Operational records are served by the MCP tools, not by document retrieval.
#: `products.csv` is the exception: product information is a knowledge question
#: the agent must be able to answer from evidence, so it is indexed too.
INDEXED_OPS_FILES = {"products.csv"}


@dataclass
class IngestResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    tombstoned: list[str] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)
    chunks_written: int = 0
    embeddings_written: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    ops_counts: dict[str, int] = field(default_factory=dict)
    embedder: str = ""

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.tombstoned)

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "changed": self.changed,
            "counts": {
                "added": len(self.added),
                "updated": len(self.updated),
                "unchanged": len(self.unchanged),
                "tombstoned": len(self.tombstoned),
                "failed": len(self.failed),
                "chunks_written": self.chunks_written,
                "embeddings_written": self.embeddings_written,
            },
            "added": self.added,
            "updated": self.updated,
            "tombstoned": self.tombstoned,
            "failed": self.failed,
            "embedder": self.embedder,
            "operational_tables": self.ops_counts,
            "index": self.stats,
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }


def _manifest_index(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.exists():
        return {}
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    return {e["source_id"]: e for e in data.get("sources", [])}


def _discover(settings) -> list[tuple[Path, str]]:
    """Files to index, as (path, source_id)."""
    found: list[tuple[Path, str]] = []
    for p in sorted(settings.policies_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in {".xml", ".pdf", ".md", ".markdown"}:
            found.append((p, p.stem))
    for name in sorted(INDEXED_OPS_FILES):
        p = settings.ops_dir / name
        if p.exists():
            found.append((p, f"ops-{p.stem}"))
    return found


def run(*, force: bool = False, skip_embeddings: bool = False) -> IngestResult:
    s = get_settings()
    s.ensure_dirs()
    result = IngestResult()
    manifest = _manifest_index(s.manifest_path)

    t_all = time.perf_counter()
    with store.connect(s.db_path) as conn:
        store.init_schema(conn)

        # ---- documents ---------------------------------------------------
        t0 = time.perf_counter()
        discovered = _discover(s)
        for path, source_id in discovered:
            try:
                file_hash = sha256_file(path)
                known = store.get_source_hash(conn, source_id)
                if known == file_hash and not force:
                    result.unchanged.append(source_id)
                    continue

                doc = load(path, source_id)
                chunks = chunk_document(doc)
                if not chunks:
                    result.failed.append({"source_id": source_id, "error": "no chunks produced"})
                    continue

                meta = manifest.get(source_id, {})
                store.replace_source(
                    conn,
                    source_id=source_id,
                    path=str(path),
                    fmt=doc.fmt,
                    title=doc.title,
                    file_sha256=file_hash,
                    nbytes=path.stat().st_size,
                    synthetic=bool(meta.get("synthetic", path.suffix == ".md")),
                    authority=meta.get("authority", "unknown"),
                    publisher=meta.get("publisher", ""),
                    licence=meta.get("licence", ""),
                    url=meta.get("url"),
                    topics=meta.get("topics", []),
                    chunks=chunks,
                )
                result.chunks_written += len(chunks)
                (result.updated if known else result.added).append(source_id)
            except (UnsupportedFormat, OSError, ValueError) as exc:
                result.failed.append(
                    {"source_id": source_id, "error": f"{type(exc).__name__}: {exc}"})

        result.tombstoned = store.tombstone_missing(conn, [sid for _, sid in discovered])
        result.timings_ms["documents"] = (time.perf_counter() - t0) * 1000

        # ---- operational tables ------------------------------------------
        t0 = time.perf_counter()
        result.ops_counts = store.load_operational(conn, s.ops_dir)
        result.timings_ms["operational"] = (time.perf_counter() - t0) * 1000

        result.stats = store.stats(conn)
        rows = store.all_chunks(conn)

    # ---- embeddings --------------------------------------------------------
    t0 = time.perf_counter()
    if skip_embeddings:
        result.embedder = "skipped"
    else:
        result.embedder, result.embeddings_written = _build_embeddings(
            rows, s, rebuild=result.changed or force
        )
    result.timings_ms["embeddings"] = (time.perf_counter() - t0) * 1000
    result.timings_ms["total"] = (time.perf_counter() - t_all) * 1000

    s.ingestion_summary_path.write_text(
        json.dumps(result.as_dict(), indent=2), encoding="utf-8")
    return result


def _build_embeddings(rows, settings, *, rebuild: bool) -> tuple[str, int]:
    """Embed every chunk, reusing vectors for chunks whose id has not changed.

    A chunk id is derived from its content hash, so an unchanged chunk keeps its
    id and its vector is carried over rather than recomputed.
    """
    from rsa.retrieval.embedder import get_embedder

    ids = [r["chunk_id"] for r in rows]
    if not ids:
        return "none", 0

    embedder = get_embedder()
    existing: dict[str, np.ndarray] = {}
    if (
        not rebuild
        and settings.embeddings_path.exists()
        and settings.embedding_ids_path.exists()
    ):
        try:
            old_ids = json.loads(settings.embedding_ids_path.read_text())
            old_matrix = np.load(settings.embeddings_path)
            if len(old_ids) == old_matrix.shape[0]:
                existing = dict(zip(old_ids, old_matrix))
        except (ValueError, OSError, json.JSONDecodeError):
            existing = {}
    elif settings.embeddings_path.exists() and not rebuild:
        existing = {}
    else:
        # A rebuild still reuses per-chunk vectors where the chunk is identical.
        if settings.embeddings_path.exists() and settings.embedding_ids_path.exists():
            try:
                old_ids = json.loads(settings.embedding_ids_path.read_text())
                old_matrix = np.load(settings.embeddings_path)
                if len(old_ids) == old_matrix.shape[0]:
                    existing = dict(zip(old_ids, old_matrix))
            except (ValueError, OSError, json.JSONDecodeError):
                existing = {}

    todo = [i for i, cid in enumerate(ids) if cid not in existing]
    if todo:
        texts = [
            f"{rows[i]['doc_title']}\n{rows[i]['heading']}\n\n{rows[i]['text']}"
            for i in todo
        ]
        vectors = embedder.encode(texts)
        for slot, i in enumerate(todo):
            existing[ids[i]] = vectors[slot]

    matrix = np.vstack([existing[cid] for cid in ids]).astype(np.float32)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    np.save(settings.embeddings_path, matrix)
    settings.embedding_ids_path.write_text(json.dumps(ids), encoding="utf-8")
    return f"{embedder.name} (dim={embedder.dim})", len(todo)


def main() -> None:  # pragma: no cover
    res = run()
    print(json.dumps(res.as_dict(), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
