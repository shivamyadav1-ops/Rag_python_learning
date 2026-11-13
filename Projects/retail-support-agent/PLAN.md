# Implementation Plan — Agentic Retail Support Resolution System

Tracks the assignment rubric (100 marks). Each phase ends in something runnable.

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done

---

## Phase 0 — Scaffold and configuration  ✅ *(rubric: Engineering judgment)*

- [x] 0.1 Standalone project layout, `pyproject.toml`, pinned `requirements.txt`
- [x] 0.2 `.env.example` config template + `src/rsa/config.py` (pydantic-settings)
- [x] 0.3 Provider-neutral LLM client (`OpenAI`-compatible: base_url + model are config)
- [x] 0.4 `Makefile` targets: `install ingest index eval-retrieval eval-agent demo test`
- [x] 0.5 `.gitignore`, venv bootstrap script

**Exit check:** `make install` succeeds; `python -c "import rsa"` works.

---

## Phase 1 — Data and ingestion  ✅ *(15 marks)*

- [x] 1.1 **Source inventory** `data/sources/manifest.yaml` — for every source: id, title,
      URL, licence, retrieval date, sha256, format, `synthetic: true|false`
- [x] 1.2 Acquire **public policy documents** (openly licensed retail returns / shipping /
      warranty / consumer-rights text) → `data/raw/policies/`
- [x] 1.3 Generate **clearly labelled synthetic operational records** with a seeded script:
      `orders.csv`, `order_items.csv`, `returns.jsonl`, `products.csv`, `customers.csv`.
      Every record carries `synthetic: true` and a `SYNTHETIC-` id prefix.
- [x] 1.4 Loaders for **5 formats**: XML (eCFR), PDF, Markdown, CSV, JSONL — 4 of them
      ingested into the live index (rubric asks ≥2)
- [x] 1.5 Heading-aware chunker; every chunk keeps `source_id, doc_title, section,
      page/line span, char offsets, sha256, ingested_at`
- [x] 1.6 **Repeatable, incremental pipeline**: content-hash manifest → unchanged files are
      skipped, changed files re-chunked, deleted files tombstoned. Re-running is a no-op.
- [x] 1.7 Index store: SQLite (chunks + FTS5) + `.npy` embedding matrix
- [x] 1.8 `ingestion_summary.json` — counts per source/format, chunk stats, timings

**Exit check:** `make ingest` twice in a row — second run reports 0 changes.

---

## Phase 2 — Retrieval and ranking  ✅ *(20 marks)*

- [x] 2.1 **Approach A — lexical**: BM25 (SQLite FTS5 / rank-bm25)
- [x] 2.2 **Approach B — dense**: BGE-small embeddings + cosine, normalised
- [x] 2.3 **Approach C — hybrid**: Reciprocal Rank Fusion over A and B
- [x] 2.4 **Approach D — hybrid + cross-encoder rerank** (bge-reranker-base)
- [x] 2.5 **Labelled eval set** `evals/retrieval_qs.yaml` — ≥30 queries with gold chunk ids,
      including paraphrases, out-of-scope queries and near-miss distractors
- [x] 2.6 Metrics: Recall@k, MRR@10, nDCG@10, mean latency, index size.
      Output a **comparison table** across all four approaches + a written interpretation.
- [x] 2.7 **Grounding check**: answer sentences → supporting chunk; flag unsupported claims.
      Report a per-answer grounding score, not just a retrieval score.

**Exit check:** `make eval-retrieval` prints the four-way comparison table and writes
`evals/results/retrieval_comparison.md`.

---

## Phase 3 — MCP server and client  ✅ *(15 marks)*

- [x] 3.1 MCP server (`mcp` python-sdk, stdio transport) over the synthetic ops data
- [x] 3.2 Tools with strict JSON-Schema I/O contracts (≥2 required; building 5):
      - `get_order(order_id)` → order, items, status, dates, channel
      - `get_return_eligibility(order_id, sku)` → days elapsed, window, eligibility flags
        *(planned as `get_return_window`; renamed because it returns the full
        eligibility fact set and `rules_applied`, not only the window)*
      - `lookup_product(sku | query)` → product attrs, category rules
      - `create_return_request(order_id, sku, reason, auth_token)` → RMA (write path, authz)
      - `get_customer_orders(customer_id, auth_token)` → order list (authz)
- [x] 3.3 Validation: Pydantic models on both sides; typed error envelope
      (`NOT_FOUND`, `INVALID_INPUT`, `UNAUTHORIZED`, `UPSTREAM_UNAVAILABLE`)
- [x] 3.4 Error handling: timeouts, retries with backoff, circuit-break to a degraded answer
- [x] 3.5 MCP client wrapper exposing tools to the agent + a fault-injection switch
      (`RSA_FAULT=tool_down|slow|bad_schema`) so exception paths are demonstrable
- [x] 3.6 Standalone `scripts/mcp_smoke.py` proving the server works outside the agent

**Exit check:** `make mcp-smoke` lists tools and round-trips a call; bad input returns a
structured error, not a stack trace.

---

## Phase 4 — Agent workflow  ✅ *(20 marks)*

- [x] 4.1 Typed **state object** (`AgentState`): request, entities, evidence, tool results,
      open questions, step budget, decisions log, terminal status
- [x] 4.2 **Action selection** — the model picks from a tool surface each turn; no fixed
      chain. Actions: `search_policy`, MCP tools, `ask_user`, `escalate`, `answer`
- [x] 4.3 **Dependent multi-step** path: order id → `get_order` → derive SKU/category/date →
      `get_return_eligibility` → category-specific policy retrieval → eligibility decision →
      next step. Step N's arguments come from step N-1's output.
- [x] 4.4 Guardrails: max steps, max cost, loop/repeat detection, no-evidence → refuse,
      authz check before any write tool
- [x] 4.5 Failure behaviour: tool error → retry → alternate path → honest partial answer
- [x] 4.6 Deterministic replay mode (`RSA_LLM=stub`) so tests do not need network

**Exit check:** `make demo` runs all three required scenarios end to end.

---

## Phase 5 — Testing and observability  ✅ *(15 marks)*

- [x] 5.1 Tracing: span tree per run → `traces/<run_id>.jsonl` (step, tool, args, latency,
      tokens, cost, decision rationale)
- [x] 5.2 Cost/latency accounting per model call; per-run and aggregate rollup
- [x] 5.3 `evals/agent_cases.yaml` — expected evidence **and** expected outcome per case
- [x] 5.4 **Agent metrics, separate from retrieval**: task success, correct-tool-selection,
      step efficiency, grounded-answer rate, safe-refusal rate
- [x] 5.5 **Negative cases**: unknown order id, malformed id, policy gap, MCP server down,
      slow tool, unauthorised customer-data access, prompt-injection in a document
- [x] 5.6 `pytest` suite: unit (chunker, validators, RRF), integration (MCP), e2e (scenarios)
- [x] 5.7 `evals/results/` committed with a reproducible run command

**Exit check:** `make test` green; `make eval-agent` writes a scored report.

---

## Phase 6 — Packaging and presentation  ✅ *(5 marks + judgment)*

- [x] 6.1 `README.md`: setup, config template, run steps, model/dependency record
- [x] 6.2 `docs/architecture.md` + architecture diagram
- [x] 6.3 `docs/decisions.md`: stack choices, advantages, **limitations**, tradeoffs
- [x] 6.4 `docs/slides.md` — 5–7 slides
- [x] 6.5 `docs/findings.md`: measured results, what failed, what I would change

---

## Required scenarios → where they are proven

| Scenario | Implementation | Test |
|---|---|---|
| 1. Knowledge query + evidence | `search_policy` + citation renderer | `agent_cases.yaml::s1_*` |
| 2. Multi-step return resolution | Phase 4.3 dependent chain | `agent_cases.yaml::s2_*` |
| 3. Exceptions (≥2) | Phase 5.5 — 7 negative cases | `agent_cases.yaml::neg_*` |

## Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.13 | Ecosystem; matches existing env |
| LLM | OpenAI-compatible client, model via config | Provider is a config value, not a rewrite |
| Embeddings | `fastembed` (ONNX) BGE-small (local) | Free, offline, reproducible eval; no torch dependency |
| Lexical | SQLite FTS5 BM25 | Zero-service, same file as metadata |
| Store | SQLite + numpy | No daemon; whole index is one artifact |
| MCP | official `mcp` python-sdk, stdio | Spec-compliant; required by assignment |
| Validation | Pydantic v2 | Shared contracts across MCP boundary |
| Tests | pytest | Standard |
