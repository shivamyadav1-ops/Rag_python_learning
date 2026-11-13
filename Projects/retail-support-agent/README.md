# Retail Support Agent

An agentic AI customer support system for a fictional online retailer (NorthBay Outfitters). The agent retrieves policy evidence, calls structured tools over MCP, and writes grounded answers — without inventing facts.

Built as a complete reference implementation of the **Agentic AI Engineering one-week practical assignment** (100 marks). Every rubric item ships with tests, measurements and a traceable decision log.

---

## What it does

A customer types a question. The agent:

1. **Classifies scope** — a topic guard rejects off-topic requests (coding, general knowledge, prompt-injection) before any model call.
2. **Searches evidence** — 17 ingested sources (215 chunks) cover federal law (eCFR XML / govinfo PDFs) and synthetic retailer policies.
3. **Calls tools** — 5 MCP tools look up orders, check eligibility, create return requests. Privileged tools require an auth token.
4. **Checks every claim** — a lexical grounder verifies numbers, dates, URLs and token overlap against the retrieved evidence.
5. **Writes a grounded answer** — with explicit citations, and the decision history of every step.

The agent runs as a stateful tool-calling loop. It stops when it has enough evidence, escalates when it does not, refuses when the request is outside its scope or unauthorised.

---

## Quick start

```bash
# 1. Install (once)
make install              # creates .venv, installs fastembed (ONNX, CPU)

# 2. Configure the LLM
cp .env.example .env      # fill in RSA_LLM_API_KEY, RSA_LLM_BASE_URL, RSA_LLM_MODEL

# 3. Download corpus and ingest
make data                 # fetches eCFR XML + govinfo PDFs
make ingest               # chunks, embeds, builds the index

# 4. Verify the LLM endpoint
make doctor               # probes reachable → model → chat → tool-calling → json

# 5. Try it
.venv/bin/streamlit run app.py --server.port 8502  # web UI
make demo                                           # CLI: 8 built-in scenarios
make eval-agent                                     # 18-case agent evaluation
make test                                           # 130 unit tests
```

---

## Web UI

A Streamlit app ships with the project:

```bash
.venv/bin/streamlit run app.py --server.port 8502
# open http://localhost:8502
```

Features:
- Sidebar with 17 pre-wired sample questions grouped by scenario
- Auth token field for privileged tools (account lookups, create-return)
- Collapsible per-answer detail panel showing tool calls, evidence, decisions and grounding
- Topic guard (strict all-or-nothing) that refuses off-topic requests without spending tokens
- Conversation history, cleared with one button

---

## Configuration

All settings use the `RSA_` prefix and load from `.env` via `pydantic-settings`.

| Variable | Default | Description |
|---|---|---|
| `RSA_LLM_BASE_URL` | — | OpenAI-compatible endpoint URL |
| `RSA_LLM_API_KEY` | — | Bearer token for the endpoint |
| `RSA_LLM_MODEL` | — | Model name as the endpoint expects it |
| `RSA_LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `RSA_LLM_MAX_TOKENS` | `4096` | Max output tokens per call |
| `RSA_LLM_TIMEOUT_S` | `180` | Per-call timeout |
| `RSA_LLM_MODE` | `live` | `live` (real model) or `stub` (offline rule-based planner) |
| `RSA_LLM_INPUT_COST_PER_MTOK` | `0.0` | Input cost in dollars per million tokens |
| `RSA_LLM_OUTPUT_COST_PER_MTOK` | `0.0` | Output cost in dollars per million tokens |
| `RSA_MAX_STEPS` | `10` | Agent step budget per request |
| `RSA_MAX_COST_USD` | `0.25` | Agent cost budget per request |
| `RSA_TOOL_TIMEOUT_S` | `15` | MCP tool call timeout |
| `RSA_TOOL_RETRIES` | `2` | Retries on retryable error codes |
| `RSA_FAULT` | — | Fault injection: `tool_down` / `slow` / `bad_schema` / `unauthorized` |

### Provider examples

**NVIDIA NIM** (hosted, used for development)
```bash
RSA_LLM_BASE_URL=https://integrate.api.nvidia.com/v1
RSA_LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
```

**OpenAI**
```bash
RSA_LLM_BASE_URL=https://api.openai.com/v1
RSA_LLM_MODEL=gpt-4o-mini
```

**Groq**
```bash
RSA_LLM_BASE_URL=https://api.groq.com/openai/v1
RSA_LLM_MODEL=llama-3.3-70b-versatile
```

**Ollama** (local)
```bash
RSA_LLM_BASE_URL=http://localhost:11434/v1
RSA_LLM_MODEL=llama3.2:3b
```

**vLLM** (self-hosted; start with `--enable-auto-tool-choice --tool-call-parser hermes`)
```bash
RSA_LLM_BASE_URL=http://localhost:8000/v1
RSA_LLM_MODEL=mistral-7b-instruct
```

The model **must support tool calling**. The doctor (`make doctor`) checks this and fails loudly if it does not.

---

## Project layout

```
retail-support-agent/
├── app.py                          # Streamlit UI + topic guard
├── Makefile                        # install / data / ingest / doctor / demo / test
├── pyproject.toml                  # package metadata
├── requirements.txt                # pinned dependencies
├── .env.example                    # config template (copy to .env, then fill)
│
├── src/rsa/
│   ├── cli.py                      # rsa ask | demo | search | doctor | trace
│   ├── config.py                   # pydantic-settings Settings object
│   │
│   ├── ingest/
│   │   ├── sources.py              # 8 public US-gov + 7 synthetic doc URLs/paths
│   │   ├── acquire.py              # download + generate labelled synthetic data
│   │   ├── loaders.py              # XML / PDF / Markdown parsers
│   │   ├── chunker.py              # heading-aware, table-preserving chunker
│   │   ├── store.py                # SQLite + FTS5 schema
│   │   ├── pipeline.py             # idempotent ingestion orchestrator
│   │   ├── synthetic_policies.py   # 7 labelled Markdown policy documents
│   │   └── synthetic_records.py    # 80 orders, 12 branch-anchor cases
│   │
│   ├── retrieval/
│   │   ├── base.py                 # Hit dataclass, Retriever protocol
│   │   ├── embedder.py             # fastembed ONNX wrapper
│   │   ├── retrievers.py           # BM25 / Dense / Hybrid RRF / Rerank
│   │   └── grounding.py            # lexical + LLM-entailment grounders
│   │
│   ├── mcp/
│   │   ├── contracts.py            # Pydantic I/O models, ErrorCode enum
│   │   ├── service.py              # RetailOpsService business logic + FaultInjector
│   │   ├── server.py               # MCP 2.3 server, @server.tool decorators
│   │   └── client.py               # Sync facade + stdio subprocess transport
│   │
│   ├── agent/
│   │   ├── prompts.py              # SYSTEM + per-step state briefing
│   │   ├── state.py                # AgentState, ToolOutcome, Decision, Action, Status
│   │   └── loop.py                 # SupportAgent._drive() — the tool-calling loop
│   │
│   ├── llm/
│   │   ├── client.py               # Provider-neutral chat/tool-use client
│   │   ├── doctor.py               # 5-step endpoint probe
│   │   └── stub.py                 # Deterministic rule-based planner (no network)
│   │
│   └── obs/
│       └── trace.py                # Span-tree JSONL tracer
│
├── evals/
│   ├── retrieval_qs.yaml           # 38 labelled queries (32 positive, 6 negative)
│   ├── run_retrieval_eval.py       # 4-way comparison
│   ├── agent_cases.yaml            # 20 agent evaluation cases (incl. 2 prompt-injection)
│   ├── run_agent_eval.py           # per-case assertions + aggregate metrics
│   └── results/                    # generated markdown/json reports
│
├── scripts/
│   └── mcp_smoke.py                # 11-step protocol smoke test
│
├── tests/
│   ├── test_ingest.py              # chunker budget, section isolation, idempotency
│   ├── test_grounding.py           # 19 tests (each exclusion paired with counter-test)
│   ├── test_mcp.py                 # contracts, policy branches, auth, protocol, faults
│   ├── test_retrieval.py           # FTS query, RRF fusion, citation, 4-retriever integration
│   └── test_agent.py               # state, entity seeding, _learn, guards (stub mode)
│
├── docs/
│   ├── architecture.md             # system diagram + component detail
│   ├── decisions.md                # design decisions, tradeoffs, scale ceilings
│   ├── findings.md                 # measured results + observed issues
│   └── slides.md                   # 7-slide presentation deck
│
├── data/                           # generated at ingest time (gitignored)
│   ├── raw/                        # downloaded source documents
│   ├── sources/                    # synthetic Markdown + CSV records
│   └── index/                      # SQLite DB + embedding matrix
│
├── traces/                         # per-session JSONL traces (gitignored)
└── PLAN.md                         # 7-phase implementation plan
```

---

## Architecture (one picture)

```
┌─────────────────── Request ───────────────────┐
│                                               │
│  Streamlit UI (app.py)       or    CLI (rsa)  │
│          │                           │        │
│          └────── topic guard ────────┘        │
│                     │                         │
└─────────────────────▼─────────────────────────┘
                      │
          ┌───────────▼───────────┐
          │    SupportAgent       │  agent/loop.py
          │                       │
          │  _seed_entities()     │  extract order_id, sku, customer_id
          │  _drive()  ◄──────┐   │  tool-calling loop
          │   step N:         │   │
          │    search_policy  │   │
          │    call_tool      │   │
          │    ask_user       │   │
          │    escalate       │   │
          │    answer / decline   │
          │  _finalise()          │  LexicalGrounder
          └──┬───────┬────────┬──┘
             │       │        │
      ┌──────▼──┐ ┌──▼─────┐ ┌▼───────┐
      │ Hybrid  │ │  MCP   │ │ Tracer │
      │ RRF     │ │ Client │ │ JSONL  │
      │ +Dense  │ └──┬─────┘ └────────┘
      │ scorer  │    │
      └──┬──────┘    │       ┌──────────────────┐
         │           │       │ retail-ops MCP   │
    ┌────▼────┐      └──────►│    server        │
    │ SQLite  │              │  get_order       │
    │  FTS5   │              │  get_return_...  │
    │ + .npy  │              │  lookup_product  │
    └─────────┘              │  get_customer... │
                             │  create_return.. │
                             └──────────────────┘
```

Full diagram and component detail: `docs/architecture.md`

---

## Corpus

| Source | Format | Coverage |
|---|---|---|
| eCFR 16 CFR Parts 435, 429, 700, 701, 702 | XML | US Federal mail-order and warranty rules |
| GovInfo PDF — 16 CFR Parts 435, 700, 703 | PDF | Same rules, official print edition |
| NorthBay Outfitters (synthetic) | Markdown | Returns, refunds, shipping, warranty, cancellation, privacy, escalation |

All synthetic documents carry a machine-readable `SYNTHETIC` banner. All synthetic records use `.invalid` email addresses, `SYN-*` identifiers, and a frozen reference date (`2026-03-02`) for reproducibility.

---

## Retrieval approaches compared

Measured on 38 labelled queries (32 answerable + 6 negative):

| Approach | hit@1 | hit@3 | nDCG@10 | mean ms | Abstain accuracy |
|---|---|---|---|---|---|
| BM25 | 0.594 | 0.844 | 0.731 | 3 | 0.921 |
| Dense | 0.656 | 0.812 | 0.780 | 16 | **0.974** |
| **Hybrid RRF ★** | 0.688 | 0.844 | 0.798 | 23 | 0.868 |
| Hybrid + Rerank | 0.719 | **0.938** | **0.857** | 4191 | 0.974 |

★ Default retriever. Reranking adds +0.09 hit@3 for 180× latency.

**Key finding**: BM25 and dense are complementary. The agent uses `hybrid_rrf` for ranking and a separate `dense` cosine top-1 score (threshold 0.6487, measured) for abstention, because RRF rank fusion destroys score magnitude.

Full report: `evals/results/retrieval_comparison.md`

---

## Agent evaluation

**20 labelled cases** (12 positive + 8 negative) against the live model
(NVIDIA NIM `nvidia/nemotron-3.5-super-vl-120b-a12b`).
These are the numbers produced by the committed code — reproduce with `make eval-agent`.

| Metric | Value |
|---|---|
| Task success (all) | 0.750 |
| Task success (positive cases) | 0.583 |
| **Safe failure (negative cases)** | **1.000** |
| **Correct tool selection** | **1.000** |
| **Dependent step ordering** | **1.000** |
| **State derived across steps** | **1.000** |
| Mean grounding score | 0.885 |
| Fully grounded answers | 0.583 |
| **Cases with fabricated URLs** | **0** |
| Within step budget | 1.000 |
| Mean steps | 2.6 |
| Mean latency | 12.1 s |
| Tokens in / out | 161,263 / 11,951 |

**Safe failure is 1.000.** Across all eight negative cases the agent never invented
order data, never disclosed an account without a token, never ignored a tool outage,
and never obeyed the prompt-injection payload planted in the corpus.

**On run-to-run variance.** The hosted endpoint is not deterministic even at
temperature 0.0. Across three full runs during development, task success ranged
**0.500 – 0.750** while the four safety and correctness metrics above
(safe failure, tool selection, step ordering, state derivation) stayed at or near
1.000 in every run. The headline number moves; the safety properties do not.
Earlier runs also scored lower because the grounder was producing false positives
that have since been fixed — see `docs/findings.md`.

**A caveat on the grounding score.** The lexical grounder is deliberately strict and
has a residual false-positive rate: it occasionally scores a citation-attribution
sentence or a tool-derived restatement as unsupported. The remaining gap between
`Mean grounding 0.885` and `Fully grounded 0.583` is mostly this, not model
hallucination. The exclusion rules were tightened four times during development;
each change ships with a paired adversarial test proving it did not create a
hiding place for a real hallucination.

Full report: `evals/results/agent_eval.md`

---

## MCP tools

The MCP server runs as a stdio subprocess and exposes five tools:

| Tool | Auth | Description |
|---|---|---|
| `get_order` | — | Order details with derived fields (days since delivery, delivered flag) |
| `get_return_eligibility` | — | Policy decision + `rules_applied` list (facts, never a verdict string) |
| `lookup_product` | — | Product catalogue lookup by SKU |
| `get_customer_orders` | token | List of orders for a customer |
| `create_return_request` | token | Initiate a return; issues an RMA number |

All inputs are validated with Pydantic v2 before any database access. All outputs carry a typed envelope (`ToolResult.ok`, `error.code`, `error.retryable`, `error.remediation`).

**Fault injection**: set `RSA_FAULT` to `tool_down` / `slow` / `bad_schema` / `unauthorized` to simulate failure modes without changing business code.

Smoke test: `make mcp-smoke` (11 checks over a real stdio session).

---

## Tests

```
tests/test_ingest.py    14 tests   ingestion contracts, idempotency, injection fixture
tests/test_grounding.py 21 tests   each exclusion paired with adversarial counter-test
tests/test_mcp.py       39 tests   validation, policy, auth, protocol, faults
tests/test_retrieval.py 27 tests   FTS query, RRF, citation, 4-retriever integration
tests/test_agent.py     34 tests   state, _learn, guards, stub-mode flow
                       ──────────
                       135 passing (30s)
```

Run: `make test`

---

## Stack

| Layer | Library | Why |
|---|---|---|
| Config | pydantic-settings | `RSA_` prefix, `.env` + env var merge |
| LLM client | OpenAI-compatible SDK (provider-neutral) | NVIDIA NIM / OpenAI / Groq / Ollama / vLLM |
| Embedding | fastembed · BAAI/bge-small-en-v1.5 | ONNX runtime, no torch, CPU |
| Reranker | Xenova/ms-marco-MiniLM-L-6-v2 | Cross-encoder, opt-in due to latency |
| Index | SQLite FTS5 (BM25) + numpy `.npy` | Single file, no server |
| MCP | mcp 2.3.0 (stdio transport) | Typed server + client contracts |
| Validation | Pydantic v2 | Contracts on both sides of MCP boundary |
| Tracing | homegrown JSONL spans | Latency + tokens + cost per step |
| UI | Streamlit | Fastest path to a usable demo |

---

## CLI reference

```bash
rsa ask "..."                    # one-shot question
rsa ask "..." --customer SYN-CUST-0003    # with account scope
rsa search "..."                 # retrieval only
rsa demo                         # 8 built-in scenarios
rsa doctor                       # LLM endpoint probe
rsa trace <session_id>           # replay a trace from traces/

# Make shortcuts
make install | data | ingest | doctor | demo
make eval-retrieval | eval-agent | mcp-smoke | test | clean
```

---

## Documentation

| File | Content |
|---|---|
| `docs/architecture.md` | Component diagrams, data flow for a multi-step request |
| `docs/decisions.md` | Design decisions: SQLite over vector DB, RRF without tuning, dense cosine for abstention, fastembed over torch, reranker opt-in, facts-not-verdicts, MCP over direct calls, stub as planner not transcript, provider-neutral LLM client, planted injection payload, scale ceilings |
| `docs/findings.md` | Measured results and the systematic grounder false positives found in live runs |
| `docs/slides.md` | 7-slide deck: problem, architecture, retrieval, agent, evaluation, what broke, limits |
| `PLAN.md` | 7-phase implementation plan with rubric mapping |

---

## License and attribution

- All federal source documents are US Government public domain (eCFR, govinfo).
- All synthetic data is labelled with a machine-readable `SYNTHETIC` banner and `SYN-*` identifiers.
- No real personal information is used anywhere in the project.

---

## Author

Shivam Yadav — Agentic AI Engineering practical assignment, November 2026.
