# System Architecture

## Overview

The retail support agent is a retrieval-augmented, tool-calling agent. It answers customer support questions by combining evidence from policy documents with live data from structured tools.

```
┌─────────────────────────────────────────────────────────────┐
│                        Customer Request                      │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                     CLI  (rsa/cli.py)                        │
│  rsa ask / rsa demo / rsa search / rsa doctor / rsa trace   │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   SupportAgent  (agent/loop.py)              │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  _seed_entities()   Extract ORDER-ID, SKU, CUST-ID  │    │
│  └───────────────┬─────────────────────────────────────┘    │
│                  │                                           │
│  ┌───────────────▼─────────────────────────────────────┐    │
│  │  _drive() — tool-calling loop                        │    │
│  │                                                      │    │
│  │  LLM selects one action per step:                    │    │
│  │    search_policy(query)  → HybridRetriever           │    │
│  │    call_tool(name, args) → MCPToolClient             │    │
│  │    ask_user(question)    → needs_input               │    │
│  │    escalate(reason)      → escalated                 │    │
│  │    answer(text)          → _finalise()               │    │
│  │    decline(reason, msg)  → refused                   │    │
│  └───────────────┬─────────────────────────────────────┘    │
│                  │                                           │
│  ┌───────────────▼─────────────────────────────────────┐    │
│  │  _finalise()                                         │    │
│  │    LexicalGrounder.check(answer, evidence)           │    │
│  │    Status ← ANSWERED / REFUSED / ESCALATED           │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
          │                              │
          ▼                              ▼
┌─────────────────────┐    ┌────────────────────────────────┐
│   Retrieval layer   │    │        MCP layer               │
│                     │    │                                │
│  HybridRetriever    │    │  MCPToolClient                 │
│    BM25Retriever    │    │    stdio subprocess            │
│    DenseRetriever   │    │      ↕  MCP 2.3.0 protocol     │
│    rrf_fuse()       │    │  RetailOpsService              │
│                     │    │    get_order                   │
│  DenseRetriever     │    │    get_return_eligibility      │
│    (abstention)     │    │    lookup_product              │
│                     │    │    get_customer_orders ⚑       │
│  RerankRetriever    │    │    create_return_request ⚑     │
│    (opt-in)         │    │                                │
└──────────┬──────────┘    └────────────────────────────────┘
           │                              │
           ▼                              ▼
┌──────────────────────┐   ┌─────────────────────────────────┐
│   Index (SQLite)     │   │   Database (SQLite)             │
│                      │   │                                 │
│  chunks              │   │  customers (auth_token)         │
│  chunks_fts (BM25)   │   │  orders                        │
│  sources             │   │  order_items                   │
│                      │   │  returns                       │
│  embeddings (.npy)   │   │  products                      │
└──────────────────────┘   └─────────────────────────────────┘

⚑ = requires auth_token; hidden from tool list when no token supplied
```

## Component detail

### Ingestion pipeline (`rsa/ingest/`)

```
Sources → Loader → Chunker → Store → Embedder
```

- **Sources**: 5 eCFR XML + 3 govinfo PDF (US Federal) + 7 synthetic Markdown
- **Loader**: HTTP download with ETag caching; sha256 content fingerprint for idempotency
- **Chunker**: heading-aware split; tables are kept whole; each chunk carries `source_id`, `heading`, `locator`, `chunk_id` (sha256 of content)
- **Store**: SQLite + FTS5 for BM25; numpy matrix for dense vectors
- Re-running `make ingest` is safe — changed sources are re-indexed, unchanged are skipped

### Retrieval (`rsa/retrieval/`)

Four retrievers share a common `Hit` dataclass:

| Retriever | Key | How it works |
|---|---|---|
| `BM25Retriever` | `bm25` | SQLite FTS5 BM25 score (flipped sign: higher = better) |
| `DenseRetriever` | `dense` | BGE-small-en-v1.5 cosine similarity; ONNX on CPU |
| `HybridRetriever` | `hybrid_rrf` | Reciprocal Rank Fusion over BM25 + Dense |
| `RerankRetriever` | `hybrid_rerank` | Hybrid candidates re-scored by ms-marco cross-encoder |

The agent uses:
- `hybrid_rrf` as the ranking retriever (default: 23 ms, hit@3 0.844)
- `dense` cosine top-1 score as the abstention signal (threshold 0.6487)

The two roles are separated because RRF rank fusion destroys score magnitude. A fused score of 0.03 tells you nothing about whether a question is answerable — but a dense cosine of 0.57 (below threshold) does.

### Agent loop (`rsa/agent/loop.py`)

The loop is a standard tool-calling loop with four guardrails:

1. **Budget guard**: terminates at `max_steps` or `max_cost_usd`
2. **Privilege gate**: `create_return_request` and `get_customer_orders` are hidden unless `auth_token` is set
3. **No-evidence guard**: if nothing was retrieved and no tool succeeded, the agent refuses rather than inventing an answer
4. **Authorisation guard**: if all tool calls returned UNAUTHORIZED and no tool succeeded, the agent refuses without exposing why

### Grounding checker (`rsa/retrieval/grounding.py`)

The checker runs after the LLM writes its answer. Each sentence is classified as:

- **Procedural** — an apology, an instruction, a conditional offer — not a factual claim; counted but not scored
- **Unassessable** — fewer than 4 content words, no figure present — too short for overlap to be meaningful; reported but not scored
- **Citation line** — starts with "Source:", "Policy:", etc. — a reference, not a claim
- **Parenthetical citation** — a whole sentence that is just a source reference in parentheses
- **Fabricated URL** — any `http://` or `https://` URL that does not appear verbatim in any evidence; caught before all other checks
- **Substantive** — everything else; scored by token overlap and exact numeric match

A claim with a correct number clears on 0.30 overlap (a figure match is strong evidence). A claim without numbers needs 0.42 overlap.

### MCP server (`rsa/mcp/`)

```
MCPToolClient (sync facade)
  _LoopThread (asyncio event loop in a daemon thread)
    mcp.ClientSession (stdio transport)
      rsa.mcp.server (subprocess: python -m rsa.mcp.server)
        RetailOpsService (all business logic)
```

- Inputs validated by Pydantic v2 before any database access
- All outputs carry a typed envelope (`ToolResult.ok`, `error.code`, `error.retryable`, `error.remediation`)
- Fault injection via `RSA_FAULT` env var (passed to subprocess via `env=dict(os.environ)`)

### Tracing (`rsa/obs/trace.py`)

A span tree is written to `traces/trace_<session>.jsonl`. Each span records:
- Wall-clock start and duration
- Token usage and cost (input / output / total)
- Status and tool name
- Key attributes

Traces can be read with `rsa trace <session-id>` or inspected directly as JSONL.

## Data flow: a multi-step request

```
"I want to return the GPS unit from order SYN-ORD-100001."

Step 1: search_policy("electronics return window NorthBay Outfitters")
        → 5 chunks from nbo-returns, nbo-refunds
        DenseRetriever top-1 score: 0.75 ≥ 0.6487 (evidence found)

Step 2: call_tool get_order {"order_id": "SYN-ORD-100001"}
        → {"order": {"days_since_delivery": 22, ...},
           "items": [{"category": "electronics", "sku": "SYN-SKU-4001"}]}
        _learn() → entities: {return_decision: None, days_since_delivery: 22}

Step 3: call_tool get_return_eligibility {"order_id": "SYN-ORD-100001"}
        → {"decision": "window_closed", "window_days": 15, ...}
        _learn() → entities: {return_decision: "window_closed", window_days: 15}

Step 4: answer(text)
        _finalise():
          LexicalGrounder.check(answer, [evidence texts + tool data])
          → score 1.00 (every figure in answer appears in evidence)
          status = ANSWERED
```

Total: 4 steps, ~13 s, 0 tokens at non-zero cost (hosted free tier).
