# Retrieval comparison

- Generated: 2026-11-06 12:59:04
- Embedding model: `BAAI/bge-small-en-v1.5`  ·  Reranker: `Xenova/ms-marco-MiniLM-L-6-v2`
- Query set: 32 answerable + 6 negative

## Ranking quality (answerable queries)

| Approach | hit@1 | hit@3 | hit@5 | MRR@10 | nDCG@10 | mean ms | p95 ms |
|---|---|---|---|---|---|---|---|
| `bm25` | 0.594 | 0.844 | 0.844 | 0.703 | 0.731 | 3 | 5 |
| `dense` | 0.656 | 0.812 | 0.906 | 0.751 | 0.780 | 16 | 20 |
| `hybrid_rrf` | 0.688 | 0.844 | 0.906 | 0.773 | 0.798 | 23 | 28 |
| `hybrid_rerank` | 0.719 | 0.938 | 0.969 | 0.836 | 0.857 | 4191 | 5511 |

## Knowing when to abstain (negative queries)

Best achievable top-1 score threshold separating answerable from unanswerable queries. The agent uses this threshold as its no-evidence guard.

| Approach | threshold | accuracy | answerable kept | negatives rejected | mean top1 (answerable) | mean top1 (negative) |
|---|---|---|---|---|---|---|
| `bm25` | 6.285 | 0.921 | 0.969 | 0.667 | 13.3927 | 6.1487 |
| `dense` | 0.6487 | 0.974 | 1.000 | 0.833 | 0.7526 | 0.5746 |
| `hybrid_rrf` | 0.0283 | 0.868 | 1.000 | 0.167 | 0.0323 | 0.0309 |
| `hybrid_rerank` | -7.2959 | 0.974 | 1.000 | 0.833 | 2.7701 | -9.4477 |

## By query difficulty (hit@3)

| Approach | easy | exact | multi | paraphrase |
|---|---|---|---|---|
| `bm25` | 0.86 | 0.90 | 1.00 | 0.77 |
| `dense` | 0.86 | 0.70 | 1.00 | 0.85 |
| `hybrid_rrf` | 0.86 | 0.70 | 1.00 | 0.92 |
| `hybrid_rerank` | 1.00 | 0.90 | 1.00 | 0.92 |

## Per-query first relevant rank

`-` means no relevant chunk appeared in the top 10.

| Query | `bm25` | `dense` | `hybrid_rrf` | `hybrid_rerank` |
|---|---|---|---|---|
| q01 What is the standard return window? | 1 | 1 | 1 | 1 |
| q02 How many days do I have to return a pair of hiking boots? | 2 | 2 | 1 | 1 |
| q03 Can I return an opened electronics item? | 1 | 1 | 1 | 1 |
| q04 restocking fee percentage for electronics | 3 | 4 | 3 | 2 |
| q05 My jacket arrived ripped. Is it too late to send it back a | 3 | 1 | 1 | 2 |
| q06 Are clearance items returnable? | 1 | 1 | 1 | 1 |
| q07 I was given this as a present and want to send it back. Wh | 1 | 1 | 1 | 1 |
| q08 Do I need an RMA number before shipping a return? | 1 | 1 | 1 | 1 |
| q09 return rules for orders worth more than five hundred dolla | — | 4 | 2 | 1 |
| q10 can I return a half-used can of stove fuel | 2 | 5 | 2 | 4 |
| q11 How long does a refund take to reach my credit card? | 2 | 1 | 2 | 1 |
| q12 Do you refund the original shipping cost? | 1 | 1 | 1 | 1 |
| q13 when is the refund actually issued | 1 | 3 | 1 | 1 |
| q14 Is the restocking fee taken off before or after the refund | 1 | 1 | 1 | 1 |
| q15 I am returning one item out of three. Does that cancel my  | 1 | 1 | 1 | 1 |
| q16 How long does standard delivery take? | 2 | 6 | 3 | 2 |
| q17 free shipping threshold | 2 | — | — | 2 |
| q18 My parcel has not moved in over a week. What now? | 1 | 1 | 1 | 1 |
| q19 What is the cut-off time for same day dispatch? | 1 | 1 | 1 | 1 |
| q20 How long is the warranty on a tent? | — | 2 | 8 | 2 |
| q21 Is wear and tear covered under warranty? | 1 | 1 | 1 | 1 |
| q22 difference between a warranty claim and a return | 1 | 1 | 1 | 1 |
| q23 Can I cancel after the order has shipped? | — | 2 | 5 | 2 |
| q24 How much goodwill credit can an agent give without a super | 1 | 1 | 1 | 1 |
| q25 Someone called asking about their partner's order. Can I t | — | 1 | 1 | 1 |
| q26 what should an agent do when no policy covers the question | 1 | 1 | 1 | 1 |
| q27 What must a seller do if it cannot ship within the promise | 1 | 1 | 1 | 1 |
| q28 thirty day rule mail internet or telephone order merchandi | 1 | 1 | 1 | 1 |
| q29 definition of a prompt refund under federal rule | 3 | 3 | 4 | 2 |
| q30 buyer's right to cancel a door to door sale within three d | 1 | 1 | 1 | 1 |
| q31 what must a written warranty disclose to the consumer | 1 | 1 | 1 | 1 |
| q32 price of the Pathfinder GPS Handheld | — | — | — | — |
