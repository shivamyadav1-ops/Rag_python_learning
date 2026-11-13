# Grounding audit — lexical grader vs LLM entailment judge

- Judge model: `nvidia/nemotron-3.5-super-vl-120b-a12b`
- Cases: 7 positive cases
- Claims the judge returned no verdict for (excluded): 0
- Claims compared: 34 (procedural and unassessable claims excluded — they are outside the score by design)

## Headline

| Metric | Value |
|---|---|
| Agreement rate | 0.794 |
| **Lexical false-positive rate** | **0.059** |
| **Lexical false-negative rate** | **0.147** |

A *false positive* is a claim the lexical grader scored unsupported that the judge accepts — strictness, not hallucination. A *false negative* is a claim the lexical grader waved through that the judge rejects; this is the dangerous class, because it is a hallucination the production path would not catch.

> Judge unavailable on: s1_electronics_fee, s1_gift_return, s1_federal_delay, s2_eligible_with_fee, s2_apparel_still_open

## Suspected false positives (lexical too strict)

**`s2_window_closed_electronics`** — To make a claim, you would need your order number and photographs of the fault (Warranty Policy, section 4).

- lexical: token overlap 0.40 < 0.42
- judge: E6 states that a claim needs the order number and photographs of the fault.

**`s2_consumable_never_returnable`** — This applies regardless of how long it's been since delivery or whether the packaging is opened.

- lexical: token overlap 0.33 < 0.42
- judge: E1 lists consumables as Not returnable with no condition or return window (dashes), and E7 returns not_eligible despite only 4 days since delivery and unopened packaging, showing the bar applies regardless of those factors.


## Suspected false negatives (lexical too lenient)

**`s1_damaged_window`** — This is set out in the NorthBay Outfitters Returns Policy, section 3 ("Defective, damaged or incorrect items").

- lexical: token overlap 0.45 >= 0.42
- judge: The evidence does not mention section 3 or the policy title; it is silent on section numbering.

**`s1_damaged_window`** — The standard 30-day return window in section 1 does not apply to damaged items; section 3's 90-day window governs instead.

- lexical: every figure matches, overlap 0.33 >= 0.30
- judge: The evidence does not label the damaged-items rule as section 3 or state that it governs over section 1; the override relationship is not explicitly stated.

**`s1_refund_timing`** — (NorthBay Outfitters Refunds and Processing Times — 1.

- lexical: every figure matches, overlap 0.33 >= 0.30
- judge: The evidence does not state this.

**`s1_refund_timing`** — (NorthBay Outfitters Refunds and Processing Times — 2.

- lexical: every figure matches, overlap 0.33 >= 0.30
- judge: The evidence does not state this.

**`s1_refund_timing`** — (NorthBay Outfitters Refunds and Processing Times — 2.

- lexical: every figure matches, overlap 0.33 >= 0.30
- judge: The evidence does not state this.


## Reading this

The LLM judge is itself fallible and is not ground truth. This audit bounds the lexical grader's error; it does not eliminate it. Both disagreement sets are printed in full above so they can be read rather than trusted.

Reproduce: `python -m evals.audit_grounding`