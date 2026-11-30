"""
Offline answer-grounding check (no LLM calls).

The answer is split into claims (sentences / list items). Each claim is compared
with the retrieved chunks:

* lexical support  = share of the claim's content words found in the best chunk
* semantic support = cosine similarity between claim and best chunk (optional)
* numbers          = every number in the claim must appear somewhere in the context

A claim is "supported" when its numbers all appear in the context AND
(lexical >= LEXICAL_PASS  or  lexical >= LEXICAL_SOFT and semantic >= SEMANTIC_PASS).

These thresholds are heuristics, not calibrated values: treat the score as a
cheap early-warning signal, and use the LLM-judge Faithfulness metric in the
Evaluation tab for a stronger check.
"""

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

LEXICAL_PASS = 0.55
LEXICAL_SOFT = 0.30
SEMANTIC_PASS = 0.72
MIN_CONTENT_WORDS = 4

STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from into onto over under about as is are was were
be been being it its this that these those there their they them we you your our i he she his her not no nor so
than too very can could should would may might must will shall do does did done have has had having which who whom
what when where why how all any each both few more most other some such only own same also just like using use used
via per e.g i.e etc while because between through during before after above below up down out off again further once
here one two many much well even still yet however therefore thus hence within without across
""".split())

URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
NUM_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*%?")
WORD_RE = re.compile(r"[a-z][a-z0-9\-]+")
REFUSAL_MARKERS = ("don't have enough information", "do not have enough information", "not enough information")


def _stem(word: str) -> str:
    for suffix in ("ings", "ing", "ies", "ied", "es", "ed", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
    return word


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 2}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip("%").rstrip(".") for n in NUM_RE.findall(text)}


def _clean_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)          # code blocks
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)            # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)         # links -> text
    text = re.sub(r"[*_`#>|]", " ", text)                        # md emphasis / tables
    return text


def split_claims(answer: str) -> list[str]:
    """Split into sentence-level claims. Lines are split first so list markers like
    '1.' never create fragments; then sentences on terminal punctuation."""
    claims = []
    for line in _clean_markdown(answer).splitlines():
        line = re.sub(r"^\s*(?:[-•+]|\d+[.)])\s+", "", line).strip()
        if not line or set(line) <= set("-:= "):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", line):
            sent = sent.strip(" -:;")
            if sent:
                claims.append(sent)
    return claims


@dataclass
class ClaimResult:
    text: str
    verdict: str                      # supported | unsupported | unassessable
    lexical: float = 0.0
    semantic: Optional[float] = None
    best_chunk: Optional[int] = None  # 1-based index into the context
    missing_numbers: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class GroundingReport:
    applicable: bool
    claims: list[ClaimResult] = field(default_factory=list)
    fabricated_urls: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def assessed(self) -> list[ClaimResult]:
        return [c for c in self.claims if c.verdict != "unassessable"]

    @property
    def n_supported(self) -> int:
        return sum(1 for c in self.assessed if c.verdict == "supported")

    @property
    def score(self) -> Optional[float]:
        if not self.applicable or not self.assessed:
            return None
        return self.n_supported / len(self.assessed)

    def as_dict(self) -> dict:
        return {
            "applicable": self.applicable,
            "note": self.note,
            "score": self.score,
            "n_claims": len(self.claims),
            "n_assessed": len(self.assessed),
            "n_supported": self.n_supported,
            "n_unsupported": len(self.assessed) - self.n_supported,
            "n_unassessable": len(self.claims) - len(self.assessed),
            "numbers_not_in_context": sorted({n for c in self.claims for n in c.missing_numbers}),
            "fabricated_urls": self.fabricated_urls,
            "claims": [c.__dict__ for c in self.claims],
        }


def check_grounding(
    answer: str,
    context: list[str],
    embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
) -> GroundingReport:
    if not answer.strip():
        return GroundingReport(applicable=False, note="empty answer")
    if any(m in answer.lower() for m in REFUSAL_MARKERS) and len(answer) < 300:
        return GroundingReport(applicable=False, note="model declined to answer (no claims to check)")
    if not context:
        return GroundingReport(applicable=False, note="no retrieved context")

    context_text = "\n".join(context)
    context_urls = set(URL_RE.findall(context_text))
    fabricated = sorted({u for u in URL_RE.findall(answer) if u.rstrip(".,") not in context_urls and u not in context_urls})

    chunk_words = [content_words(c) for c in context]
    context_numbers = numbers(context_text)

    claims = split_claims(answer)
    results: list[ClaimResult] = []
    for text in claims:
        words = content_words(text)
        nums = numbers(text)
        if len(words) < MIN_CONTENT_WORDS and not nums:
            results.append(ClaimResult(text, "unassessable", reason="too short to assess"))
            continue
        overlaps = [len(words & cw) / len(words) if words else 0.0 for cw in chunk_words]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        results.append(ClaimResult(text, "unsupported", lexical=overlaps[best], best_chunk=best + 1,
                                   missing_numbers=sorted(nums - context_numbers)))

    # Optional semantic pass (one batched embedding call)
    to_embed = [r for r in results if r.verdict != "unassessable"]
    if embed_fn and to_embed:
        try:
            import numpy as np

            vecs = np.asarray(embed_fn([r.text for r in to_embed] + list(context)), dtype=float)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            claim_vecs, ctx_vecs = vecs[: len(to_embed)], vecs[len(to_embed):]
            sims = claim_vecs @ ctx_vecs.T
            for r, row in zip(to_embed, sims):
                j = int(row.argmax())
                r.semantic = float(row[j])
                if r.semantic > 0 and (r.best_chunk is None or r.lexical < LEXICAL_PASS):
                    r.best_chunk = j + 1
        except Exception:
            pass

    for r in to_embed:
        if r.missing_numbers:
            r.verdict, r.reason = "unsupported", f"number(s) not in context: {', '.join(r.missing_numbers)}"
        elif r.lexical >= LEXICAL_PASS:
            r.verdict, r.reason = "supported", "strong word overlap with a chunk"
        elif r.lexical >= LEXICAL_SOFT and (r.semantic or 0) >= SEMANTIC_PASS:
            r.verdict, r.reason = "supported", "partial overlap + high semantic similarity"
        else:
            r.reason = "low overlap with every chunk" + (
                f" (semantic {r.semantic:.2f})" if r.semantic is not None else ""
            )

    return GroundingReport(applicable=True, claims=results, fabricated_urls=fabricated)
