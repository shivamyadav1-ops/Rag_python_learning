"""Answer grounding.

Retrieval metrics say whether the right evidence came back. They say nothing
about whether the answer actually used it. Grounding is measured separately:
the answer is split into claims, and each claim is checked against the evidence
that was in context when it was written.

Two checkers:

* `LexicalGrounder`  — deterministic, free, offline. Token overlap plus an
  exact check on every number, percentage, money amount and date in the claim.
  Numbers get their own check because the expensive mistakes in this domain are
  numeric: "60 days" where the policy says 15, "10%" where it says 15%.
* `LLMGrounder`      — an entailment judgement per claim. More faithful on
  paraphrase, costs a call, and is itself fallible; it is used to audit the
  lexical scorer rather than to replace it.

The lexical checker runs on every answer; the LLM checker runs in evaluation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

NUMERIC = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\s?%|\b\d+(?:\.\d+)?\b)"
)

#: Section and paragraph references are addresses, not quantities. Without this,
#: a correct citation like "Returns Policy §3" is read as the number 3, and the
#: numeric check then reports the claim as unsupported because no evidence
#: happens to contain a bare 3. Stripped before any number is extracted.
#: Only explicitly marked references are stripped. An earlier version also
#: treated "<number> <Capitalised word>" as a heading reference, which — under
#: IGNORECASE, where [A-Z] matches any letter — silently ate every ordinary
#: figure such as "42 days", so no claim was ever numerically anchored.
SECTION_REF = re.compile(
    r"(?:§+\s*\d+(?:\.\d+)*"
    r"|\b(?:section|paragraph|clause|article|chapter)\s+\d+(?:\.\d+)*"
    r"|\b\d+\s?CFR(?:\s+Part\s+\d+)?)",
    re.IGNORECASE,
)

#: Any URL in an answer must appear verbatim in the evidence. Models readily
#: invent plausible citation links — observed in a live run, which produced
#: `https://northbayoutfitters.com/policy/returns#section-2` for a fictional
#: retailer whose documents contain no URLs at all. A fabricated link is worse
#: than a fabricated sentence: it looks verifiable, so nobody checks it.
URL = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)

#: Markdown emphasis and leading labels, stripped before a claim is classified.
#: Without this, "**Source:** ..." survives list-marker stripping as
#: "*Source:** ..." and no longer looks like a citation line.
MD_NOISE = re.compile(r"(\*{1,3}|_{1,3}|`+)")
LABEL_PREFIX = re.compile(
    r"^\s*(next step|what to do|action|summary|note|reason|answer|result)\s*:\s*",
    re.IGNORECASE,
)

#: A statement about the interaction rather than about the world: an apology, an
#: offer, a next step. There is nothing in the evidence that could support or
#: contradict it, so scoring it as unsupported would understate grounding on
#: exactly the answers that handle failure well. Counted and reported
#: separately rather than silently dropped.
PROCEDURAL = re.compile(
    r"^\s*(?:i (?:could not|cannot|can't|am not able|will|have|do not|don't|am)\b"
    r"|please\b|let me\b|would you\b|if you\b|i'm\b|i am passing\b|sorry\b"
    r"|you can (?:try|contact|reach|initiate|start)\b"
    # Imperative sentences directing the customer to take an action.
    # None of these assert a checkable fact about the world. Each verb is
    # anchored to a support-action object so that an ordinary sentence
    # beginning with the same word ("Start of the window is the delivery
    # date") is still scored as the factual claim it is.
    r"|contact\b|to (?:raise|start|initiate|create|open|submit|process|request)\b"
    r"|initiate\b|to get in touch\b"
    r"|(?:start|begin|raise|submit|open)\s+(?:a|an|the|your)\s+"
    r"(?:return|claim|request|rma|dispute)\b"
    r"|make sure\b|be sure\b|ensure (?:that )?(?:you|the item|your)\b"
    # Conditional offers: "If the item is damaged, let me know ..."
    r"|if\b[^.!?]{0,120}\b(?:let me know|contact|get in touch|reach out|i can)\b)",
    re.IGNORECASE,
)
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
TOKEN = re.compile(r"[a-z0-9$%.]+")

_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "for",
    "and", "or", "in", "on", "at", "it", "this", "that", "you", "your", "we",
    "our", "i", "my", "can", "will", "would", "should", "may", "must", "has",
    "have", "had", "do", "does", "did", "not", "if", "as", "by", "with", "from",
    "but", "so", "than", "then", "there", "their", "they", "which", "what",
}

#: A claim with no content words of its own (a greeting, a transition) cannot
#: be grounded or contradicted, so it is excluded rather than scored as a miss.
MIN_CONTENT_TOKENS = 3


def _tokens(text: str) -> set[str]:
    return {t for t in TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1}


def _numbers(text: str) -> set[str]:
    out = set()
    text = SECTION_REF.sub(" ", text)
    for m in NUMERIC.findall(text):
        norm = m.replace(" ", "").replace(",", "").lstrip("$").rstrip("%")
        try:
            out.add(str(float(norm)))
        except ValueError:
            continue
    return out


#: A citation line names where evidence came from; it asserts nothing about the
#: world, so grounding it against the evidence is a category error. Left in, it
#: also scores badly for a spurious reason: a citation like "Returns Policy §3"
#: contains the number 3, which the numeric check then reports as unsupported.
#: "Policy: NorthBay..." is also a citation attribution, not a factual claim.
CITATION_LINE = re.compile(
    r"^\s*(sources?|citations?|cited|evidence|references?|see also|policy)\s*[:\-—]",
    re.IGNORECASE,
)

#: A claim that is nothing but a parenthesised citation, e.g.
#: "(NorthBay Outfitters Customer Support FAQ — How long until my money is back?)".
#: Same reasoning as CITATION_LINE: it names a source, it asserts nothing.
PAREN_CITATION = re.compile(r"^\s*\(?[^()]*\)?\s*$")

#: A label or sub-heading introducing the sentences that follow, such as
#: "Reason:" or "Treat timing thresholds strictly:". It carries no assertion
#: of its own; whatever it introduces is scored on its own terms.
LABEL_ONLY = re.compile(r"^[^.!?]{0,60}:\s*$")

#: Below this many content words, the overlap ratio is dominated by single
#: tokens and stops being informative: a three-token claim can only score 0,
#: 0.33, 0.67 or 1.0. Short verdicts such as "Yes, you can return it." are
#: therefore reported as lexically unassessable rather than counted as
#: unsupported. Their correctness is asserted elsewhere — the agent evaluation
#: checks the decision against the tool's own `decision` field — so excluding
#: them here loses no coverage, and the count is reported so nothing is hidden.
MIN_ASSESSABLE_TOKENS = 4


def claim_numbers_present(claim: str) -> bool:
    """A short claim carrying a figure is still worth checking numerically."""
    return bool(_numbers(claim))


def split_claims(answer: str) -> list[str]:
    """Sentences, plus list items, which carry claims of their own."""
    claims: list[str] = []
    for block in answer.split("\n"):
        line = block.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•]\s*|^\d+[.)]\s*", "", line)
        line = MD_NOISE.sub("", line).strip()
        if not line or line.startswith("#") or CITATION_LINE.match(line):
            continue
        if LABEL_ONLY.match(line):
            continue
        line = LABEL_PREFIX.sub("", line)
        if not line:
            continue
        stripped = line.strip()
        if (stripped.startswith("(") and stripped.endswith(")")
                and PAREN_CITATION.match(stripped)):
            continue
        for s in SENTENCE.split(line):
            s = s.strip()
            if not s:
                continue
            # A trailing parenthetical citation from a sentence like
            # "You have 90 days. (NorthBay Returns Policy, section 3.)"
            # is a citation regardless of which block it came from.
            if (s.startswith("(") and s.endswith(")")
                    and PAREN_CITATION.match(s)):
                continue
            claims.append(s)
    return [c for c in claims if len(_tokens(c)) >= MIN_CONTENT_TOKENS]


@dataclass
class ClaimVerdict:
    claim: str
    supported: bool
    score: float
    best_evidence: str | None
    reason: str
    unsupported_numbers: list[str] = field(default_factory=list)
    fabricated_urls: list[str] = field(default_factory=list)
    procedural: bool = False
    unassessable: bool = False


@dataclass
class GroundingReport:
    claims: list[ClaimVerdict]
    method: str

    @property
    def substantive(self) -> list[ClaimVerdict]:
        """Claims that assert a checkable fact and are long enough to check."""
        return [c for c in self.claims if not c.procedural and not c.unassessable]

    @property
    def n_claims(self) -> int:
        return len(self.substantive)

    @property
    def n_supported(self) -> int:
        return sum(c.supported for c in self.substantive)

    @property
    def n_procedural(self) -> int:
        return sum(c.procedural for c in self.claims)

    @property
    def n_unassessable(self) -> int:
        return sum(c.unassessable for c in self.claims)

    @property
    def score(self) -> float:
        return self.n_supported / self.n_claims if self.n_claims else 1.0

    @property
    def unsupported(self) -> list[ClaimVerdict]:
        return [c for c in self.substantive if not c.supported]

    @property
    def fully_grounded(self) -> bool:
        return not self.unsupported

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "score": round(self.score, 3),
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "n_procedural": self.n_procedural,
            "n_unassessable": self.n_unassessable,
            "unassessable_claims": [c.claim for c in self.claims if c.unassessable],
            "fully_grounded": self.fully_grounded,
            "fabricated_urls": sorted(
                {u for c in self.claims for u in c.fabricated_urls}),
            "unsupported": [
                {
                    "claim": c.claim,
                    "score": round(c.score, 3),
                    "reason": c.reason,
                    "unsupported_numbers": c.unsupported_numbers,
                    "fabricated_urls": c.fabricated_urls,
                }
                for c in self.unsupported
            ],
        }


class LexicalGrounder:
    """Overlap plus a strict numeric check."""

    method = "lexical"

    def __init__(self, *, overlap_threshold: float = 0.42,
                 anchored_threshold: float = 0.30) -> None:
        self.threshold = overlap_threshold
        # A claim whose every figure appears verbatim in the evidence is already
        # strongly anchored, so it clears on less token overlap. The expensive
        # errors here are numeric, and an exact figure match is far better
        # evidence of grounding than shared vocabulary.
        self.anchored_threshold = anchored_threshold

    def check(self, answer: str, evidence: Sequence[str]) -> GroundingReport:
        ev_tokens = [_tokens(e) for e in evidence]
        ev_numbers: set[str] = set()
        ev_urls: set[str] = set()
        for e in evidence:
            ev_numbers |= _numbers(e)
            ev_urls |= {u.rstrip(".,;") for u in URL.findall(e)}

        verdicts: list[ClaimVerdict] = []
        for claim in split_claims(answer):
            ct = _tokens(claim)
            best, best_i = 0.0, -1
            for i, et in enumerate(ev_tokens):
                if not ct:
                    continue
                cover = len(ct & et) / len(ct)
                if cover > best:
                    best, best_i = cover, i
            best_ev = evidence[best_i] if best_i >= 0 else None

            # Checked before the procedural branch: an invented link inside a
            # harmless-looking "next step" sentence is still an invented link.
            bad_urls = sorted(
                {u.rstrip(".,;") for u in URL.findall(claim)} - ev_urls)
            if bad_urls:
                verdicts.append(
                    ClaimVerdict(
                        claim=claim, supported=False, score=best,
                        best_evidence=best_ev,
                        reason="cites URLs that appear in no evidence: "
                               + ", ".join(bad_urls),
                        fabricated_urls=bad_urls,
                    )
                )
                continue

            if len(ct) < MIN_ASSESSABLE_TOKENS and not claim_numbers_present(claim):
                verdicts.append(
                    ClaimVerdict(
                        claim=claim, supported=True, score=best,
                        best_evidence=best_ev,
                        reason=f"only {len(ct)} content words: too short for token "
                               f"overlap to be meaningful",
                        unassessable=True,
                    )
                )
                continue

            if PROCEDURAL.match(claim):
                verdicts.append(
                    ClaimVerdict(
                        claim=claim, supported=True, score=best, best_evidence=None,
                        reason="procedural statement about the interaction, "
                               "not a factual claim",
                        procedural=True,
                    )
                )
                continue

            claim_numbers = _numbers(claim)
            missing = sorted(claim_numbers - ev_numbers)
            if missing:
                verdicts.append(
                    ClaimVerdict(
                        claim=claim, supported=False, score=best,
                        best_evidence=best_ev,
                        reason=f"numbers not present in any evidence: "
                               f"{', '.join(missing)}",
                        unsupported_numbers=missing,
                    )
                )
                continue

            anchored = bool(claim_numbers)
            cutoff = self.anchored_threshold if anchored else self.threshold
            supported = best >= cutoff
            how = "every figure matches, overlap" if anchored else "token overlap"
            verdicts.append(
                ClaimVerdict(
                    claim=claim, supported=supported, score=best,
                    best_evidence=best_ev,
                    reason=f"{how} {best:.2f} "
                           f"{'>=' if supported else '<'} {cutoff:.2f}",
                )
            )
        return GroundingReport(verdicts, self.method)


JUDGE_SYSTEM = (
    "You check whether a claim is supported by evidence. Answer only with JSON. "
    "A claim is supported when the evidence states it or directly entails it. "
    "A claim is not supported when the evidence is silent on it, or contradicts "
    "it, however plausible the claim sounds. Numbers must match exactly."
)


class LLMGrounder:
    """Per-claim entailment judgement."""

    method = "llm_entailment"

    def __init__(self, client=None) -> None:
        from rsa.llm.client import LLMClient

        self.client = client or LLMClient()

    def check(self, answer: str, evidence: Sequence[str]) -> GroundingReport:
        claims = split_claims(answer)
        if not claims:
            return GroundingReport([], self.method)

        numbered = "\n\n".join(f"[E{i + 1}] {e}" for i, e in enumerate(evidence))
        claim_list = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        prompt = (
            f"EVIDENCE\n{numbered}\n\n"
            f"CLAIMS\n{claim_list}\n\n"
            'Return {"verdicts":[{"n":1,"supported":true,"evidence":"E1",'
            '"reason":"..."}]} with one entry per claim.'
        )
        try:
            data, _ = self.client.chat_json(
                [{"role": "system", "content": JUDGE_SYSTEM},
                 {"role": "user", "content": prompt}]
            )
            raw = {int(v["n"]): v for v in data.get("verdicts", []) if "n" in v}
        except Exception as exc:
            return GroundingReport(
                [ClaimVerdict(c, False, 0.0, None, f"judge unavailable: {exc}")
                 for c in claims],
                self.method + " (unavailable)",
            )

        verdicts = []
        for i, claim in enumerate(claims, start=1):
            v = raw.get(i, {})
            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    supported=bool(v.get("supported", False)),
                    score=1.0 if v.get("supported") else 0.0,
                    best_evidence=v.get("evidence"),
                    reason=str(v.get("reason", "no verdict returned")),
                )
            )
        return GroundingReport(verdicts, self.method)


def check_grounding(answer: str, evidence: Sequence[str], *, use_llm: bool = False):
    grounder = LLMGrounder() if use_llm else LexicalGrounder()
    return grounder.check(answer, evidence)
