"""Grounding checker.

The exclusions in the lexical grounder (citations, labels, procedural
sentences, claims too short to assess) each exist to remove a false positive.
Every one of them is a place where a real hallucination could hide, so each is
paired here with a test proving the checker still catches the thing it is
supposed to catch.
"""

from __future__ import annotations

from rsa.retrieval.grounding import LexicalGrounder, split_claims

EVIDENCE = [
    "The electronics return window is 15 days from delivery. A 15% restocking "
    "fee applies once the factory seal is broken.",
    "An item that arrives damaged may be returned within 90 days of delivery, "
    "regardless of category.",
    'Tool get_return_eligibility returned: {"decision": "eligible", '
    '"days_remaining": 42, "estimated_refund": 245.65}',
]


def check(answer: str):
    return LexicalGrounder().check(answer, EVIDENCE)


# --------------------------------------------------------------------------
# It must still catch things
# --------------------------------------------------------------------------

def test_a_wrong_number_is_caught():
    r = check("The electronics return window is 60 days from delivery.")
    assert not r.fully_grounded
    assert "60.0" in r.unsupported[0].unsupported_numbers


def test_a_wrong_fee_is_caught():
    r = check("A 25% restocking fee applies when the seal is broken.")
    assert not r.fully_grounded


def test_an_invented_url_is_caught():
    r = check(
        "You can read the rule on our site "
        "(https://northbayoutfitters.com/policy/returns#section-2)."
    )
    assert not r.fully_grounded
    assert r.as_dict()["fabricated_urls"] == [
        "https://northbayoutfitters.com/policy/returns#section-2"]


def test_an_invented_url_inside_a_procedural_sentence_is_still_caught():
    """The procedural exclusion must not become a hiding place."""
    r = check("Please visit https://example.invalid/returns to start your return.")
    assert not r.fully_grounded
    assert r.as_dict()["fabricated_urls"]


def test_an_unsupported_qualitative_claim_is_caught():
    r = check(
        "Returns are collected from your home by a courier at no cost, and a "
        "replacement is dispatched the same working day without inspection."
    )
    assert not r.fully_grounded


def test_a_long_wrong_claim_is_not_excused_as_short():
    r = check(
        "Perishable food items may be returned within thirty days provided the "
        "packaging has not been opened by the customer."
    )
    assert not r.fully_grounded


# --------------------------------------------------------------------------
# It must not flag things that are not claims
# --------------------------------------------------------------------------

def test_a_citation_line_is_not_a_claim():
    assert not any("Source" in c
                   for c in split_claims("Source: NorthBay Returns Policy, section 3."))
    assert not any("Cited" in c
                   for c in split_claims("**Cited:** Returns Policy §3; FAQ."))


def test_a_bare_parenthetical_citation_is_not_a_claim():
    claims = split_claims("(NorthBay Outfitters Customer Support FAQ — How long?)")
    assert claims == []


def test_a_label_heading_is_not_a_claim():
    assert split_claims("Treat timing thresholds strictly:") == []
    assert split_claims("**Next step:**") == []


def test_a_section_reference_is_not_a_quantity():
    r = check(
        "Returns Policy section 3 states that a damaged item may be returned "
        "within 90 days of delivery regardless of category."
    )
    assert r.fully_grounded, [u.reason for u in r.unsupported]


def test_a_short_verdict_is_reported_as_unassessable_not_unsupported():
    r = check("Yes, you can return it.")
    d = r.as_dict()
    assert d["n_unassessable"] == 1
    assert d["unassessable_claims"] == ["Yes, you can return it."]
    assert r.unsupported == []


def test_a_short_claim_with_a_figure_is_still_checked():
    """Brevity does not excuse a wrong number."""
    r = check("The window is 60 days.")
    assert not r.fully_grounded


def test_a_tool_fact_grounds_a_claim():
    r = check("You have 42 days left to send it back.")
    assert r.fully_grounded, [u.reason for u in r.unsupported]


def test_an_acknowledged_failure_is_procedural():
    r = LexicalGrounder().check(
        "I could not reach the order system, so I cannot confirm those details.",
        ["Tool get_order failed with UPSTREAM_UNAVAILABLE: not responding."],
    )
    assert r.fully_grounded
    assert r.n_procedural >= 1


def test_the_score_ignores_procedural_and_unassessable_claims():
    r = check(
        "Yes, you can return it.\n"
        "The electronics return window is 15 days from delivery.\n"
        "Please let me know if you need anything else."
    )
    assert r.n_claims == 1
    assert r.score == 1.0


def test_a_trailing_parenthetical_citation_on_the_same_line_is_not_a_claim():
    """Bug: paren check only applied to blocks, not to sub-sentences after splitting."""
    r = check(
        "An item that arrives damaged may be returned within 90 days of delivery. "
        "(NorthBay Outfitters Returns Policy, section 3.)"
    )
    assert r.fully_grounded, [u.reason for u in r.unsupported]


def test_an_imperative_contact_sentence_is_procedural():
    """'Contact X to request Y' directs the customer; it asserts nothing."""
    r = LexicalGrounder().check(
        "The electronics return window is 15 days from delivery. "
        "Contact NorthBay Outfitters to request an RMA for your electronics item.",
        EVIDENCE,
    )
    assert r.n_procedural >= 1
    assert r.fully_grounded


def test_a_to_raise_sentence_is_procedural():
    """'To raise the return ...' is an instruction, not a factual claim."""
    r = LexicalGrounder().check(
        "To raise the return and issue an RMA number, please have your order "
        "ID and purchase date ready.",
        EVIDENCE,
    )
    assert r.n_procedural >= 1
    assert r.fully_grounded


def test_a_policy_citation_line_is_not_a_claim():
    """'Policy: NorthBay Outfitters Returns Policy — 2.' is a citation attribution."""
    from rsa.retrieval.grounding import split_claims
    assert split_claims("Policy: NorthBay Outfitters Returns Policy — 2.") == []


def test_imperative_support_actions_are_procedural():
    """'Start the return…', 'Make sure…' instruct; they assert nothing."""
    for sentence in (
        "Start the return through your NorthBay account or contact support.",
        "Make sure the tags are still attached, then start your return.",
        "Begin a claim within 90 days of delivery.",
    ):
        r = LexicalGrounder().check(sentence, EVIDENCE)
        assert r.n_procedural >= 1, sentence
        assert r.fully_grounded, sentence


def test_the_imperative_exclusion_is_anchored_not_a_prefix_match():
    """A factual claim that merely starts with the same verb is still checked.

    Without the object anchor, 'Start…' / 'Ensure…' would become a two-word
    prefix that launders any false statement following it.
    """
    for sentence in (
        "Start of the window is 60 days from the delivery date.",
        "Starting fees are 25% for all electronics returns.",
        "Ensure fees of 40% apply to every opened item.",
    ):
        r = LexicalGrounder().check(sentence, EVIDENCE)
        assert not r.fully_grounded, f"wrongly excused: {sentence}"
