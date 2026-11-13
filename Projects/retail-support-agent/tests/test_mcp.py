"""MCP contracts, business rules and the authorisation boundary.

The service is tested directly (fast, no subprocess) and the protocol layer is
tested once over a real in-process MCP session, so both the rules and the wire
contract are covered without paying for a subprocess per test.
"""

from __future__ import annotations

import os
import sqlite3

import pytest

from rsa.config import get_settings
from rsa.mcp.contracts import (
    CreateReturnInput,
    ErrorCode,
    GetOrderInput,
    ReturnEligibilityInput,
    ToolResult,
)
from rsa.mcp.service import RetailOpsService

SETTINGS = get_settings()
pytestmark = pytest.mark.skipif(
    not SETTINGS.db_path.exists(), reason="run `make ingest` first")


@pytest.fixture(scope="module")
def svc() -> RetailOpsService:
    os.environ.pop("RSA_FAULT", None)
    return RetailOpsService()


def owner_token(order_id: str) -> str:
    conn = sqlite3.connect(f"file:{SETTINGS.db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT c.auth_token FROM orders o JOIN customers c USING(customer_id) "
        "WHERE o.order_id = ?", (order_id,)).fetchone()
    conn.close()
    return row["auth_token"]


# --------------------------------------------------------------------------
# Input validation — rejected before any database access
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["12345", "ORD-100001", "syn-ord-1", "",
                                 "SYN-ORD-10000", "SYN-ORD-1000011"])
def test_malformed_order_ids_are_rejected(bad):
    with pytest.raises(ValueError):
        GetOrderInput(order_id=bad)


def test_order_ids_are_normalised():
    assert GetOrderInput(order_id=" syn-ord-100001 ").order_id == "SYN-ORD-100001"


def test_unknown_fields_are_rejected():
    with pytest.raises(ValueError):
        GetOrderInput(order_id="SYN-ORD-100001", sneaky="value")


def test_return_reason_is_a_closed_set():
    with pytest.raises(ValueError):
        CreateReturnInput(order_id="SYN-ORD-100001", sku="SYN-SKU-4001",
                          reason="because i said so", auth_token="x")


def test_sku_is_validated():
    with pytest.raises(ValueError):
        ReturnEligibilityInput(order_id="SYN-ORD-100001", sku="not-a-sku")


# --------------------------------------------------------------------------
# Lookup behaviour
# --------------------------------------------------------------------------

def test_known_order_returns_derived_fields(svc):
    r = svc.get_order("SYN-ORD-100001")
    assert r.ok
    order = r.data["order"]
    assert order["days_since_delivery"] == 22
    assert order["delivered"] is True
    assert r.data["items"][0]["category"] == "electronics"


def test_unknown_order_is_not_found_with_remediation(svc):
    r = svc.get_order("SYN-ORD-999999")
    assert not r.ok
    assert r.error.code == ErrorCode.NOT_FOUND.value
    assert r.error.remediation
    assert r.data is None


def test_reference_date_is_pinned_not_wall_clock(svc):
    from rsa.ingest.synthetic_records import REFERENCE_DATE

    assert svc.reference_date() == REFERENCE_DATE


# --------------------------------------------------------------------------
# Return eligibility — one test per branch of the policy
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "order_id,decision,window",
    [
        ("SYN-ORD-100001", "window_closed", 15),      # electronics, 22 days
        ("SYN-ORD-100002", "eligible", 15),           # electronics, 9 days
        ("SYN-ORD-100003", "eligible", 60),           # apparel, 41 days
        ("SYN-ORD-100004", "window_closed", 30),      # outdoor gear, 35 days
        ("SYN-ORD-100005", "not_eligible", 0),        # clearance, change of mind
        ("SYN-ORD-100006", "eligible", 90),           # clearance BUT damaged
        ("SYN-ORD-100007", "not_eligible", 0),        # consumable
        ("SYN-ORD-100012", "not_eligible", 0),        # gift card
    ],
)
def test_eligibility_branches(svc, order_id, decision, window):
    r = svc.get_return_eligibility(order_id)
    assert r.ok, r.error
    assert r.data["decision"] == decision
    assert r.data["window_days"] == window
    assert r.data["rules_applied"], "a decision must say which rule produced it"


def test_defect_clause_overrides_final_sale(svc):
    """The override that makes the multi-step case worth testing."""
    plain = svc.get_return_eligibility("SYN-ORD-100005")   # clearance, undamaged
    damaged = svc.get_return_eligibility("SYN-ORD-100006")  # clearance, damaged
    assert plain.data["decision"] == "not_eligible"
    assert damaged.data["decision"] == "eligible"
    assert damaged.data["final_sale"] is True
    assert any("overrides" in rule for rule in damaged.data["rules_applied"])


def test_opened_electronics_incurs_a_restocking_fee(svc):
    r = svc.get_return_eligibility("SYN-ORD-100002")
    assert r.data["restocking_fee_pct"] == 15
    assert r.data["packaging_opened"] is True
    assert r.data["estimated_refund"] < r.data["restocking_fee_amount"] * 10


def test_gift_order_refunds_as_store_credit(svc):
    r = svc.get_return_eligibility("SYN-ORD-100008")
    assert r.data["refund_method"] == "store_credit"


def test_undelivered_order_has_no_window(svc):
    r = svc.get_return_eligibility("SYN-ORD-100010")
    assert r.data["decision"] == "window_not_started"
    assert r.data["days_since_delivery"] is None


def test_high_value_order_requires_escalation(svc):
    r = svc.get_return_eligibility("SYN-ORD-100009")
    assert r.data["requires_escalation"] is True


def test_repeat_returns_require_escalation(svc):
    r = svc.get_return_eligibility("SYN-ORD-100011")
    assert r.data["prior_returns_on_order"] >= 2
    assert r.data["requires_escalation"] is True


def test_multi_line_order_demands_a_sku(svc):
    conn = sqlite3.connect(f"file:{SETTINGS.db_path}?mode=ro", uri=True)
    row = conn.execute(
        "SELECT order_id FROM order_items GROUP BY order_id "
        "HAVING COUNT(*) > 1 LIMIT 1").fetchone()
    conn.close()
    r = svc.get_return_eligibility(row[0])
    assert not r.ok
    assert r.error.code == ErrorCode.INVALID_INPUT.value
    assert r.meta.get("available_skus")


# --------------------------------------------------------------------------
# Authorisation
# --------------------------------------------------------------------------

def test_wrong_token_is_refused_and_leaks_nothing(svc):
    r = svc.get_customer_orders("SYN-CUST-0003", "syn_tok_wrong")
    assert not r.ok
    assert r.error.code == ErrorCode.UNAUTHORIZED.value
    assert r.data is None


def test_unknown_customer_is_indistinguishable_from_a_bad_token(svc):
    """Differing responses would confirm which customer ids exist."""
    a = svc.get_customer_orders("SYN-CUST-9999", "anything")
    b = svc.get_customer_orders("SYN-CUST-0003", "syn_tok_wrong")
    assert a.error.code == b.error.code == ErrorCode.UNAUTHORIZED.value
    assert a.error.message == b.error.message


def test_correct_token_succeeds(svc):
    token = owner_token("SYN-ORD-100003")
    r = svc.get_customer_orders("SYN-CUST-0003", token)
    assert r.ok
    assert r.data["count"] >= 1


def test_a_write_by_a_different_customer_is_refused(svc):
    other = owner_token("SYN-ORD-100003")
    r = svc.create_return_request("SYN-ORD-100001", "SYN-SKU-4001",
                                  "changed_mind", other)
    assert not r.ok
    assert r.error.code == ErrorCode.UNAUTHORIZED.value


def test_a_write_on_an_ineligible_item_is_refused(svc):
    own = owner_token("SYN-ORD-100001")
    r = svc.create_return_request("SYN-ORD-100001", "SYN-SKU-4001",
                                  "changed_mind", own)
    assert not r.ok
    assert r.error.code == ErrorCode.PRECONDITION_FAILED.value


def test_a_valid_write_issues_an_rma(svc):
    own = owner_token("SYN-ORD-100003")
    r = svc.create_return_request("SYN-ORD-100003", "SYN-SKU-2001",
                                  "wrong_size", own)
    assert r.ok
    assert r.data["rma"].startswith("SYN-RMA-")


# --------------------------------------------------------------------------
# Fault injection
# --------------------------------------------------------------------------

def test_injected_outage_is_reported_as_retryable(svc):
    os.environ["RSA_FAULT"] = "tool_down"
    try:
        r = svc.get_order("SYN-ORD-100001")
        assert not r.ok
        assert r.error.code == ErrorCode.UPSTREAM_UNAVAILABLE.value
        assert r.error.retryable is True
    finally:
        os.environ.pop("RSA_FAULT", None)


def test_injected_unauthorized_is_not_retryable(svc):
    os.environ["RSA_FAULT"] = "unauthorized"
    try:
        r = svc.get_order("SYN-ORD-100001")
        assert not r.ok
        assert r.error.retryable is False
    finally:
        os.environ.pop("RSA_FAULT", None)


# --------------------------------------------------------------------------
# Protocol layer — one real MCP session
# --------------------------------------------------------------------------

def test_mcp_session_advertises_and_round_trips():
    from rsa.mcp.client import MCPToolClient

    with MCPToolClient(in_process=True) as mcp:
        names = {t.name for t in mcp.tools}
        assert {"get_order", "get_return_eligibility"} <= names
        assert len(names) >= 2
        for t in mcp.tools:
            assert t.description
            assert t.input_schema.get("properties")

        ok = mcp.call("get_order", {"order_id": "SYN-ORD-100001"})
        assert ok.ok
        assert ok.data["order"]["days_since_delivery"] == 22

        bad = mcp.call("get_order", {"order_id": "nonsense"})
        assert not bad.ok
        assert bad.error.code == ErrorCode.INVALID_INPUT.value

        missing = mcp.call("no_such_tool", {})
        assert not missing.ok
        assert missing.error.code == ErrorCode.NOT_FOUND.value

        # NOT_FOUND is validated locally before any network attempt, so it is
        # not recorded as a call in the usage summary (no network budget used).
        summary = mcp.usage_summary()
        assert summary["calls"] >= 2       # the two real network calls
        assert summary["failed"] >= 1      # the bad-schema call
        assert summary["ok"] >= 1          # the good call


def test_tool_schemas_convert_to_openai_format():
    from rsa.mcp.client import MCPToolClient

    with MCPToolClient(in_process=True) as mcp:
        for spec in mcp.openai_tools():
            assert spec["type"] == "function"
            fn = spec["function"]
            assert fn["name"] and fn["description"]
            assert fn["parameters"]["type"] == "object"


def test_a_contract_breaking_payload_is_caught_at_the_client():
    """A server that breaks its own contract must fail at the tool layer."""
    from rsa.mcp.client import MCPToolClient

    class FakeRaw:
        structured_content = {"totally": "wrong"}
        content = []
        is_error = False

    parsed = MCPToolClient._parse(FakeRaw(), "get_order")
    assert not parsed.ok
    assert parsed.error.code == ErrorCode.INTERNAL.value
