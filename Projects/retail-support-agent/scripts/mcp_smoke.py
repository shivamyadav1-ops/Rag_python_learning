#!/usr/bin/env python
"""Prove the MCP server works over a real stdio subprocess, outside the agent.

Exercises the happy path, every error code, and the authorisation gate.
Exit code is non-zero if any expectation fails, so it doubles as a CI check.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsa.config import get_settings  # noqa: E402
from rsa.mcp.client import MCPToolClient  # noqa: E402

GREEN, RED, DIM, RESET = "\033[32m", "\033[31m", "\033[2m", "\033[0m"

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    mark = f"{GREEN}PASS{RESET}" if condition else f"{RED}FAIL{RESET}"
    print(f"  [{mark}] {label}")
    if detail:
        print(f"         {DIM}{detail}{RESET}")
    if not condition:
        failures.append(label)


def owner_of(order_id: str) -> tuple[str, str]:
    """The (customer_id, token) of the account holder on an order."""
    conn = sqlite3.connect(f"file:{get_settings().db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT c.customer_id, c.auth_token FROM orders o "
        "JOIN customers c USING(customer_id) WHERE o.order_id = ?",
        (order_id,)).fetchone()
    conn.close()
    return row["customer_id"], row["auth_token"]


def main() -> int:
    os.environ.pop("RSA_FAULT", None)
    print("Connecting to the MCP server over stdio (subprocess)...\n")

    with MCPToolClient() as mcp:
        print(f"Server advertises {len(mcp.tools)} tools:")
        for t in mcp.tools:
            print(f"  - {t.name:24} {t.description.splitlines()[0][:72]}")
        print()

        check("server advertises at least 2 tools", len(mcp.tools) >= 2,
              f"got {len(mcp.tools)}")
        check("every tool publishes an input schema",
              all(t.input_schema.get("properties") is not None for t in mcp.tools))

        print("\n1. Happy path — get_order")
        r = mcp.call("get_order", {"order_id": "SYN-ORD-100001"})
        check("ok", r.ok, json.dumps(r.data["order"], indent=2)[:300] if r.ok else str(r.error))
        if r.ok:
            check("derived days_since_delivery is present",
                  r.data["order"]["days_since_delivery"] == 22,
                  f"days_since_delivery={r.data['order']['days_since_delivery']}")

        print("\n2. Dependent step — get_return_eligibility using the sku from step 1")
        sku = r.data["items"][0]["sku"] if r.ok else "SYN-SKU-4001"
        e = mcp.call("get_return_eligibility", {"order_id": "SYN-ORD-100001", "sku": sku})
        check("ok", e.ok)
        if e.ok:
            check("electronics past 15 days is window_closed",
                  e.data["decision"] == "window_closed",
                  f"decision={e.data['decision']}, window={e.data['window_days']}d, "
                  f"elapsed={e.data['days_since_delivery']}d")
            check("the applied rules are reported",
                  len(e.data["rules_applied"]) >= 2,
                  " | ".join(e.data["rules_applied"])[:260])

        print("\n3. Defect clause overrides final sale")
        d = mcp.call("get_return_eligibility", {"order_id": "SYN-ORD-100006"})
        check("ok", d.ok)
        if d.ok:
            check("damaged clearance item is eligible",
                  d.data["decision"] == "eligible",
                  f"decision={d.data['decision']}, final_sale={d.data['final_sale']}, "
                  f"window={d.data['window_days']}d")

        print("\n4. Validation — malformed order id never reaches the database")
        bad = mcp.call("get_order", {"order_id": "12345"})
        check("rejected with INVALID_INPUT",
              (not bad.ok) and bad.error.code == "INVALID_INPUT",
              f"{bad.error.code}: {bad.error.message}" if bad.error else "")

        print("\n5. Not found — well-formed id that does not exist")
        missing = mcp.call("get_order", {"order_id": "SYN-ORD-999999"})
        check("rejected with NOT_FOUND",
              (not missing.ok) and missing.error.code == "NOT_FOUND",
              f"{missing.error.code}: {missing.error.message}" if missing.error else "")

        print("\n6. Ambiguity — multi-line order with no sku")
        multi = None
        for oid in [f"SYN-ORD-{200001 + i}" for i in range(40)]:
            probe = mcp.call("get_order", {"order_id": oid})
            if probe.ok and len(probe.data["items"]) > 1:
                multi = mcp.call("get_return_eligibility", {"order_id": oid})
                break
        if multi is not None:
            check("asks which sku instead of guessing",
                  (not multi.ok) and multi.error.code == "INVALID_INPUT",
                  f"{multi.error.message}" if multi.error else "")
        else:
            check("found a multi-line order to test", False)

        print("\n7. Authorisation — wrong token discloses nothing")
        cid, token = owner_of("SYN-ORD-100003")
        denied = mcp.call("get_customer_orders",
                          {"customer_id": cid, "auth_token": "syn_tok_wrong"})
        check("rejected with UNAUTHORIZED",
              (not denied.ok) and denied.error.code == "UNAUTHORIZED",
              denied.error.message if denied.error else "")
        check("no account data leaks in the failure", denied.data is None)

        print("\n8. Authorisation — correct token succeeds")
        allowed = mcp.call("get_customer_orders", {"customer_id": cid, "auth_token": token})
        check("ok", allowed.ok,
              f"{allowed.data['count']} orders for {allowed.data['customer']['display_name']}"
              if allowed.ok else str(allowed.error))

        print("\n9. Write path — the owner's own token, but the item is ineligible")
        _, owner1 = owner_of("SYN-ORD-100001")
        blocked = mcp.call("create_return_request", {
            "order_id": "SYN-ORD-100001", "sku": sku,
            "reason": "changed_mind", "auth_token": owner1})
        check("refused with PRECONDITION_FAILED, not UNAUTHORIZED",
              (not blocked.ok) and blocked.error.code == "PRECONDITION_FAILED",
              f"{blocked.error.code}: {blocked.error.message}" if blocked.error else "")

        print("\n9b. Write path — a different customer's token is refused first")
        cross = mcp.call("create_return_request", {
            "order_id": "SYN-ORD-100001", "sku": sku,
            "reason": "changed_mind", "auth_token": token})
        check("refused with UNAUTHORIZED",
              (not cross.ok) and cross.error.code == "UNAUTHORIZED",
              f"{cross.error.code}: {cross.error.message}" if cross.error else "")

        print("\n10. Write path — succeeds for an eligible item by its owner")
        own = mcp.call("get_order", {"order_id": "SYN-ORD-100003"})
        created = mcp.call("create_return_request", {
            "order_id": "SYN-ORD-100003", "sku": own.data["items"][0]["sku"],
            "reason": "wrong_size", "auth_token": token})
        check("ok and an RMA is issued", created.ok and bool(created.data.get("rma")),
              json.dumps(created.data, indent=2)[:300] if created.ok
              else f"{created.error.code}: {created.error.message}")

        print(f"\nTool usage: {json.dumps(mcp.usage_summary(), indent=2)}")

    print("\n11. Fault injection — simulated outage")
    os.environ["RSA_FAULT"] = "tool_down"
    with MCPToolClient(retries=1) as mcp2:
        down = mcp2.call("get_order", {"order_id": "SYN-ORD-100001"})
        check("reported as retryable UPSTREAM_UNAVAILABLE",
              (not down.ok) and down.error.code == "UPSTREAM_UNAVAILABLE"
              and down.error.retryable,
              f"{down.error.message} (retried {mcp2.calls[-1].attempts}x)"
              if down.error else "")
    os.environ.pop("RSA_FAULT", None)

    print()
    if failures:
        print(f"{RED}{len(failures)} check(s) failed:{RESET}")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"{GREEN}All checks passed.{RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
