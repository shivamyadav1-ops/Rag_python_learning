"""Business logic behind the MCP tools.

Deliberately free of any MCP import, so it is unit-testable on its own and the
transport can change without touching the rules.

A design point worth stating: `get_return_eligibility` returns the *facts and
the rule it applied*, never a customer-facing verdict sentence. The agent still
has to retrieve and cite the policy document. That split is what stops the tool
from quietly becoming the source of truth for policy, and it is what makes the
agent's citations verifiable against the corpus rather than against a function.
"""

from __future__ import annotations

import os
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from rsa.config import get_settings
from rsa.ingest.synthetic_policies import (
    CATEGORY_RULES,
    DEFECT_WINDOW_DAYS,
    GOODWILL_LIMIT_USD,
    SIGNATURE_THRESHOLD_USD,
)
from rsa.mcp.contracts import ErrorCode, ToolResult

DEFECT_CONDITIONS = {"arrived_damaged", "defective", "wrong_item_sent"}
DEFECT_REASONS = DEFECT_CONDITIONS


class FaultInjector:
    """Makes the exception paths demonstrable on demand.

    Set `RSA_FAULT` to one of `tool_down`, `slow`, `bad_schema`, `unauthorized`.
    Without it this is inert, so the same code serves the demo and the happy path.
    """

    @staticmethod
    def mode() -> str:
        return (os.environ.get("RSA_FAULT") or get_settings().fault or "").strip()

    @classmethod
    def maybe(cls, tool: str) -> ToolResult | None:
        mode = cls.mode()
        if not mode:
            return None
        if mode == "tool_down":
            return ToolResult.failure(
                ErrorCode.UPSTREAM_UNAVAILABLE,
                f"the order management system is not responding (tool={tool})",
                remediation="Retry shortly, or answer from policy evidence alone "
                            "and say the order details could not be confirmed.",
                injected_fault=mode,
            )
        if mode == "slow":
            time.sleep(min(get_settings().tool_timeout_s + 2, 20))
            return ToolResult.failure(
                ErrorCode.TIMEOUT,
                f"{tool} exceeded the {get_settings().tool_timeout_s}s budget",
                remediation="Retry once, then proceed without operational detail.",
                injected_fault=mode,
            )
        if mode == "bad_schema":
            return ToolResult(
                ok=True,
                data={"unexpected": "payload", "order": None},
                meta={"injected_fault": mode},
            )
        if mode == "unauthorized":
            return ToolResult.failure(
                ErrorCode.UNAUTHORIZED,
                "the supplied token is not valid for this account",
                remediation="Ask the customer to sign in again. Disclose nothing "
                            "about the order, including whether it exists.",
                injected_fault=mode,
            )
        return None


@dataclass(slots=True)
class _Ctx:
    conn: sqlite3.Connection
    reference_date: date


class RetailOpsService:
    """Read/write access to the synthetic operational dataset."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_settings().db_path
        self._reference_date: date | None = None

    # -- plumbing ----------------------------------------------------------
    def _ctx(self) -> _Ctx:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"no index at {self.db_path}; run `make ingest` first")
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return _Ctx(conn, self.reference_date())

    def reference_date(self) -> date:
        """The dataset's 'today'. Pinned, so day arithmetic is reproducible."""
        if self._reference_date is None:
            try:
                conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT value FROM dataset_meta WHERE key='reference_date'"
                ).fetchone()
                conn.close()
                raw = (row["value"] if row else "").strip('"') if row else ""
                self._reference_date = (
                    datetime.fromisoformat(raw).date() if raw else date.today()
                )
            except (sqlite3.Error, ValueError, OSError):
                self._reference_date = date.today()
        return self._reference_date

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    # -- tool 1: get_order -------------------------------------------------
    def get_order(self, order_id: str) -> ToolResult:
        injected = FaultInjector.maybe("get_order")
        if injected:
            return injected
        ctx = self._ctx()
        try:
            order = ctx.conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
            if order is None:
                return ToolResult.failure(
                    ErrorCode.NOT_FOUND,
                    f"no order {order_id} exists",
                    field="order_id",
                    remediation="Ask the customer to re-read the order number from "
                                "their confirmation email. Do not guess a nearby id.",
                )
            items = ctx.conn.execute(
                "SELECT i.*, p.name, p.category, p.warranty_months "
                "FROM order_items i LEFT JOIN products p USING(sku) "
                "WHERE i.order_id = ? ORDER BY i.line_no", (order_id,)).fetchall()
            prior = ctx.conn.execute(
                "SELECT COUNT(*) n FROM returns WHERE order_id = ?",
                (order_id,)).fetchone()["n"]

            o = dict(order)
            days = self._days_since_delivery(o.get("delivery_date"), ctx.reference_date)
            return ToolResult.success(
                {
                    "order": {
                        **o,
                        "signature_required": bool(o["signature_required"]),
                        "gift": bool(o["gift"]),
                        "days_since_delivery": days,
                        "delivered": o["status"] == "delivered",
                    },
                    "items": [
                        {
                            **dict(i),
                            "packaging_opened": bool(i["packaging_opened"]),
                            "final_sale": bool(i["final_sale"]),
                        }
                        for i in items
                    ],
                    "prior_returns_on_order": prior,
                },
                reference_date=ctx.reference_date.isoformat(),
                data_class="synthetic",
            )
        finally:
            ctx.conn.close()

    @staticmethod
    def _days_since_delivery(delivery: str | None, today: date) -> int | None:
        if not delivery:
            return None
        try:
            return (today - datetime.fromisoformat(delivery).date()).days
        except ValueError:
            return None

    # -- tool 2: get_return_eligibility ------------------------------------
    def get_return_eligibility(self, order_id: str, sku: str | None = None) -> ToolResult:
        injected = FaultInjector.maybe("get_return_eligibility")
        if injected:
            return injected

        base = self.get_order(order_id)
        if not base.ok:
            return base
        assert base.data is not None
        order = base.data["order"]
        items = base.data["items"]
        prior_returns = base.data["prior_returns_on_order"]

        if sku is None:
            if len(items) != 1:
                return ToolResult.failure(
                    ErrorCode.INVALID_INPUT,
                    f"order {order_id} has {len(items)} lines; sku is required "
                    f"to say which one is being returned",
                    field="sku",
                    remediation="Ask the customer which item, or call get_order "
                                "first and pick the sku from the items list.",
                    available_skus=[i["sku"] for i in items],
                )
            item = items[0]
        else:
            item = next((i for i in items if i["sku"] == sku), None)
            if item is None:
                return ToolResult.failure(
                    ErrorCode.NOT_FOUND,
                    f"sku {sku} is not on order {order_id}",
                    field="sku",
                    remediation="Check the sku against the order's item list.",
                    available_skus=[i["sku"] for i in items],
                )

        rules_applied: list[str] = []
        flags: list[str] = []
        category = item.get("category") or "unknown"
        cat_rule = CATEGORY_RULES.get(category)
        days = order["days_since_delivery"]
        is_defect = item["condition_reported"] in DEFECT_CONDITIONS

        # -- not delivered: no window has opened ---------------------------
        if order["status"] != "delivered" or days is None:
            return ToolResult.success(
                {
                    "decision": "window_not_started",
                    "order_id": order_id,
                    "sku": item["sku"],
                    "category": category,
                    "order_status": order["status"],
                    "days_since_delivery": None,
                    "window_days": None,
                    "days_remaining": None,
                    "restocking_fee_pct": 0,
                    "refund_method": "original_payment",
                    "requires_escalation": False,
                    "rules_applied": [
                        "Returns Policy §1: the return window starts on the "
                        "delivery date, and this order is not delivered."
                    ],
                    "flags": ["not_delivered"],
                    "policy_topics": ["returns", "cancellation", "shipping"],
                },
                reference_date=self.reference_date().isoformat(),
                data_class="synthetic",
            )

        # -- defect path overrides category and final sale -----------------
        if is_defect:
            window = DEFECT_WINDOW_DAYS
            rules_applied.append(
                f"Returns Policy §3: an item reported as "
                f"'{item['condition_reported']}' is returnable within "
                f"{DEFECT_WINDOW_DAYS} days of delivery, in any category, with no "
                f"restocking fee and return shipping paid."
            )
            if item["final_sale"]:
                rules_applied.append(
                    "Returns Policy §3 overrides the final-sale exclusion in §2 "
                    "where the item arrived damaged or defective."
                )
            restocking_pct = 0
            returnable_by_category = True
        else:
            if item["final_sale"]:
                return self._decision(
                    "not_eligible", order_id, item, category, days,
                    window=0, restocking_pct=0, order=order,
                    rules_applied=[
                        "Returns Policy §2: clearance and final-sale items are not "
                        "returnable.",
                        "Returns Policy §3 does not apply: the item was not reported "
                        "damaged, defective or incorrect.",
                    ],
                    flags=["final_sale"],
                    escalate=False,
                    topics=["returns"],
                )
            if cat_rule is None:
                return ToolResult.failure(
                    ErrorCode.PRECONDITION_FAILED,
                    f"no return rule is defined for category {category!r}",
                    remediation="Escalate: the category is outside the written "
                                "policy, so an agent must not infer a window.",
                    order_id=order_id, sku=item["sku"],
                )
            if not cat_rule["returnable"]:
                return self._decision(
                    "not_eligible", order_id, item, category, days,
                    window=0, restocking_pct=0, order=order,
                    rules_applied=[
                        f"Returns Policy §2: items in the {category} category are "
                        f"not returnable."
                    ],
                    flags=["category_not_returnable"],
                    escalate=False,
                    topics=["returns"],
                )
            window = int(cat_rule["window_days"])
            restocking_pct = 0
            rules_applied.append(
                f"Returns Policy §2: the {category} window is {window} days from "
                f"delivery; condition required: {cat_rule['condition']}."
            )
            if cat_rule["restocking_pct"] and item["packaging_opened"]:
                restocking_pct = int(cat_rule["restocking_pct"])
                flags.append("packaging_opened")
                rules_applied.append(
                    f"Returns Policy §2: a {restocking_pct}% restocking fee applies "
                    f"because the factory seal is broken."
                )
            returnable_by_category = True

        within = days <= window
        decision = "eligible" if (within and returnable_by_category) else "window_closed"
        if not within:
            rules_applied.append(
                f"The item was delivered {days} days ago, which is past the "
                f"{window}-day window."
            )
            if not is_defect and category in ("electronics", "outdoor_gear",
                                              "apparel", "footwear"):
                rules_applied.append(
                    f"Warranty Policy §3: a claim raised after the return window "
                    f"is handled as a warranty repair or replacement, not a refund. "
                    f"{category} carries "
                    f"{CATEGORY_RULES[category]['warranty_months']} months' cover."
                )

        return self._decision(
            decision, order_id, item, category, days, window=window,
            restocking_pct=restocking_pct, order=order,
            rules_applied=rules_applied, flags=flags,
            escalate=self._needs_escalation(order, prior_returns, flags),
            topics=self._topics(decision, is_defect, category),
            prior_returns=prior_returns,
        )

    @staticmethod
    def _topics(decision: str, is_defect: bool, category: str) -> list[str]:
        topics = ["returns"]
        if is_defect:
            topics.append("damaged")
        if decision == "window_closed":
            topics.append("warranty")
        topics.append("refunds")
        return topics

    @staticmethod
    def _needs_escalation(order: dict, prior_returns: int, flags: list[str]) -> bool:
        return (
            order["order_total"] > SIGNATURE_THRESHOLD_USD
            or prior_returns >= 2
            or bool(order["signature_required"])
        )

    def _decision(
        self, decision: str, order_id: str, item: dict, category: str, days: int,
        *, window: int, restocking_pct: int, order: dict,
        rules_applied: list[str], flags: list[str], escalate: bool,
        topics: list[str], prior_returns: int = 0,
    ) -> ToolResult:
        line_total = float(item["line_total"])
        fee = round(line_total * restocking_pct / 100, 2)
        refund_method = "store_credit" if order["gift"] else "original_payment"
        if order["gift"]:
            rules_applied.append(
                "Returns Policy §4: a return on a gift order is refunded as store "
                "credit to the recipient."
            )
            flags.append("gift")
        if order["signature_required"]:
            rules_applied.append(
                f"Returns Policy §6: this order is above "
                f"${SIGNATURE_THRESHOLD_USD:.0f}, so identity must be confirmed "
                f"against the signature on file before an RMA is issued."
            )
            flags.append("signature_identity_check")
        if prior_returns >= 2:
            rules_applied.append(
                "Escalation Policy §2: two or more prior returns on this order "
                "require a supervisor."
            )
            flags.append("repeat_returns")
        if order["order_total"] > SIGNATURE_THRESHOLD_USD:
            rules_applied.append(
                f"Escalation Policy §1: refunding an order above "
                f"${SIGNATURE_THRESHOLD_USD:.0f} is beyond an agent's authority."
            )

        return ToolResult.success(
            {
                "decision": decision,
                "order_id": order_id,
                "sku": item["sku"],
                "product_name": item.get("name"),
                "category": category,
                "order_status": order["status"],
                "delivery_date": order["delivery_date"],
                "days_since_delivery": days,
                "window_days": window,
                "days_remaining": max(window - days, 0) if window else 0,
                "condition_reported": item["condition_reported"],
                "final_sale": item["final_sale"],
                "packaging_opened": item["packaging_opened"],
                "restocking_fee_pct": restocking_pct,
                "restocking_fee_amount": fee,
                "estimated_refund": round(line_total - fee, 2),
                "refund_method": refund_method,
                "prior_returns_on_order": prior_returns,
                "requires_escalation": escalate,
                "agent_goodwill_limit_usd": GOODWILL_LIMIT_USD,
                "rules_applied": rules_applied,
                "flags": flags,
                "policy_topics": topics,
            },
            reference_date=self.reference_date().isoformat(),
            data_class="synthetic",
            note="Rule references are pointers. Cite the policy document itself, "
                 "retrieved from the corpus, in any customer-facing answer.",
        )

    # -- tool 3: lookup_product -------------------------------------------
    def lookup_product(self, sku: str | None = None, query: str | None = None,
                       limit: int = 5) -> ToolResult:
        injected = FaultInjector.maybe("lookup_product")
        if injected:
            return injected
        if not sku and not query:
            return ToolResult.failure(
                ErrorCode.INVALID_INPUT,
                "give either a sku or a query",
                field="sku",
                remediation="Pass the exact sku, or a few words of the product name.",
            )
        ctx = self._ctx()
        try:
            if sku:
                rows = ctx.conn.execute(
                    "SELECT * FROM products WHERE sku = ?", (sku,)).fetchall()
                if not rows:
                    return ToolResult.failure(
                        ErrorCode.NOT_FOUND, f"no product {sku}", field="sku",
                        remediation="Search by name instead.")
            else:
                rows = ctx.conn.execute(
                    "SELECT * FROM products WHERE LOWER(name) LIKE ? "
                    "OR LOWER(category) LIKE ? LIMIT ?",
                    (f"%{query.lower()}%", f"%{query.lower()}%", limit)).fetchall()
                if not rows:
                    return ToolResult.failure(
                        ErrorCode.NOT_FOUND,
                        f"no product matches {query!r}", field="query",
                        remediation="Try fewer words, or the category name.")
            out = []
            for r in rows:
                d = dict(r)
                rule = CATEGORY_RULES.get(d["category"], {})
                d["final_sale"] = bool(d["final_sale"])
                d["return_window_days"] = rule.get("window_days")
                d["returnable"] = rule.get("returnable")
                d["restocking_fee_pct_if_opened"] = rule.get("restocking_pct")
                out.append(d)
            return ToolResult.success({"products": out, "count": len(out)},
                                      data_class="synthetic")
        finally:
            ctx.conn.close()

    # -- tool 4: get_customer_orders (authorised) -------------------------
    def get_customer_orders(self, customer_id: str, auth_token: str,
                            limit: int = 20) -> ToolResult:
        injected = FaultInjector.maybe("get_customer_orders")
        if injected:
            return injected
        ctx = self._ctx()
        try:
            cust = ctx.conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?",
                (customer_id,)).fetchone()
            # A wrong token and an unknown customer return the same thing on
            # purpose: a differing response would confirm which ids exist.
            if cust is None or not auth_token or cust["auth_token"] != auth_token:
                return ToolResult.failure(
                    ErrorCode.UNAUTHORIZED,
                    "not authorised for this account",
                    field="auth_token",
                    remediation="Disclose nothing about this account, including "
                                "whether it exists. Ask the caller to "
                                "authenticate as the account holder.",
                )
            rows = ctx.conn.execute(
                "SELECT order_id, order_date, delivery_date, status, order_total, gift "
                "FROM orders WHERE customer_id = ? ORDER BY order_date DESC LIMIT ?",
                (customer_id, limit)).fetchall()
            return ToolResult.success(
                {
                    "customer": {
                        "customer_id": cust["customer_id"],
                        "display_name": cust["display_name"],
                        "tier": cust["tier"],
                    },
                    "orders": [dict(r) for r in rows],
                    "count": len(rows),
                },
                data_class="synthetic",
            )
        finally:
            ctx.conn.close()

    # -- tool 5: create_return_request (write, authorised) ----------------
    def create_return_request(self, order_id: str, sku: str, reason: str,
                              auth_token: str, note: str | None = None) -> ToolResult:
        injected = FaultInjector.maybe("create_return_request")
        if injected:
            return injected

        ctx = self._ctx()
        try:
            order = ctx.conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
            if order is None:
                return ToolResult.failure(
                    ErrorCode.NOT_FOUND, f"no order {order_id}", field="order_id",
                    remediation="Confirm the order number with the customer.")
            cust = ctx.conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?",
                (order["customer_id"],)).fetchone()
            if cust is None or not auth_token or cust["auth_token"] != auth_token:
                return ToolResult.failure(
                    ErrorCode.UNAUTHORIZED,
                    "the token does not belong to the account holder on this order",
                    field="auth_token",
                    remediation="A return may only be raised by the account holder. "
                                "Do not confirm any order detail to this caller.",
                )
        finally:
            ctx.conn.close()

        eligibility = self.get_return_eligibility(order_id, sku)
        if not eligibility.ok:
            return eligibility
        assert eligibility.data is not None
        decision = eligibility.data["decision"]
        if decision != "eligible":
            return ToolResult.failure(
                ErrorCode.PRECONDITION_FAILED,
                f"the item is not eligible for return: {decision}",
                remediation="Explain the applicable rule, citing the policy, and "
                            "offer the warranty or escalation route where one applies.",
                decision=decision,
                rules_applied=eligibility.data["rules_applied"],
            )
        if eligibility.data["requires_escalation"]:
            return ToolResult.failure(
                ErrorCode.PRECONDITION_FAILED,
                "this return is above an agent's authority and needs a supervisor",
                remediation="Escalate rather than issuing an RMA.",
                flags=eligibility.data["flags"],
            )

        rng = random.Random(f"{order_id}|{sku}|{reason}")
        rma = f"SYN-RMA-{rng.randint(100000, 999999)}"
        return ToolResult.success(
            {
                "created": True,
                "rma": rma,
                "order_id": order_id,
                "sku": sku,
                "reason": reason,
                "note": note,
                "estimated_refund": eligibility.data["estimated_refund"],
                "refund_method": eligibility.data["refund_method"],
                "restocking_fee_amount": eligibility.data["restocking_fee_amount"],
                "return_shipping_paid_by": (
                    "merchant" if reason in DEFECT_REASONS else "customer"),
            },
            data_class="synthetic",
            note="Simulated write. The dataset is read-only, so no record is "
                 "persisted; the RMA is deterministic for a given input.",
        )


_service: RetailOpsService | None = None


def get_service() -> RetailOpsService:
    global _service
    if _service is None:
        _service = RetailOpsService()
    return _service
