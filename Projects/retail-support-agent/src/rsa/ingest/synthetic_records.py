"""Synthetic operational records.

Everything here is generated. Nothing describes a real person, order or
payment. Identifiers carry a `SYN-` prefix and every row carries a `synthetic`
column so a record cannot be mistaken for production data once it leaves the
file it was written to.

Generation is seeded and dated from a pinned `REFERENCE_DATE`, so a re-run
reproduces the dataset byte for byte and the day-count arithmetic in the
eligibility tools stays stable forever.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from rsa.ingest.synthetic_policies import CATEGORY_RULES, SIGNATURE_THRESHOLD_USD

SEED = 20260101
#: The dataset's "today". All day arithmetic is relative to this, not wall clock.
REFERENCE_DATE = date(2026, 3, 2)

CATEGORIES = list(CATEGORY_RULES)

PRODUCT_CATALOGUE: list[tuple[str, str, str, float]] = [
    ("SYN-SKU-1001", "Ridgeline 45L Trekking Pack", "outdoor_gear", 189.00),
    ("SYN-SKU-1002", "Alpine 3-Season Tent, 2 Person", "outdoor_gear", 329.00),
    ("SYN-SKU-1003", "Summit Down Sleeping Bag -5C", "outdoor_gear", 245.00),
    ("SYN-SKU-1004", "Trailhead Trekking Poles, Pair", "outdoor_gear", 79.00),
    ("SYN-SKU-2001", "Harbor Waterproof Shell Jacket", "apparel", 219.00),
    ("SYN-SKU-2002", "Basecamp Merino Base Layer", "apparel", 68.00),
    ("SYN-SKU-2003", "Fieldstone Insulated Vest", "apparel", 134.00),
    ("SYN-SKU-3001", "Caldera Mid Hiking Boot", "footwear", 175.00),
    ("SYN-SKU-3002", "Riverbed Trail Runner", "footwear", 128.00),
    ("SYN-SKU-4001", "Pathfinder GPS Handheld", "electronics", 399.00),
    ("SYN-SKU-4002", "Beacon 400 Headlamp", "electronics", 64.00),
    ("SYN-SKU-4003", "Northstar Satellite Messenger", "electronics", 549.00),
    ("SYN-SKU-4004", "Tidewater Action Camera", "electronics", 289.00),
    ("SYN-SKU-5001", "Trailmix Energy Bars, 12 Pack", "food", 28.00),
    ("SYN-SKU-5002", "Backcountry Freeze-Dried Meal Set", "food", 54.00),
    ("SYN-SKU-6001", "Canister Stove Fuel, 230g", "consumables", 9.50),
    ("SYN-SKU-6002", "Insect Repellent 100ml", "consumables", 14.00),
    ("SYN-SKU-7001", "NorthBay Gift Card $100", "gift_card", 100.00),
]

SHIPPING_METHODS = ["standard", "expedited", "next_day"]
PAYMENT_METHODS = ["card", "paypal", "store_credit", "bank_transfer"]
RETURN_REASONS = [
    "changed_mind",
    "wrong_size",
    "arrived_damaged",
    "defective",
    "wrong_item_sent",
    "no_longer_needed",
]


@dataclass(slots=True)
class Product:
    sku: str
    name: str
    category: str
    unit_price: float
    final_sale: bool
    warranty_months: int
    synthetic: bool = True


@dataclass(slots=True)
class Customer:
    customer_id: str
    display_name: str
    email: str
    tier: str
    auth_token: str
    synthetic: bool = True


@dataclass(slots=True)
class Order:
    order_id: str
    customer_id: str
    order_date: str
    dispatch_date: str | None
    delivery_date: str | None
    status: str
    shipping_method: str
    payment_method: str
    order_total: float
    shipping_charge: float
    signature_required: bool
    gift: bool
    synthetic: bool = True


@dataclass(slots=True)
class OrderItem:
    order_id: str
    line_no: int
    sku: str
    quantity: int
    unit_price: float
    line_total: float
    condition_reported: str
    packaging_opened: bool = False
    synthetic: bool = True


@dataclass(slots=True)
class ReturnRecord:
    return_id: str
    order_id: str
    sku: str
    opened_date: str
    reason: str
    status: str
    rma: str | None
    refund_amount: float | None
    restocking_fee: float
    synthetic: bool = True
    notes: str = ""


# ---------------------------------------------------------------------------
# Anchor orders — hand-built so the evaluation set has known-correct answers.
# Each one exercises a specific branch of the policy.
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Anchor:
    order_id: str
    customer_id: str
    sku: str
    days_since_delivery: int
    status: str = "delivered"
    gift: bool = False
    final_sale: bool = False
    condition_reported: str = "as_described"
    shipping_method: str = "standard"
    payment_method: str = "card"
    note: str = ""
    quantity: int = 1
    prior_returns: int = 0
    packaging_opened: bool = False


ANCHORS: list[Anchor] = [
    Anchor("SYN-ORD-100001", "SYN-CUST-0001", "SYN-SKU-4001", 22,
           note="Electronics, 22 days after delivery: outside the 15-day window. Warranty path."),
    Anchor("SYN-ORD-100002", "SYN-CUST-0002", "SYN-SKU-4004", 9, packaging_opened=True,
           note="Electronics, 9 days, seal broken: inside window, 15% restocking fee."),
    Anchor("SYN-ORD-100003", "SYN-CUST-0003", "SYN-SKU-2001", 41,
           note="Apparel, 41 days: inside the 60-day window, no fee."),
    Anchor("SYN-ORD-100004", "SYN-CUST-0004", "SYN-SKU-1002", 35,
           note="Outdoor gear, 35 days: outside the 30-day window."),
    Anchor("SYN-ORD-100005", "SYN-CUST-0005", "SYN-SKU-2003", 12, final_sale=True,
           note="Clearance item, change of mind: not returnable."),
    Anchor("SYN-ORD-100006", "SYN-CUST-0006", "SYN-SKU-2003", 48, final_sale=True,
           condition_reported="arrived_damaged",
           note="Clearance item but damaged: returnable under the 90-day defect clause."),
    Anchor("SYN-ORD-100007", "SYN-CUST-0007", "SYN-SKU-6001", 4,
           note="Consumable: never returnable, even on day 4."),
    Anchor("SYN-ORD-100008", "SYN-CUST-0008", "SYN-SKU-3001", 20, gift=True,
           note="Gift footwear, 20 days: returnable, refunded as store credit."),
    Anchor("SYN-ORD-100009", "SYN-CUST-0009", "SYN-SKU-4003", 6, shipping_method="expedited",
           note="Order above $500: signature on file, identity confirmation required."),
    Anchor("SYN-ORD-100010", "SYN-CUST-0010", "SYN-SKU-1001", 3, status="in_transit",
           note="Not yet delivered: no return window has started."),
    Anchor("SYN-ORD-100011", "SYN-CUST-0011", "SYN-SKU-1003", 14, prior_returns=2,
           note="Two prior returns on the order: escalation trigger."),
    Anchor("SYN-ORD-100012", "SYN-CUST-0012", "SYN-SKU-7001", 5,
           note="Gift card: not returnable."),
]


def _token(rng: random.Random) -> str:
    return "syn_tok_" + "".join(rng.choices("abcdef0123456789", k=16))


def _is_final_sale(sku: str, rng: random.Random, forced: bool | None = None) -> bool:
    if forced is not None:
        return forced
    return rng.random() < 0.12


def generate(out_dir: Path, *, n_random_orders: int = 68) -> dict[str, Any]:
    """Write the full synthetic operational dataset. Deterministic."""
    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- products ----------------------------------------------------------
    products: list[Product] = []
    for sku, name, cat, price in PRODUCT_CATALOGUE:
        products.append(
            Product(
                sku=sku,
                name=name,
                category=cat,
                unit_price=price,
                final_sale=False,
                warranty_months=CATEGORY_RULES[cat]["warranty_months"],
            )
        )
    by_sku = {p.sku: p for p in products}

    # -- customers ---------------------------------------------------------
    first = ["Avery", "Jordan", "Riley", "Casey", "Morgan", "Rowan", "Quinn", "Sasha",
             "Devon", "Emerson", "Hayden", "Jamie", "Kendall", "Logan", "Parker"]
    last = ["Mercer", "Okafor", "Lindqvist", "Nakamura", "Oyelaran", "Delgado",
            "Ванин", "Haugen", "Castellanos", "Rahman", "Vance", "Oduya"]
    customers: list[Customer] = []
    n_customers = max(24, len(ANCHORS) + 8)
    for i in range(1, n_customers + 1):
        cid = f"SYN-CUST-{i:04d}"
        name = f"{rng.choice(first)} {rng.choice(last)}"
        customers.append(
            Customer(
                customer_id=cid,
                display_name=f"{name} (synthetic)",
                email=f"{cid.lower()}@example.invalid",
                tier=rng.choice(["standard", "standard", "standard", "member", "member", "pro"]),
                auth_token=_token(rng),
            )
        )

    orders: list[Order] = []
    items: list[OrderItem] = []
    returns: list[ReturnRecord] = []

    def _add_order(
        order_id: str,
        customer_id: str,
        lines: list[tuple[str, int, str, bool]],
        *,
        days_since_delivery: int | None,
        status: str,
        gift: bool,
        shipping_method: str,
        payment_method: str,
    ) -> Order:
        subtotal = 0.0
        for line_no, (sku, qty, condition, opened) in enumerate(lines, start=1):
            p = by_sku[sku]
            line_total = round(p.unit_price * qty, 2)
            subtotal += line_total
            items.append(
                OrderItem(
                    order_id=order_id,
                    line_no=line_no,
                    sku=sku,
                    quantity=qty,
                    unit_price=p.unit_price,
                    line_total=line_total,
                    condition_reported=condition,
                    packaging_opened=opened,
                )
            )
        shipping_charge = 0.0 if subtotal > 75 and shipping_method == "standard" else (
            {"standard": 6.95, "expedited": 14.95, "next_day": 24.95}[shipping_method]
        )
        total = round(subtotal + shipping_charge, 2)

        if days_since_delivery is None:
            delivery = None
            dispatch = None
            order_date = REFERENCE_DATE - timedelta(days=rng.randint(1, 3))
        else:
            delivery_d = REFERENCE_DATE - timedelta(days=days_since_delivery)
            transit = {"standard": 4, "expedited": 2, "next_day": 1}[shipping_method]
            dispatch_d = delivery_d - timedelta(days=transit)
            order_d = dispatch_d - timedelta(days=rng.choice([0, 0, 1]))
            delivery = delivery_d.isoformat()
            dispatch = dispatch_d.isoformat()
            order_date = order_d

        if status != "delivered":
            delivery = None

        o = Order(
            order_id=order_id,
            customer_id=customer_id,
            order_date=order_date.isoformat(),
            dispatch_date=dispatch if status in ("delivered", "in_transit") else None,
            delivery_date=delivery,
            status=status,
            shipping_method=shipping_method,
            payment_method=payment_method,
            order_total=total,
            shipping_charge=shipping_charge,
            signature_required=total > SIGNATURE_THRESHOLD_USD,
            gift=gift,
        )
        orders.append(o)
        return o

    # -- anchor orders -----------------------------------------------------
    final_sale_lines: set[tuple[str, str]] = set()
    for a in ANCHORS:
        _add_order(
            a.order_id,
            a.customer_id,
            [(a.sku, a.quantity, a.condition_reported, a.packaging_opened)],
            days_since_delivery=None if a.status != "delivered" else a.days_since_delivery,
            status=a.status,
            gift=a.gift,
            shipping_method=a.shipping_method,
            payment_method=a.payment_method,
        )
        if a.final_sale:
            final_sale_lines.add((a.order_id, a.sku))
        for k in range(a.prior_returns):
            returns.append(
                ReturnRecord(
                    return_id=f"SYN-RET-{a.order_id[-6:]}{k}",
                    order_id=a.order_id,
                    sku=a.sku,
                    opened_date=(REFERENCE_DATE - timedelta(days=60 + k * 15)).isoformat(),
                    reason=rng.choice(RETURN_REASONS),
                    status="completed",
                    rma=f"SYN-RMA-{rng.randint(100000, 999999)}",
                    refund_amount=round(by_sku[a.sku].unit_price, 2),
                    restocking_fee=0.0,
                    notes="prior return on this order",
                )
            )

    # -- random filler orders ---------------------------------------------
    for i in range(n_random_orders):
        oid = f"SYN-ORD-{200001 + i}"
        cust = rng.choice(customers).customer_id
        n_lines = rng.choices([1, 1, 1, 2, 2, 3], k=1)[0]
        lines: list[tuple[str, int, str, bool]] = []
        chosen: set[str] = set()
        for _ in range(n_lines):
            p = rng.choice(products)
            if p.sku in chosen:
                continue
            chosen.add(p.sku)
            cond = rng.choices(
                ["as_described", "as_described", "as_described", "as_described",
                 "arrived_damaged", "defective", "wrong_item_sent"],
                k=1,
            )[0]
            lines.append((p.sku, rng.choice([1, 1, 1, 2]), cond, rng.random() < 0.45))
        status = rng.choices(
            ["delivered", "delivered", "delivered", "delivered", "in_transit",
             "processing", "cancelled"], k=1)[0]
        dsd = rng.randint(1, 120) if status == "delivered" else None
        o = _add_order(
            oid,
            cust,
            lines,
            days_since_delivery=dsd,
            status=status,
            gift=rng.random() < 0.08,
            shipping_method=rng.choices(SHIPPING_METHODS, weights=[7, 2, 1], k=1)[0],
            payment_method=rng.choices(PAYMENT_METHODS, weights=[6, 3, 1, 1], k=1)[0],
        )
        for sku in chosen:
            if _is_final_sale(sku, rng):
                final_sale_lines.add((oid, sku))
        if o.status == "delivered" and rng.random() < 0.18:
            sku = rng.choice(sorted(chosen))
            returns.append(
                ReturnRecord(
                    return_id=f"SYN-RET-{500000 + len(returns)}",
                    order_id=oid,
                    sku=sku,
                    opened_date=(REFERENCE_DATE - timedelta(days=rng.randint(1, 30))).isoformat(),
                    reason=rng.choice(RETURN_REASONS),
                    status=rng.choice(["requested", "in_transit", "received", "completed", "rejected"]),
                    rma=f"SYN-RMA-{rng.randint(100000, 999999)}",
                    refund_amount=None,
                    restocking_fee=0.0,
                )
            )

    # -- write -------------------------------------------------------------
    def write_csv(path: Path, rows: list[Any]) -> None:
        dicts = [asdict(r) for r in rows]
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dicts[0].keys()))
            w.writeheader()
            w.writerows(dicts)

    # attach final_sale to item rows
    item_rows = []
    for it in items:
        d = asdict(it)
        d["final_sale"] = (it.order_id, it.sku) in final_sale_lines
        item_rows.append(d)

    write_csv(out_dir / "products.csv", products)
    write_csv(out_dir / "customers.csv", customers)
    write_csv(out_dir / "orders.csv", orders)

    with (out_dir / "order_items.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(item_rows[0].keys()))
        w.writeheader()
        w.writerows(item_rows)

    with (out_dir / "returns.jsonl").open("w", encoding="utf-8") as fh:
        for r in returns:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    meta = {
        "generator": "rsa.ingest.synthetic_records",
        "seed": SEED,
        "reference_date": REFERENCE_DATE.isoformat(),
        "synthetic": True,
        "disclaimer": (
            "Every record is generated. No real person, order, address or payment "
            "is represented. Identifiers use a SYN- prefix and emails use the "
            "reserved .invalid TLD."
        ),
        "counts": {
            "products": len(products),
            "customers": len(customers),
            "orders": len(orders),
            "order_items": len(item_rows),
            "returns": len(returns),
            "anchor_orders": len(ANCHORS),
        },
        "anchors": [
            {"order_id": a.order_id, "sku": a.sku, "days_since_delivery": a.days_since_delivery,
             "status": a.status, "final_sale": a.final_sale, "gift": a.gift,
             "condition_reported": a.condition_reported,
             "packaging_opened": a.packaging_opened, "expectation": a.note}
            for a in ANCHORS
        ],
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":  # pragma: no cover
    from rsa.config import get_settings

    s = get_settings()
    s.ensure_dirs()
    print(json.dumps(generate(s.ops_dir)["counts"], indent=2))
