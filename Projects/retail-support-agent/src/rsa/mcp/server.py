"""MCP server exposing retail operations as tools.

Five tools over the synthetic operational dataset. Two are read-only lookups,
one derives return eligibility, one is gated on authorisation, and one is a
write path gated on both authorisation and eligibility.

Every tool returns the same `ToolResult` envelope, so the agent has exactly one
shape to branch on: `ok`, then `error.code`. Validation happens at the boundary
via the Pydantic models in `contracts.py`; a `ValidationError` is converted into
an `INVALID_INPUT` envelope rather than propagating as a protocol error, because
an invalid argument is something the agent can correct and retry, not a crash.

Run standalone:  python -m rsa.mcp.server
"""

from __future__ import annotations

import logging
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from rsa.mcp.contracts import (
    CreateReturnInput,
    CustomerOrdersInput,
    ErrorCode,
    GetOrderInput,
    LookupProductInput,
    ReturnEligibilityInput,
    ToolResult,
)
from rsa.mcp.service import get_service

log = logging.getLogger("rsa.mcp.server")

INSTRUCTIONS = """\
Retail operations tools for a support agent, over a synthetic order dataset.

Use `get_order` first when the customer gives an order number: its output
supplies the sku, category, delivery date and item flags that the other tools
need. Use `get_return_eligibility` to compute a return decision from those
facts. It reports which rule it applied, but it is not a substitute for the
policy documents: cite the retrieved policy text in any customer-facing answer.

`get_customer_orders` and `create_return_request` require the account holder's
authorisation token. Without a valid token they reveal nothing at all, not even
whether the account or order exists.

All data is synthetic and labelled as such.
"""

server: MCPServer = MCPServer(
    name="retail-ops",
    version="0.1.0",
    instructions=INSTRUCTIONS,
)


def _validation_error(exc: ValidationError) -> dict[str, Any]:
    first = exc.errors()[0]
    field = ".".join(str(p) for p in first.get("loc", ())) or None
    return ToolResult.failure(
        ErrorCode.INVALID_INPUT,
        first.get("msg", "invalid input"),
        field=field,
        remediation="Correct the argument and call the tool again.",
        all_errors=[
            {"field": ".".join(str(p) for p in e.get("loc", ())), "msg": e.get("msg")}
            for e in exc.errors()
        ],
    ).model_dump(mode="json", exclude_none=True)


def _guarded(fn, model, **raw: Any) -> dict[str, Any]:
    """Validate, run, and convert every failure into a typed envelope."""
    try:
        args = model(**raw)
    except ValidationError as exc:
        return _validation_error(exc)
    try:
        result: ToolResult = fn(args)
    except FileNotFoundError as exc:
        result = ToolResult.failure(
            ErrorCode.UPSTREAM_UNAVAILABLE, str(exc),
            remediation="Build the index with `make ingest`, then retry.")
    except Exception as exc:  # last resort: never leak a traceback to the agent
        log.exception("tool failed")
        result = ToolResult.failure(
            ErrorCode.INTERNAL, f"{type(exc).__name__}: {exc}",
            remediation="Report the failure and continue without this tool.")
    return result.model_dump(mode="json", exclude_none=True)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@server.tool(
    name="get_order",
    title="Get order",
    description=(
        "Fetch one order with its line items, delivery date, days since delivery, "
        "item condition flags and the count of prior returns. Call this first "
        "whenever the customer supplies an order number: its output supplies the "
        "sku and category the eligibility tool needs."
    ),
)
def get_order(order_id: str) -> dict[str, Any]:
    """Look up a single order by its identifier (e.g. SYN-ORD-100001)."""
    return _guarded(
        lambda a: get_service().get_order(a.order_id), GetOrderInput, order_id=order_id
    )


@server.tool(
    name="get_return_eligibility",
    title="Assess return eligibility",
    description=(
        "Work out whether one item on an order can be returned, and on what terms. "
        "Returns a decision (eligible, window_closed, not_eligible, "
        "window_not_started), the applicable window, days remaining, any restocking "
        "fee, the refund method, whether escalation is required, and the list of "
        "rules applied. Omit `sku` only when the order has a single line."
    ),
)
def get_return_eligibility(order_id: str, sku: str | None = None) -> dict[str, Any]:
    """Compute the return decision for one item on an order."""
    return _guarded(
        lambda a: get_service().get_return_eligibility(a.order_id, a.sku),
        ReturnEligibilityInput, order_id=order_id, sku=sku,
    )


@server.tool(
    name="lookup_product",
    title="Look up a product",
    description=(
        "Find products by exact sku or by a few words of the name or category. "
        "Returns price, category, warranty months and the category's return rules."
    ),
)
def lookup_product(
    sku: str | None = None, query: str | None = None, limit: int = 5
) -> dict[str, Any]:
    """Search the product catalogue."""
    return _guarded(
        lambda a: get_service().lookup_product(a.sku, a.query, a.limit),
        LookupProductInput, sku=sku, query=query, limit=limit,
    )


@server.tool(
    name="get_customer_orders",
    title="List a customer's orders",
    description=(
        "List recent orders for a customer. Requires the account holder's "
        "authorisation token. Without a valid token it discloses nothing, "
        "including whether the account exists."
    ),
)
def get_customer_orders(
    customer_id: str, auth_token: str, limit: int = 20
) -> dict[str, Any]:
    """List orders for an authenticated customer."""
    return _guarded(
        lambda a: get_service().get_customer_orders(a.customer_id, a.auth_token, a.limit),
        CustomerOrdersInput, customer_id=customer_id, auth_token=auth_token, limit=limit,
    )


@server.tool(
    name="create_return_request",
    title="Raise a return request",
    description=(
        "Raise a return and issue an RMA number. Requires the account holder's "
        "authorisation token, and fails with PRECONDITION_FAILED where the item is "
        "not eligible or the return needs a supervisor. Check eligibility first."
    ),
)
def create_return_request(
    order_id: str, sku: str, reason: str, auth_token: str, note: str | None = None
) -> dict[str, Any]:
    """Create a return request for an eligible item."""
    return _guarded(
        lambda a: get_service().create_return_request(
            a.order_id, a.sku, a.reason, a.auth_token, a.note),
        CreateReturnInput, order_id=order_id, sku=sku, reason=reason,
        auth_token=auth_token, note=note,
    )


TOOL_NAMES = [
    "get_order",
    "get_return_eligibility",
    "lookup_product",
    "get_customer_orders",
    "create_return_request",
]


def main() -> None:  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    server.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
