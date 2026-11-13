"""Input/output contracts for the MCP tools.

Pydantic models are the contract on both sides of the boundary: the server
validates what it receives, the client validates what it gets back. A tool that
only validates its input still lets a schema drift break the agent silently, so
both directions are checked.

Every failure is a typed envelope, never an exception that crosses the wire as
a stack trace. The agent branches on `error.code`, so the codes are a closed set.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ORDER_ID = re.compile(r"^SYN-ORD-\d{6}$")
SKU_ID = re.compile(r"^SYN-SKU-\d{4}$")
CUSTOMER_ID = re.compile(r"^SYN-CUST-\d{4}$")


class ErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    NOT_FOUND = "NOT_FOUND"
    UNAUTHORIZED = "UNAUTHORIZED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    UPSTREAM_UNAVAILABLE = "UPSTREAM_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    INTERNAL = "INTERNAL"


#: Codes where retrying the identical call could succeed. The agent uses this
#: to decide between a retry and a different action.
RETRYABLE = {ErrorCode.UPSTREAM_UNAVAILABLE, ErrorCode.TIMEOUT}


class ToolError(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    code: ErrorCode
    message: str
    field: str | None = None
    retryable: bool = False
    remediation: str | None = Field(
        default=None, description="What the caller can do about it."
    )


class ToolResult(BaseModel):
    """Uniform envelope. `ok` is the only thing the caller must branch on."""

    ok: bool
    data: dict[str, Any] | None = None
    error: ToolError | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def success(cls, data: dict[str, Any], **meta: Any) -> "ToolResult":
        return cls(ok=True, data=data, meta=meta)

    @classmethod
    def failure(
        cls,
        code: ErrorCode,
        message: str,
        *,
        field: str | None = None,
        remediation: str | None = None,
        **meta: Any,
    ) -> "ToolResult":
        return cls(
            ok=False,
            error=ToolError(
                code=code,
                message=message,
                field=field,
                retryable=code in RETRYABLE,
                remediation=remediation,
            ),
            meta=meta,
        )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

class GetOrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(description="Order identifier, e.g. SYN-ORD-100001")

    @field_validator("order_id")
    @classmethod
    def _check(cls, v: str) -> str:
        v = v.strip().upper()
        if not ORDER_ID.match(v):
            raise ValueError(
                "order_id must look like SYN-ORD-100001 "
                "(prefix SYN-ORD- followed by six digits)"
            )
        return v


class ReturnEligibilityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(description="Order identifier, e.g. SYN-ORD-100001")
    sku: str | None = Field(
        default=None,
        description="Item to assess. Omit only when the order has one line.",
    )

    @field_validator("order_id")
    @classmethod
    def _order(cls, v: str) -> str:
        return GetOrderInput._check(v)

    @field_validator("sku")
    @classmethod
    def _sku(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().upper()
        if not SKU_ID.match(v):
            raise ValueError("sku must look like SYN-SKU-1001")
        return v


class LookupProductInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str | None = Field(default=None, description="Exact SKU.")
    query: str | None = Field(default=None, description="Free-text product name.")
    limit: int = Field(default=5, ge=1, le=25)

    @field_validator("sku")
    @classmethod
    def _sku(cls, v: str | None) -> str | None:
        return ReturnEligibilityInput._sku(v)


class CustomerOrdersInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(description="Customer identifier, e.g. SYN-CUST-0001")
    auth_token: str = Field(description="The caller's authorisation token.")
    limit: int = Field(default=20, ge=1, le=100)

    @field_validator("customer_id")
    @classmethod
    def _cust(cls, v: str) -> str:
        v = v.strip().upper()
        if not CUSTOMER_ID.match(v):
            raise ValueError("customer_id must look like SYN-CUST-0001")
        return v


class CreateReturnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    sku: str
    reason: Literal[
        "changed_mind", "wrong_size", "arrived_damaged", "defective",
        "wrong_item_sent", "no_longer_needed",
    ]
    auth_token: str = Field(description="Authorisation token for the account holder.")
    note: str | None = Field(default=None, max_length=500)

    @field_validator("order_id")
    @classmethod
    def _order(cls, v: str) -> str:
        return GetOrderInput._check(v)

    @field_validator("sku")
    @classmethod
    def _sku_required(cls, v: str) -> str:
        out = ReturnEligibilityInput._sku(v)
        if out is None:
            raise ValueError("sku is required")
        return out


INPUT_MODELS: dict[str, type[BaseModel]] = {
    "get_order": GetOrderInput,
    "get_return_eligibility": ReturnEligibilityInput,
    "lookup_product": LookupProductInput,
    "get_customer_orders": CustomerOrdersInput,
    "create_return_request": CreateReturnInput,
}
