"""MCP client wrapper.

The agent loop is synchronous and the MCP SDK is asynchronous, so the session
is owned by a dedicated event loop on a background thread and every call is
marshalled onto it. The alternative — making the whole agent async — buys
nothing here and makes the trace code harder to read.

Transport is stdio against a real subprocess, so this exercises the actual
protocol rather than calling the service in-process. `in_process=True` is
available for tests, where launching a subprocess per test is wasteful.

Responsibilities beyond transport:
  * translate MCP tool schemas into OpenAI-style tool definitions for the LLM
  * enforce a per-call timeout and bounded retry on retryable codes only
  * validate the envelope coming back, so a malformed payload is caught here
    rather than halfway through the agent's reasoning
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable

from rsa.config import get_settings
from rsa.mcp.contracts import RETRYABLE, ErrorCode, ToolResult


class _LoopThread:
    """A private event loop running on its own thread."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run, name="mcp-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def submit(self, coro) -> Future:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        schema = dict(self.input_schema or {"type": "object", "properties": {}})
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


@dataclass
class CallRecord:
    tool: str
    arguments: dict[str, Any]
    ok: bool
    latency_ms: float
    error_code: str | None = None
    attempts: int = 1
    data_keys: list[str] = field(default_factory=list)


class MCPToolClient:
    """Synchronous facade over an MCP session."""

    def __init__(self, *, in_process: bool = False, timeout_s: float | None = None,
                 retries: int | None = None) -> None:
        s = get_settings()
        self.timeout_s = timeout_s if timeout_s is not None else s.tool_timeout_s
        self.retries = retries if retries is not None else s.tool_retries
        self.in_process = in_process
        self._loop: _LoopThread | None = None
        self._client = None
        self._cm = None
        self._tools: list[ToolSpec] = []
        self.calls: list[CallRecord] = []

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "MCPToolClient":
        self.connect()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def connect(self) -> "MCPToolClient":
        from mcp import Client, StdioServerParameters

        self._loop = _LoopThread()

        if self.in_process:
            from rsa.mcp.server import server as mcp_server

            target: Any = mcp_server
        else:
            import os
            import sys

            # The server is a separate process, so it does not inherit this
            # process's environment unless it is passed explicitly. Without
            # this, RSA_* configuration (including fault injection) silently
            # has no effect on the server side.
            target = StdioServerParameters(
                command=sys.executable,
                args=["-m", "rsa.mcp.server"],
                env=dict(os.environ),
            )

        async def _open():
            cm = Client(target, read_timeout_seconds=self.timeout_s)
            client = await cm.__aenter__()
            listing = await client.list_tools()
            return cm, client, listing

        cm, client, listing = self._loop.submit(_open()).result(timeout=60)
        self._cm, self._client = cm, client
        self._tools = [
            ToolSpec(
                name=t.name,
                description=(t.description or "").strip(),
                input_schema=dict(t.input_schema or {}),
            )
            for t in listing.tools
        ]
        return self

    def close(self) -> None:
        if self._loop is None:
            return
        cm = self._cm

        async def _shut():
            if cm is not None:
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass

        try:
            self._loop.submit(_shut()).result(timeout=10)
        except Exception:
            pass
        self._loop.stop()
        self._loop = None
        self._client = None
        self._cm = None

    # -- discovery ---------------------------------------------------------
    @property
    def tools(self) -> list[ToolSpec]:
        return list(self._tools)

    def openai_tools(self, only: list[str] | None = None) -> list[dict[str, Any]]:
        return [t.to_openai() for t in self._tools if only is None or t.name in only]

    # -- invocation --------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if self._client is None:
            return ToolResult.failure(
                ErrorCode.UPSTREAM_UNAVAILABLE, "MCP client is not connected",
                remediation="Call connect() before using the tools.")
        if name not in {t.name for t in self._tools}:
            return ToolResult.failure(
                ErrorCode.NOT_FOUND, f"no tool named {name!r}",
                remediation=f"Choose one of: {', '.join(t.name for t in self._tools)}.")

        started = time.perf_counter()
        attempts = 0
        result = ToolResult.failure(ErrorCode.INTERNAL, "no attempt was made")

        while attempts <= self.retries:
            attempts += 1
            result = self._call_once(name, arguments)
            code = result.error.code if result.error else None
            retryable = code in {c.value for c in RETRYABLE} or code in RETRYABLE
            if result.ok or not retryable or attempts > self.retries:
                break
            time.sleep(min(0.4 * attempts, 2.0))

        latency = (time.perf_counter() - started) * 1000
        self.calls.append(
            CallRecord(
                tool=name,
                arguments=arguments,
                ok=result.ok,
                latency_ms=latency,
                error_code=(result.error.code if result.error else None),
                attempts=attempts,
                data_keys=sorted(result.data) if result.data else [],
            )
        )
        return result

    def _call_once(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert self._loop is not None and self._client is not None

        async def _do():
            return await self._client.call_tool(
                name, arguments, read_timeout_seconds=self.timeout_s)

        try:
            raw = self._loop.submit(_do()).result(timeout=self.timeout_s + 10)
        except TimeoutError:
            return ToolResult.failure(
                ErrorCode.TIMEOUT, f"{name} did not respond within {self.timeout_s}s",
                remediation="Retry once, then continue without this tool and say so.")
        except Exception as exc:
            return ToolResult.failure(
                ErrorCode.UPSTREAM_UNAVAILABLE,
                f"transport failure calling {name}: {type(exc).__name__}: {exc}",
                remediation="Retry, then fall back to policy evidence alone.")

        return self._parse(raw, name)

    @staticmethod
    def _parse(raw: Any, name: str) -> ToolResult:
        """Pull the envelope out of an MCP CallToolResult and re-validate it."""
        payload: Any = None
        structured = getattr(raw, "structured_content", None)
        if isinstance(structured, dict):
            payload = structured.get("result", structured)
        if payload is None:
            for block in getattr(raw, "content", None) or []:
                text = getattr(block, "text", None)
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                    break
                except json.JSONDecodeError:
                    payload = {"text": text}
                    break
        if payload is None:
            return ToolResult.failure(
                ErrorCode.INTERNAL, f"{name} returned an empty payload",
                remediation="Treat the call as failed and continue.")
        if getattr(raw, "is_error", False):
            return ToolResult.failure(
                ErrorCode.INTERNAL, f"{name} reported a protocol-level error",
                remediation="Treat the call as failed and continue.",
                raw=payload)
        try:
            return ToolResult.model_validate(payload)
        except Exception:
            # The server broke its own contract. Caught here rather than in the
            # agent, so the failure is attributable to the tool layer.
            return ToolResult.failure(
                ErrorCode.INTERNAL,
                f"{name} returned a payload that does not match the tool contract",
                remediation="Do not use this result. Report the tool as unreliable.",
                received_keys=sorted(payload) if isinstance(payload, dict) else None,
            )

    # -- observability -----------------------------------------------------
    def usage_summary(self) -> dict[str, Any]:
        if not self.calls:
            return {"calls": 0}
        return {
            "calls": len(self.calls),
            "ok": sum(c.ok for c in self.calls),
            "failed": sum(not c.ok for c in self.calls),
            "retries": sum(c.attempts - 1 for c in self.calls),
            "total_ms": round(sum(c.latency_ms for c in self.calls), 1),
            "by_tool": {
                name: sum(1 for c in self.calls if c.tool == name)
                for name in sorted({c.tool for c in self.calls})
            },
            "error_codes": {
                code: sum(1 for c in self.calls if c.error_code == code)
                for code in sorted({c.error_code for c in self.calls if c.error_code})
            },
        }
