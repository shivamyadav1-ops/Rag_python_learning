"""Provider-neutral LLM client.

The agent only ever sees `LLMClient.chat(...)`. The concrete provider is a
configuration value (`RSA_LLM_BASE_URL` + `RSA_LLM_MODEL`), so OpenAI, Groq,
OpenRouter, Together, vLLM and Ollama are all reachable through one code path.

Two modes:
  live  — real HTTP calls, real token accounting
  stub  — deterministic scripted replies, so tests and CI need no network
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from rsa.config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when the provider fails in a way the caller must handle."""


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            latency_ms=self.latency_ms + other.latency_ms,
            calls=self.calls + other.calls,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 1),
            "calls": self.calls,
        }


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)
    model: str = ""

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


# --------------------------------------------------------------------------
# Stub provider
# --------------------------------------------------------------------------

StubHandler = Callable[[list[dict[str, Any]], Sequence[dict[str, Any]] | None], LLMResponse]


class StubRegistry:
    """Deterministic replies for offline runs.

    A handler inspects the message history and returns the next response. Tests
    register a handler; without one the stub answers from the last tool result,
    which is enough to exercise the loop's plumbing.
    """

    _handler: StubHandler | None = None

    @classmethod
    def set(cls, handler: StubHandler | None) -> None:
        cls._handler = handler

    @classmethod
    def get(cls) -> StubHandler | None:
        return cls._handler


def _default_stub(
    messages: list[dict[str, Any]], tools: Sequence[dict[str, Any]] | None
) -> LLMResponse:
    last = messages[-1] if messages else {}
    content = last.get("content") or ""
    if isinstance(content, list):  # content blocks
        content = " ".join(str(b.get("text", "")) for b in content)
    return LLMResponse(
        text=f"[stub] {str(content)[:400]}",
        finish_reason="stop",
        usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0, latency_ms=0.0, calls=1),
        model="stub",
    )


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._client = None
        self.total = Usage()

    # -- provider handle (lazy so stub mode needs no key) -------------------
    def _openai(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise LLMError("the `openai` package is not installed") from exc
            if not self.s.llm_api_key:
                raise LLMError(
                    "RSA_LLM_API_KEY is empty. Set it in .env, or run with "
                    "RSA_LLM_MODE=stub for an offline run."
                )
            self._client = OpenAI(
                base_url=self.s.llm_base_url,
                api_key=self.s.llm_api_key,
                timeout=self.s.llm_timeout_s,
                max_retries=2,
            )
        return self._client

    def _price(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1_000_000 * self.s.llm_input_cost_per_mtok
            + output_tokens / 1_000_000 * self.s.llm_output_cost_per_mtok
        )

    # -- public surface -----------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self.s.llm_mode == "stub":
            handler = StubRegistry.get() or _default_stub
            resp = handler(messages, tools)
            self.total = self.total + resp.usage
            return resp

        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.s.llm_model,
            "messages": messages,
            "temperature": self.s.llm_temperature,
            "max_tokens": max_tokens or self.s.llm_max_tokens,
        }
        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = tool_choice
        if response_format:
            kwargs["response_format"] = response_format

        try:
            raw = self._openai().chat.completions.create(**kwargs)
        except Exception as exc:  # provider SDKs raise a wide family
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000
        choice = raw.choices[0]
        msg = choice.message

        calls: list[ToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__raw__": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        # Reasoning models (Nemotron, DeepSeek-R1 and friends) put their chain
        # of thought in `reasoning_content` and sometimes leave `content` empty
        # when the token budget runs out mid-thought. Without this fallback
        # that looks like the model returning nothing at all.
        text = msg.content or ""
        truncated = choice.finish_reason == "length"
        if not text.strip() and not calls:
            reasoning = getattr(msg, "reasoning_content", None) or ""
            if reasoning.strip():
                text = reasoning.strip()

        u = getattr(raw, "usage", None)
        in_tok = getattr(u, "prompt_tokens", 0) or 0
        out_tok = getattr(u, "completion_tokens", 0) or 0
        usage = Usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=self._price(in_tok, out_tok),
            latency_ms=latency_ms,
            calls=1,
        )
        self.total = self.total + usage

        if truncated and not calls:
            # Surfaced rather than silently returned: a truncated answer is a
            # budget problem, and an agent that treats it as a final answer
            # will state half a rule as though it were the whole one.
            text = (text.rstrip() + "\n\n[truncated: the model hit max_tokens. "
                    "Raise RSA_LLM_MAX_TOKENS.]")

        return LLMResponse(
            text=text,
            tool_calls=calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
            model=raw.model,
        )

    def chat_json(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> tuple[dict[str, Any], Usage]:
        """Chat constrained to a JSON object, with a tolerant fallback parse."""
        resp = self.chat(
            messages,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        text = resp.text.strip()
        try:
            return json.loads(text), resp.usage
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1]), resp.usage
                except json.JSONDecodeError:
                    pass
            raise LLMError(f"model did not return JSON: {text[:200]!r}")
