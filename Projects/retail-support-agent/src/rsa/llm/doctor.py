"""Endpoint capability probe.

The agent needs four things from the model endpoint, and a failure in any one
of them shows up much later as confusing agent behaviour. This probes them
directly and reports what is actually supported, so the configuration is
diagnosed in one command rather than inferred from a broken run:

  1. reachability        — is anything listening, and is the model served
  2. plain chat          — does a completion come back with content
  3. tool calling        — the agent is a tool loop; without this it cannot work
  4. JSON mode           — used by the LLM grounding judge (optional)

It also detects reasoning models that return their answer in
`reasoning_content` with an empty `content`, which otherwise looks like the
model returning nothing.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from rsa.config import get_settings

PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_order",
        "description": "Fetch an order by its identifier.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "e.g. SYN-ORD-100001"}
            },
            "required": ["order_id"],
        },
    },
}


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    latency_ms: float | None = None


@dataclass
class Report:
    base_url: str
    model: str
    checks: list[Check] = field(default_factory=list)
    served_models: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        required = {"reachable", "model served", "chat completion", "tool calling"}
        return all(c.ok for c in self.checks if c.name in required)

    def add(self, name: str, ok: bool, detail: str = "",
            latency_ms: float | None = None) -> Check:
        c = Check(name, ok, detail, latency_ms)
        self.checks.append(c)
        return c


def _headers(key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def run_probe(timeout_s: float = 60.0) -> Report:
    s = get_settings()
    base = s.llm_base_url.rstrip("/")
    rep = Report(base_url=base, model=s.llm_model)
    headers = _headers(s.llm_api_key)

    # 1. reachability ------------------------------------------------------
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=min(timeout_s, 20.0)) as c:
            r = c.get(f"{base}/models", headers=headers)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 200:
            try:
                rep.served_models = [m["id"] for m in r.json().get("data", [])]
            except Exception:
                rep.served_models = []
            rep.add("reachable", True, f"HTTP 200, {len(rep.served_models)} models", ms)
        else:
            rep.add("reachable", False,
                    f"HTTP {r.status_code}: {r.text[:200]}", ms)
            return rep
    except httpx.HTTPError as exc:
        rep.add("reachable", False, f"{type(exc).__name__}: {exc}")
        rep.notes.append(
            f"Nothing is listening on {base}. If this is a self-hosted NIM or "
            f"vLLM server, start it first; if you meant the hosted endpoint, "
            f"set RSA_LLM_BASE_URL to it."
        )
        return rep

    # 2. is the configured model served -----------------------------------
    if rep.served_models:
        served = s.llm_model in rep.served_models
        rep.add("model served", served,
                s.llm_model if served
                else f"{s.llm_model!r} not in: {', '.join(rep.served_models[:6])}")
        if not served:
            rep.notes.append(
                f"Set RSA_LLM_MODEL to one the endpoint serves, e.g. "
                f"{rep.served_models[0]!r}."
            )
    else:
        rep.add("model served", True, "endpoint lists no models; assuming served")

    def post(payload: dict[str, Any]) -> tuple[int, Any, float]:
        t = time.perf_counter()
        with httpx.Client(timeout=timeout_s) as c:
            r = c.post(f"{base}/chat/completions", headers=headers, json=payload)
        ms = (time.perf_counter() - t) * 1000
        try:
            return r.status_code, r.json(), ms
        except Exception:
            return r.status_code, {"raw": r.text[:300]}, ms

    # 3. plain chat ---------------------------------------------------------
    try:
        code, body, ms = post({
            "model": s.llm_model,
            "messages": [{"role": "user",
                          "content": "Reply with exactly: ok"}],
            "max_tokens": s.llm_max_tokens,
            "temperature": 0,
        })
        if code == 200 and "choices" in body:
            msg = body["choices"][0].get("message", {}) or {}
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            usage = body.get("usage") or {}
            if content:
                rep.add("chat completion", True,
                        f"{content[:60]!r}, {usage.get('total_tokens', '?')} tokens", ms)
            elif reasoning:
                rep.add("chat completion", True,
                        "content empty, answer arrived in reasoning_content", ms)
                rep.notes.append(
                    "This model returns reasoning_content. The client reads it as "
                    "a fallback when content is empty; keep RSA_LLM_MAX_TOKENS high "
                    "so the visible answer is not cut off by reasoning tokens."
                )
            else:
                rep.add("chat completion", False,
                        f"no content returned; finish_reason="
                        f"{body['choices'][0].get('finish_reason')}", ms)
        else:
            rep.add("chat completion", False,
                    f"HTTP {code}: {json.dumps(body)[:220]}", ms)
    except httpx.HTTPError as exc:
        rep.add("chat completion", False, f"{type(exc).__name__}: {exc}")

    # 4. tool calling -------------------------------------------------------
    try:
        code, body, ms = post({
            "model": s.llm_model,
            "messages": [
                {"role": "system",
                 "content": "You look up orders. Use the tool when given an order id."},
                {"role": "user", "content": "Look up order SYN-ORD-100001 please."},
            ],
            "tools": [PROBE_TOOL],
            "tool_choice": "auto",
            "max_tokens": s.llm_max_tokens,
            "temperature": 0,
        })
        if code == 200 and "choices" in body:
            msg = body["choices"][0].get("message", {}) or {}
            calls = msg.get("tool_calls") or []
            if calls:
                fn = calls[0].get("function", {})
                rep.add("tool calling", True,
                        f"called {fn.get('name')}({fn.get('arguments')})", ms)
            else:
                rep.add("tool calling", False,
                        "accepted `tools` but returned no tool_call; "
                        f"said: {(msg.get('content') or '')[:120]!r}", ms)
                rep.notes.append(
                    "The endpoint took the tools parameter but did not emit a tool "
                    "call. The agent is a tool loop, so it cannot run against this "
                    "model as configured. Check the server was started with a tool "
                    "parser enabled (vLLM: --enable-auto-tool-choice --tool-call-parser)."
                )
        else:
            rep.add("tool calling", False, f"HTTP {code}: {json.dumps(body)[:220]}", ms)
    except httpx.HTTPError as exc:
        rep.add("tool calling", False, f"{type(exc).__name__}: {exc}")

    # 5. JSON mode (optional) ----------------------------------------------
    try:
        code, body, ms = post({
            "model": s.llm_model,
            "messages": [{"role": "user",
                          "content": 'Return {"ok": true} and nothing else.'}],
            "response_format": {"type": "json_object"},
            "max_tokens": s.llm_max_tokens,
            "temperature": 0,
        })
        ok = code == 200 and "choices" in body
        detail = "supported" if ok else f"HTTP {code}: {json.dumps(body)[:160]}"
        rep.add("json mode (optional)", ok, detail, ms)
        if not ok:
            rep.notes.append(
                "JSON mode is unsupported. Only the optional LLM grounding judge "
                "uses it; the lexical grounder is unaffected."
            )
    except httpx.HTTPError as exc:
        rep.add("json mode (optional)", False, f"{type(exc).__name__}: {exc}")

    return rep


def render(rep: Report) -> str:
    GREEN, RED, YELLOW, DIM, BOLD, RESET = (
        "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[1m", "\033[0m")
    out = [f"{BOLD}LLM endpoint check{RESET}",
           f"  base_url  {rep.base_url}",
           f"  model     {rep.model}", ""]
    for c in rep.checks:
        optional = "optional" in c.name
        mark = (f"{GREEN}PASS{RESET}" if c.ok
                else (f"{YELLOW}SKIP{RESET}" if optional else f"{RED}FAIL{RESET}"))
        lat = f"{DIM}{c.latency_ms:.0f} ms{RESET}" if c.latency_ms else ""
        out.append(f"  [{mark}] {c.name:22} {lat}")
        if c.detail:
            out.append(f"         {DIM}{c.detail}{RESET}")
    if rep.notes:
        out.append(f"\n{BOLD}Notes{RESET}")
        out.extend(f"  - {n}" for n in rep.notes)
    verdict = (f"{GREEN}usable: the agent can run live{RESET}" if rep.usable
               else f"{RED}not usable: the agent will fall back to stub mode{RESET}")
    out.append(f"\n{verdict}")
    return "\n".join(out)


def main() -> int:  # pragma: no cover
    rep = run_probe()
    print(render(rep))
    return 0 if rep.usable else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
