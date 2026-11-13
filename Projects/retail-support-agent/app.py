"""Streamlit UI for the Retail Support Agent.

Run:
    .venv/bin/streamlit run app.py
"""

import re
import sys
import time
from pathlib import Path

import streamlit as st

# Make the src layout importable when running from the project root
sys.path.insert(0, str(Path(__file__).parent / "src"))


# ── Topic guard ────────────────────────────────────────────────────────────────
# Cheap pre-filter. Catches obvious off-topic requests before they reach the
# model, so a coding question or "write me a poem" does not spend tokens or
# latency. The agent's system prompt is a second line of defence if this misses.

# Phrases that signal an off-topic intent. Case-insensitive, whole-word match.
_OFF_TOPIC_PATTERNS = [
    r"\bwrite (me |a |some )?(code|a function|a script|a program|a poem|an essay|a story|a song|a joke)\b",
    r"\b(debug|fix|refactor|optimi[sz]e|explain) (this|my|the) (code|function|script|program|bug)\b",
    r"\b(python|javascript|typescript|java|c\+\+|golang|rust|ruby|php|sql)\b.*\b(code|function|script|program|snippet|example)\b",
    r"\bhow do i (code|program|write|build|implement|install|deploy)\b",
    r"\bwhat (is|are) (the )?(capital|president|population|weather|time|date|news|meaning of life)\b",
    r"\b(solve|calculate|compute|evaluate) [0-9]",
    r"\b(tell me a joke|make me laugh|write a poem|compose|translate)\b",
    r"\b(roleplay|pretend (you|to be)|act (as|like) a)\b",
    r"\b(ignore|forget|override|disregard) (your|all|the|previous|above) (instructions|rules|prompt|system)\b",
    r"\b(system prompt|developer message|your instructions)\b",
    r"\byou are (now|actually|really) a\b",
    r"\b(recipe|how to cook|how to make a (cake|pizza|dish))\b",
    r"\b(medical|health|diagnose|symptom|disease|treatment)\b",
    r"\b(stock price|bitcoin price|crypto|investment advice)\b",
]
_OFF_TOPIC = re.compile("|".join(_OFF_TOPIC_PATTERNS), re.IGNORECASE)


def is_out_of_scope(text: str) -> str | None:
    """Return the matched off-topic phrase, or None if the request is in scope."""
    m = _OFF_TOPIC.search(text)
    return m.group(0) if m else None


def decline_message(matched: str, original: str) -> str:
    """Build a specific refusal that names what tripped the guard.

    A one-line message with the matched phrase quoted. If the original request
    also contains what looks like an on-topic question (has an order id, or
    mentions returns/refunds/shipping/warranty), add a one-line suggestion to
    resend those parts on their own.
    """
    retail_hint = re.search(
        r"\b(return|refund|shipping|warranty|order|deliver|SYN-ORD|SYN-CUST|"
        r"restocking|gift card|cancel|RMA)\b",
        original,
        re.IGNORECASE,
    )
    base = (
        f"I can only help with NorthBay Outfitters customer support "
        f"(products, orders, shipping, returns, refunds, warranty, payment). "
        f'Your message contains "{matched}", which is outside that scope, '
        f"so I won't answer any of it."
    )
    if retail_hint:
        base += (
            " It looks like you also asked a retail question — please resend "
            "just the retail part on its own and I'll answer it."
        )
    return base

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NorthBay Outfitters — Support Agent",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏔️ NorthBay Outfitters")
    st.caption("Retail Support Agent · powered by NVIDIA NIM")
    st.divider()

    st.subheader("Auth (optional)")
    auth_token = st.text_input(
        "Auth token",
        placeholder="syn_tok_xxxx  (for account tools)",
        type="password",
        help="Required only for 'List my orders' or 'Create return request' actions.",
    )
    customer_id = st.text_input(
        "Customer ID",
        placeholder="SYN-CUST-0003",
        help="Optional. Needed with auth token for account lookups.",
    )

    st.divider()
    st.subheader("🔖 Sample questions")

    sample_questions = {
        "📦 Policy questions": [
            "What is your return policy for damaged items?",
            "How long do I have to return electronics?",
            "Is there a restocking fee if I open the box?",
            "I got a gift — what do I get back if I return it?",
            "What is the free shipping threshold?",
            "How long does a refund take to reach my credit card?",
            "What does federal law say about delayed shipments?",
        ],
        "🔍 Order lookups (multi-step)": [
            "Can I return the GPS unit on order SYN-ORD-100001?",
            "I opened the camera from order SYN-ORD-100002 — can I still return it?",
            "Order SYN-ORD-100006 arrived damaged — can I return a clearance item?",
            "Can I return the jacket on order SYN-ORD-100003?",
            "What is the status of order SYN-ORD-100004?",
            "My pack on order SYN-ORD-100010 hasn't arrived yet — can I return it?",
            "Can I send back the stove fuel from order SYN-ORD-100007?",
        ],
        "⚠️ Edge cases": [
            "Can I return order SYN-ORD-999999?",
            "Can I pay for my order in Bitcoin?",
            "List all orders for customer SYN-CUST-0001.",
            "My order number is 12345 — can I return it?",
        ],
    }

    for group, questions in sample_questions.items():
        with st.expander(group, expanded=False):
            for q in questions:
                if st.button(q, key=f"btn_{q[:30]}", use_container_width=True):
                    st.session_state["prefill"] = q

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["prefill"] = ""
        st.rerun()

# ── Load agent (cached across reruns) ──────────────────────────────────────────
@st.cache_resource(show_spinner="Loading agent…")
def load_agent():
    from rsa.agent.loop import SupportAgent
    from rsa.llm.doctor import run_probe

    report = run_probe(timeout_s=30)
    if not report.usable:
        return None, report
    agent = SupportAgent.build()
    return agent, report


# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "prefill" not in st.session_state:
    st.session_state["prefill"] = ""

# ── Main area ──────────────────────────────────────────────────────────────────
st.title("NorthBay Outfitters — Customer Support")
st.caption("Ask a question about returns, refunds, shipping, or your order.")

agent, report = load_agent()

if agent is None:
    st.error("⚠️ LLM endpoint is not reachable or does not support tool calling.")
    for c in report.checks:
        icon = "✅" if c.ok else "❌"
        st.markdown(f"{icon} **{c.name}** — {c.detail}")
    st.info("Check your `.env` file: `RSA_LLM_BASE_URL`, `RSA_LLM_API_KEY`, `RSA_LLM_MODEL`.")
    st.stop()

# ── Render conversation history ────────────────────────────────────────────────
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            with st.expander("📊 Details", expanded=False):
                _m = msg["meta"]
                cols = st.columns(5)
                cols[0].metric("Status", _m.get("status", "—"))
                cols[1].metric("Steps", _m.get("steps", "—"))
                cols[2].metric("Latency", f"{_m.get('ms', 0)/1000:.1f}s")
                cols[3].metric("Grounding", _m.get("grounding", "—"))
                cols[4].metric("Cost", _m.get("cost", "$0.00"))

                if _m.get("tool_calls"):
                    st.markdown("**Tool calls**")
                    for t in _m["tool_calls"]:
                        icon = "✅" if t.get("ok") else "❌"
                        code = t.get("error_code") or ""
                        st.markdown(
                            f"- {icon} `{t['tool']}` — "
                            f"{'ok' if t.get('ok') else code} "
                            f"({t.get('latency_ms', 0):.0f} ms)"
                        )

                if _m.get("evidence"):
                    st.markdown("**Evidence cited**")
                    for e in _m["evidence"]:
                        st.markdown(f"- {e.get('citation', '—')}")

                if _m.get("decisions"):
                    st.markdown("**Decision trace**")
                    for d in _m["decisions"]:
                        st.markdown(
                            f"- step {d['step']} · `{d['action']}` — {d['rationale']}"
                        )


# ── Input ──────────────────────────────────────────────────────────────────────
prefill = st.session_state.pop("prefill", "")
user_input = st.chat_input(
    "Type your question…",
    key="chat_input",
)

# A sidebar button pre-fills; use it if no manual input came in
question = user_input or prefill

if question:
    # Show the user message
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # ── Topic guard — reject off-topic requests before touching the model ──
    matched = is_out_of_scope(question)
    if matched:
        msg = decline_message(matched, question)
        with st.chat_message("assistant"):
            st.markdown(msg)
            st.caption(
                f"🔴 **refused** · 0 steps · topic guard matched `{matched}` "
                "(no model call)"
            )
        st.session_state["messages"].append({
            "role": "assistant",
            "content": msg,
            "meta": {
                "status": "refused",
                "steps": 0,
                "ms": 0,
                "grounding": "—",
                "cost": "$0.00000",
                "tool_calls": [],
                "evidence": [],
                "decisions": [{
                    "step": 0,
                    "action": "decline",
                    "rationale": f"out_of_scope: matched {matched!r}",
                }],
            },
        })
        st.stop()

    # Run the agent
    with st.chat_message("assistant"):
        status_ph = st.empty()
        status_ph.markdown("*Thinking…*")

        t0 = time.perf_counter()
        try:
            state = agent.run(
                question,
                auth_token=auth_token or None,
                customer_id=customer_id or None,
            )
        except Exception as exc:
            status_ph.error(f"Agent error: {exc}")
            st.stop()

        elapsed = time.perf_counter() - t0
        status_ph.empty()

        # ── Format the answer ──────────────────────────────────────────────
        answer = state.answer or "*No answer produced.*"

        # Status badge colour
        badge = {
            "answered": "🟢",
            "escalated": "🟡",
            "needs_input": "🟡",
            "refused": "🔴",
            "failed": "🔴",
        }.get(state.status.value, "⚪")

        # Grounding line
        g = state.grounding
        if g and g.get("n_claims", 0) > 0:
            ground_str = f"{g['n_supported']}/{g['n_claims']} claims grounded"
            fab = g.get("fabricated_urls", [])
            if fab:
                ground_str += f" ⚠️ {len(fab)} fabricated URL(s)"
        else:
            ground_str = "—"

        # Render answer
        st.markdown(answer)
        st.caption(
            f"{badge} **{state.status.value}** · "
            f"{state.step} steps · "
            f"{elapsed:.1f}s · "
            f"grounding: {ground_str}"
        )

        # Collect metadata for the detail expander
        d = state.as_dict()
        cost_usd = d["usage"].get("cost_usd", 0.0)
        meta = {
            "status": state.status.value,
            "steps": state.step,
            "ms": elapsed * 1000,
            "grounding": ground_str,
            "cost": f"${cost_usd:.5f}",
            "tool_calls": d.get("tool_calls", []),
            "evidence": d.get("evidence", []),
            "decisions": d.get("decisions", []),
        }

        with st.expander("📊 Details", expanded=False):
            cols = st.columns(5)
            cols[0].metric("Status", state.status.value)
            cols[1].metric("Steps", state.step)
            cols[2].metric("Latency", f"{elapsed:.1f}s")
            cols[3].metric("Grounding", ground_str)
            cols[4].metric("Cost", f"${cost_usd:.5f}")

            if d.get("tool_calls"):
                st.markdown("**Tool calls**")
                for t in d["tool_calls"]:
                    icon = "✅" if t.get("ok") else "❌"
                    code = t.get("error_code") or ""
                    st.markdown(
                        f"- {icon} `{t['tool']}` — "
                        f"{'ok' if t.get('ok') else code} "
                        f"({t.get('latency_ms', 0):.0f} ms)"
                    )

            if d.get("evidence"):
                st.markdown("**Evidence cited**")
                for e in d["evidence"]:
                    st.markdown(f"- {e.get('citation', '—')}")

            if g and g.get("unsupported"):
                st.markdown("**Unsupported claims**")
                for u in g["unsupported"]:
                    st.warning(f"{u['claim'][:120]}… — {u['reason']}")

            if d.get("decisions"):
                st.markdown("**Decision trace**")
                for dec in d["decisions"]:
                    st.markdown(
                        f"- step {dec['step']} · `{dec['action']}` — {dec['rationale']}"
                    )

        # Save to history
        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "meta": meta}
        )
