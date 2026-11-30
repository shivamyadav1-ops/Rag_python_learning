"""Reusable rendering helpers for the Streamlit UI."""

import html
from typing import Any, Optional

import altair as alt
import pandas as pd
import streamlit as st

ACCENT = "#818cf8"
STATUS_ICON = {"good": "✓", "warn": "!", "bad": "✕", "accent": "", "": ""}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt(value: Any, spec: str = ".3f", suffix: str = "", none: str = "—") -> str:
    if value is None:
        return none
    try:
        return f"{value:{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def fmt_s(seconds: Optional[float]) -> str:
    if seconds is None:
        return "—"
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def fmt_cost(usd: Optional[float]) -> str:
    if usd is None:
        return "—"
    return "$0" if usd == 0 else (f"${usd:.6f}" if usd < 0.01 else f"${usd:.4f}")


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def pill(text: str, tone: str = "") -> str:
    icon = STATUS_ICON.get(tone, "")
    prefix = f"{icon} " if icon else ""
    return f'<span class="pill {tone}">{prefix}{text}</span>'


def pill_row(pills: list[str]) -> None:
    st.markdown(f'<div class="pill-row">{"".join(pills)}</div>', unsafe_allow_html=True)


def kpi_grid(items: list[dict]) -> None:
    """items: {label, value, sub?, tone?(good|warn|bad|accent), help?}"""
    cards = []
    for it in items:
        tone = it.get("tone", "")
        sub = it.get("sub")
        title = html.escape(it.get("help", ""), quote=True)
        icon = STATUS_ICON.get(tone, "") if tone in ("good", "warn", "bad") else ""
        value = f'{html.escape(str(it["value"]))}' + (f' <span style="font-size:0.85rem;opacity:.8">{icon}</span>' if icon else "")
        cards.append(
            f'<div class="kpi {tone}" title="{title}">'
            f'<div class="kpi-label">{html.escape(it["label"])}</div>'
            f'<div class="kpi-value">{value}</div>'
            + (f'<div class="kpi-sub">{html.escape(str(sub))}</div>' if sub else "")
            + "</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def section(title: str, caption: str = "") -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-cap">{caption}</div>', unsafe_allow_html=True)


def get_doc_badge(content_type: str) -> str:
    ctype = (content_type or "").lower()
    for key, label in (("table", "Table"), ("flowchart", "Flowchart"), ("scanned", "Scanned"),
                       ("figure", "Figure"), ("image", "Figure"), ("pdf", "PDF"),
                       ("email", "Email"), ("transcript", "Transcript")):
        if key in ctype:
            cls = "figure" if key == "image" else key
            return f'<span class="badge badge-{cls}">{label}</span>'
    return '<span class="badge badge-default">Text</span>'


def hbar(df: pd.DataFrame, x: str, y: str, x_title: str, fmt_: str = ".3f", height: int = 220):
    """Single-series horizontal bar chart with tooltips."""
    return (
        alt.Chart(df)
        .mark_bar(color=ACCENT, cornerRadiusEnd=4, height={"band": 0.62})
        .encode(
            x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(grid=True, gridOpacity=0.15)),
            y=alt.Y(f"{y}:N", sort=None, title=None),
            tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=fmt_)],
        )
        .properties(height=height)
        .configure_view(strokeWidth=0)
    )


# ---------------------------------------------------------------------------
# Latency waterfall (sequential stages with start offsets)
# ---------------------------------------------------------------------------
def waterfall(stages: list[tuple[str, float, float, bool]], total: float) -> None:
    """stages: (label, start_s, duration_s, dim). Bars are positioned on a shared time axis."""
    total = max(total, 1e-9)
    rows = []
    for label, start, dur, dim in stages:
        left = start / total * 100
        width = max(dur / total * 100, 0.4)
        tip = html.escape(f"{label}: {fmt_s(dur)} (starts at {fmt_s(start)})", quote=True)
        rows.append(
            f'<div class="wf-row" title="{tip}"><div class="wf-label">{html.escape(label)}</div>'
            f'<div class="wf-track"><div class="wf-bar{" dim" if dim else ""}" style="left:{left:.2f}%;width:{min(width, 100 - left):.2f}%"></div></div>'
            f'<div class="wf-val">{fmt_s(dur)}</div></div>'
        )
    axis = (f'<div class="wf-axis"><div></div><div><span>0</span><span>{fmt_s(total / 2)}</span>'
            f'<span>{fmt_s(total)}</span></div><div></div></div>')
    st.markdown(f'<div class="wf">{"".join(rows)}{axis}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def render_image_link(url: str, caption: str) -> None:
    st.image(url, caption=caption, width="stretch")
    st.markdown(
        f'<a href="{html.escape(url, quote=True)}" target="_blank" style="font-size:0.82rem;color:#a5b4fc;text-decoration:none;">🔗 Open full image</a>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📚 Retrieved context · {len(sources)} chunks"):
        for i, src in enumerate(sources, start=1):
            bits = [f'<span class="pill"><b>#{i}</b></span>',
                    get_doc_badge(src.get("content_type", src.get("doc_type", "text"))),
                    f'<span class="src" title="{html.escape(str(src.get("source", "")), quote=True)}">{html.escape(str(src.get("source", "Unknown")))}</span>']
            if src.get("distance") is not None:
                bits.append(pill(f"similarity <b>{1 - src['distance']:.3f}</b>"))
            if src.get("rerank_score") is not None:
                bits.append(pill(f"rerank <b>{src['rerank_score']:.2f}</b>", "accent"))
            if src.get("retrieval_rank") is not None and src.get("rerank_rank") is not None:
                move = src["retrieval_rank"] - src["rerank_rank"]
                arrow = f"▲{move}" if move > 0 else (f"▼{-move}" if move < 0 else "=")
                bits.append(pill(f"vector #{src['retrieval_rank']} → #{src['rerank_rank']} {arrow}"))
            st.markdown(
                f'<div class="source-box"><div class="source-head">{"".join(bits)}</div>'
                f'<div class="source-body">{html.escape(src.get("content", ""))}</div></div>',
                unsafe_allow_html=True,
            )
            img_url = src.get("image_url") or src.get("cloudinary_url")
            if img_url:
                render_image_link(img_url, f"🖼️ {src.get('source', 'Figure')}")


# ---------------------------------------------------------------------------
# Answer summary pills (shown directly under each answer)
# ---------------------------------------------------------------------------
def answer_pills(m: dict) -> None:
    lat, out, cost, cache, q = m["latency"], m["output"], m["cost"], m["cache"], m.get("quality", {})
    pills = [pill(f"⏱ <b>{fmt_s(lat.get('total_s'))}</b>")]
    if m.get("error"):
        pills.append(pill("LLM call failed · not billed", "bad"))
    if lat.get("ttft_s") is not None:
        pills.append(pill(f"first token <b>{fmt_s(lat['ttft_s'])}</b>"))
    tokens = (m["input"].get("prompt_tokens") or 0) + (out.get("completion_tokens") or 0)
    pills.append(pill(f"<b>{tokens:,}</b> tokens"))
    pills.append(pill(f"<b>{fmt_cost(cost['total_cost'])}</b>"))
    if cache["hit"]:
        pills.append(pill(f"cache hit · {fmt(cache.get('best_similarity'), '.2f')}", "good"))
    elif cache["enabled"]:
        pills.append(pill("cache miss"))
    g = (q.get("grounding") or {})
    if g.get("applicable") and g.get("score") is not None:
        s = g["score"]
        tone = "good" if s >= 0.8 else ("warn" if s >= 0.5 else "bad")
        pills.append(pill(f"grounded <b>{g['n_supported']}/{g['n_assessed']}</b> claims", tone))
    if g.get("numbers_not_in_context"):
        pills.append(pill(f"numbers not in context: {', '.join(g['numbers_not_in_context'][:3])}", "bad"))
    if g.get("fabricated_urls"):
        pills.append(pill(f"{len(g['fabricated_urls'])} URL(s) not in context", "bad"))
    if q.get("confidence") is not None:
        tone = "warn" if q.get("low_confidence") else "good"
        pills.append(pill(f"retrieval confidence <b>{q['confidence']:.2f}</b>", tone))
    if q.get("guardrail_triggered"):
        pills.append(pill("LLM skipped: low confidence", "warn"))
    if q.get("truncated"):
        pills.append(pill("answer truncated (max tokens)", "warn"))
    pill_row(pills)


# ---------------------------------------------------------------------------
# Grounding detail
# ---------------------------------------------------------------------------
def render_grounding(g: dict) -> None:
    if not g:
        st.caption("Grounding check was off for this answer.")
        return
    if not g.get("applicable"):
        st.info(f"Grounding not applicable: {g.get('note', '')}")
        return
    rows = []
    for c in g["claims"]:
        icon = {"supported": "✓", "unsupported": "✕", "unassessable": "–"}[c["verdict"]]
        nums = f"words {c['lexical']:.2f}" if c["verdict"] != "unassessable" else ""
        if c.get("semantic") is not None:
            nums += f" · sem {c['semantic']:.2f}"
        if c.get("best_chunk"):
            nums += f" · chunk #{c['best_chunk']}"
        rows.append(
            f'<div class="claim {c["verdict"]}"><div class="ico">{icon}</div>'
            f'<div>{html.escape(c["text"])}<div class="why">{html.escape(c["reason"])}</div></div>'
            f'<div class="nums">{nums}</div></div>'
        )
    st.markdown(f'<div class="wf">{"".join(rows)}</div>', unsafe_allow_html=True)
    st.caption(
        "✓ supported · ✕ unsupported · – too short to assess. Offline lexical/semantic check against the "
        "retrieved chunks (no LLM). Heuristic: use the Faithfulness judge metric in 🧪 Evaluation for a stronger check."
    )


# ---------------------------------------------------------------------------
# Full per-answer metrics panel
# ---------------------------------------------------------------------------
def render_metrics(m: dict, key: str, expanded: bool = False) -> None:
    lat, inp, chk, out, cost, cache = m["latency"], m["input"], m["chunks"], m["output"], m["cost"], m["cache"]
    q = m.get("quality", {})
    g = q.get("grounding") or {}
    est = "" if out.get("usage_reported") else " (est.)"

    with st.expander("📊 Technical metrics", expanded=expanded):
        t_lat, t_q, t_in, t_chunks, t_out, t_cost, t_cache = st.tabs(
            ["⏱️ Latency", "🛡️ Quality", "📥 Input", "🧩 Chunks", "📤 Output", "💰 Cost", "🗄️ Cache"]
        )

        with t_lat:
            kpi_grid([
                {"label": "Total", "value": fmt_s(lat.get("total_s")), "tone": "accent"},
                {"label": "Time to first token", "value": fmt_s(lat.get("ttft_s"))},
                {"label": "Retrieval pipeline", "value": fmt_s(lat.get("retrieval_pipeline_s")), "sub": "embed + search + rerank"},
                {"label": "LLM generation", "value": fmt_s(lat.get("generation_s"))},
                {"label": "Grounding check", "value": fmt_s(lat.get("grounding_s"))},
            ])
            order = [
                ("Query embedding", "embed_s", False), ("Cache lookup", "cache_lookup_s", False),
                ("Vector search", "retrieval_s", False), ("Rerank", "rerank_s", False),
                ("LLM · until first token", "ttft_s", False), ("LLM · streaming", "stream_s", True),
                ("Grounding check", "grounding_s", False),
            ]
            if lat.get("ttft_s") is None and lat.get("generation_s"):
                # failed or non-streamed call: show the whole LLM wait as one stage
                order[4] = ("LLM call" + (" (failed)" if m.get("error") else ""), "generation_s", False)
            stages, cursor = [], 0.0
            for label, k, dim in order:
                v = lat.get(k)
                if v is None:
                    continue
                stages.append((label, cursor, v, dim))
                cursor += v
            if stages:
                waterfall(stages, max(lat.get("total_s") or 0, cursor))
                st.caption("Stages run in sequence; bar position = when the stage started. Hover a row for details.")

        with t_q:
            score = g.get("score") if g.get("applicable") else None
            g_tone = "" if score is None else ("good" if score >= 0.8 else ("warn" if score >= 0.5 else "bad"))
            conf = q.get("confidence")
            kpi_grid([
                {"label": "Grounding score", "value": fmt(score, ".0%") if score is not None else "n/a", "tone": g_tone,
                 "sub": f"{g.get('n_supported', 0)}/{g.get('n_assessed', 0)} claims supported" if g.get("applicable") else g.get("note", "")},
                {"label": "Unsupported claims", "value": g.get("n_unsupported", 0) if g.get("applicable") else "—",
                 "tone": "bad" if g.get("n_unsupported") else ("good" if g.get("applicable") else "")},
                {"label": "Numbers not in context", "value": len(g.get("numbers_not_in_context", [])),
                 "tone": "bad" if g.get("numbers_not_in_context") else "good",
                 "sub": ", ".join(g.get("numbers_not_in_context", [])[:4]) or "none"},
                {"label": "URLs not in context", "value": len(g.get("fabricated_urls", [])),
                 "tone": "bad" if g.get("fabricated_urls") else "good"},
                {"label": "Retrieval confidence", "value": fmt(conf, ".3f"),
                 "tone": "" if conf is None else ("warn" if q.get("low_confidence") else "good"),
                 "sub": f"top-1 similarity · threshold {fmt(q.get('threshold'), '.2f')}"},
                {"label": "Truncated", "value": "Yes" if q.get("truncated") else "No", "tone": "warn" if q.get("truncated") else "good",
                 "sub": f"finish reason: {out.get('finish_reason') or '—'}"},
            ])
            if q.get("guardrail_triggered"):
                st.warning("Retrieval confidence was below the threshold, so the LLM was not called.")
            render_grounding(g)
            for u in g.get("fabricated_urls", []):
                st.error(f"URL in the answer that is not in any retrieved chunk: {u}")

        with t_in:
            kpi_grid([
                {"label": "Question", "value": f"{inp['query_tokens']} tok", "sub": f"{inp['query_chars']} chars · {inp['query_words']} words"},
                {"label": "Prompt tokens" + est, "value": fmt(inp.get("prompt_tokens"), ","), "tone": "accent"},
                {"label": "System prompt", "value": f"{inp['system_prompt_tokens']} tok"},
                {"label": "Context", "value": f"{inp.get('context_tokens', 0):,} tok", "sub": f"{inp.get('context_chars', 0):,} chars"},
                {"label": "Context share", "value": fmt(inp.get("context_share_pct"), ".0f", "%"), "sub": "of prompt tokens"},
            ])
            if inp.get("prompt_tokens"):
                parts = pd.DataFrame([
                    {"Part": "System prompt", "Tokens": inp["system_prompt_tokens"]},
                    {"Part": "Retrieved context", "Tokens": inp.get("context_tokens", 0)},
                    {"Part": "Question + template", "Tokens": max(0, inp["prompt_tokens"] - inp["system_prompt_tokens"] - inp.get("context_tokens", 0))},
                ])
                st.altair_chart(hbar(parts, "Tokens", "Part", "Tokens", ",.0f", 140), width="stretch", key=f"in_{key}")

        with t_chunks:
            kpi_grid([
                {"label": "Candidates → kept", "value": f"{chk['fetched']} → {chk['returned']}", "tone": "accent",
                 "sub": "reranker on" if chk["reranker_enabled"] else "vector order"},
                {"label": "Unique sources", "value": chk["unique_sources"]},
                {"label": "Similarity (best / mean)", "value": f"{fmt(1 - chk['distance']['min'] if chk['distance']['min'] is not None else None, '.3f')}",
                 "sub": f"mean {fmt(1 - chk['distance']['mean'] if chk['distance']['mean'] is not None else None, '.3f')}"},
                {"label": "Rerank (top / lowest kept)", "value": fmt(chk["rerank"]["max"], ".2f"), "sub": f"lowest {fmt(chk['rerank']['min'], '.2f')}"},
                {"label": "Promoted by reranker", "value": chk.get("promoted", 0), "sub": "kept chunks from outside vector top-N"},
                {"label": "Avg chunk size", "value": fmt(chk.get("avg_chunk_chars"), ",.0f", " ch")},
            ])
            if chk.get("reranker_error"):
                st.warning(f"Reranker failed, fell back to vector order: {chk['reranker_error']}")
            if chk.get("content_types"):
                pill_row([pill(f"{html.escape(k)} <b>×{v}</b>") for k, v in chk["content_types"].items()])
            if chk.get("table"):
                st.dataframe(
                    pd.DataFrame(chk["table"]), hide_index=True, width="stretch", key=f"chk_{key}",
                    column_config={
                        "Cosine sim": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                    },
                )

        with t_out:
            kpi_grid([
                {"label": "Completion tokens" + est, "value": fmt(out.get("completion_tokens"), ","), "tone": "accent"},
                {"label": "Throughput", "value": fmt(out.get("tokens_per_s"), ".0f", " tok/s")},
                {"label": "Answer length", "value": f"{out['answer_words']:,} words", "sub": f"{out['answer_chars']:,} chars"},
                {"label": "Finish reason", "value": out.get("finish_reason") or "—",
                 "tone": "warn" if out.get("finish_reason") == "length" else ""},
                {"label": "Reasoning tokens (est.)", "value": out.get("reasoning_tokens", 0)},
                {"label": "Declined to answer", "value": "Yes" if out.get("refusal") else "No"},
            ])
            if out.get("reasoning_text"):
                with st.popover("Show model reasoning"):
                    st.text(out["reasoning_text"])

        with t_cost:
            kpi_grid([
                {"label": "Total cost", "value": fmt_cost(cost["total_cost"]), "tone": "accent"},
                {"label": "Input", "value": fmt_cost(cost["input_cost"]), "sub": f"{fmt(inp.get('prompt_tokens'), ',')} tok @ ${cost['input_price_per_m']}/1M"},
                {"label": "Output", "value": fmt_cost(cost["output_cost"]), "sub": f"{fmt(out.get('completion_tokens'), ',')} tok @ ${cost['output_price_per_m']}/1M"},
                {"label": "Saved by cache", "value": fmt_cost(cache.get("saved_cost")) if cache["hit"] else "—",
                 "tone": "good" if cache["hit"] else "", "sub": f"{fmt_s(cache.get('saved_latency_s'))} faster" if cache["hit"] else ""},
            ])
            st.caption("Prices come from the sidebar. Set them to your provider's real rates.")

        with t_cache:
            res = "HIT" if cache["hit"] else ("MISS" if cache["enabled"] else "OFF")
            kpi_grid([
                {"label": "Result", "value": res, "tone": "good" if cache["hit"] else ""},
                {"label": "Best similarity", "value": fmt(cache.get("best_similarity"), ".3f"), "sub": f"threshold {fmt(cache.get('threshold'), '.2f')}"},
                {"label": "Lookup time", "value": fmt_s(lat.get("cache_lookup_s"))},
                {"label": "Entry age", "value": fmt(cache.get("age_seconds"), ",.0f", " s") if cache["hit"] else "—"},
            ])
            if cache.get("reason"):
                st.caption(f"Lookup result: {cache['reason']}")
            if cache["hit"]:
                st.markdown(f"**Matched cached question:** {cache.get('matched_question', '')}")
            if cache.get("stored"):
                st.caption("This answer was stored in the semantic cache.")

        st.caption(f"Model `{m['model']}` · temperature {m['temperature']} · {m['timestamp']}"
                   + ("" if out.get("usage_reported") else " · *est.* = tiktoken estimate"))
