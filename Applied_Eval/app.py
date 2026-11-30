"""
RAG Intelligence Studio: Streamlit UI for the Applied RAG pipeline.

Tabs
- Chat               : streamed answers with per-answer technical metrics (latency waterfall,
                       grounding, confidence, tokens, cost, chunks, cache)
- Session analytics  : aggregates across every question asked this session
- Evaluation         : free retrieval eval on the goldens + on-demand LLM-judge eval, with history
- Knowledge base     : index health, chunk statistics and the chunk explorer
- Retrieval debugger : raw vector vs reranked ordering for any query
"""

import html
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.evaluation import (
    JUDGE_METRICS,
    evaluate_retrieval,
    evaluate_with_judge,
    knowledge_base_stats,
    list_results,
    load_goldens,
)
from src.generator import MODEL, SYSTEM_PROMPT, build_user_content, stream_answer
from src.grounding import check_grounding
from src.ingest import (
    get_cloudinary_status,
    load_chunks_from_json,
    load_document,
    save_chunks_to_json,
)
from src.metrics import count_tokens, estimate_cost
from src.rag_engine import retrieve_and_rank
from src.reranker import DEFAULT_RERANKER, get_reranker
from src.retriever import build_vectorstore, chunk_documents
from src.semantic_cache import CACHE_TTL_SECONDS, SIMILARITY_THRESHOLD, SemanticCache
from ui.components import (
    ACCENT,
    answer_pills,
    fmt,
    fmt_cost,
    fmt_s,
    hbar,
    kpi_grid,
    pill,
    render_image_link,
    render_metrics,
    render_sources,
    section,
)
from ui.styles import CSS

load_dotenv()

st.set_page_config(page_title="RAG Intelligence Studio", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

CHUNKS_FILE = Path("data/chunks.json")
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
EXAMPLE_QUESTIONS = [
    "What distance metric does Chroma use by default?",
    "How should I choose a chunk size and overlap?",
    "What is the difference between faithfulness and answer relevancy?",
]


# -----------------------------------------------------------------------------
# Cached resources
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading vector store and embeddings...")
def get_vectorstore(chunk_size: int = 750, chunk_overlap: int = 100):
    return build_vectorstore(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@st.cache_resource(show_spinner=False)
def get_semantic_cache(_vs) -> SemanticCache:
    return SemanticCache(embed_fn=_vs.embeddings.embed_query)


@st.cache_resource(show_spinner=False)
def _warm_tokenizer() -> bool:
    count_tokens("warm up")
    return True


def _stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {"min": min(values), "max": max(values), "mean": statistics.fmean(values)}


def load_chunks() -> list:
    if not CHUNKS_FILE.is_file():
        return []
    try:
        return load_chunks_from_json(CHUNKS_FILE)
    except Exception:
        return []


_warm_tokenizer()
vectorstore = get_vectorstore()
sem_cache = get_semantic_cache(vectorstore)
for key, default in (("messages", []), ("metrics_log", []), ("pending_prompt", None)):
    st.session_state.setdefault(key, default)


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🧠 RAG Intelligence Studio</div>'
                '<div class="sidebar-sub">Pipeline controls</div>', unsafe_allow_html=True)

    with st.expander("🤖 Model", expanded=True):
        llm_model = st.selectbox(
            "Generator model",
            options=[
                MODEL,
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                "nvidia/nemotron-3-ultra-550b-a55b",
            ],
            index=0,
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        max_tokens = st.number_input("Max output tokens (0 = model default)", 0, 32768, 0, 256)

    with st.expander("🔁 Retrieval & reranker", expanded=True):
        rerank_enabled = st.toggle("Cross-encoder reranker", value=True)
        if rerank_enabled:
            rerank_model = st.selectbox("Reranker model",
                                        [DEFAULT_RERANKER, "BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3"],
                                        help="Downloaded from Hugging Face on first use.")
            try:
                with st.spinner(f"Loading {rerank_model}..."):
                    get_reranker(rerank_model)
            except Exception as err:
                st.error(f"Could not load reranker: {err}")
            c1, c2 = st.columns(2)
            fetch_k = c1.number_input("Input chunks", 1, 100, 20, 1,
                                      help="How many chunks vector search hands to the reranker.")
            top_n = c2.number_input("Output chunks", 1, int(fetch_k), min(5, int(fetch_k)), 1,
                                    help="How many of the best-scored chunks go to the LLM.")
        else:
            rerank_model = DEFAULT_RERANKER
            top_n = st.slider("Top-K chunks", 1, 20, 5)
            fetch_k = top_n

    with st.expander("🗄️ Semantic cache"):
        cache_enabled = st.toggle("Enable answer cache", value=True,
                                  help="Similar questions reuse a stored answer and skip retrieval + LLM.")
        cache_threshold = st.slider("Similarity threshold", 0.50, 1.00, SIMILARITY_THRESHOLD, 0.01,
                                    disabled=not cache_enabled)
        cache_ttl_min = st.number_input("Entry TTL (minutes)", 1, 60 * 24 * 7, CACHE_TTL_SECONDS // 60, 5,
                                        disabled=not cache_enabled)
        cc1, cc2 = st.columns(2)
        cc1.metric("Cached answers", sem_cache.size())
        if cc2.button("Clear", width="stretch"):
            sem_cache.clear()
            st.rerun()

    with st.expander("🛡️ Quality & guardrails"):
        grounding_enabled = st.toggle("Grounding check on every answer", value=True,
                                      help="Offline check of each claim against the retrieved chunks (no LLM call).")
        confidence_threshold = st.slider(
            "Low-confidence threshold", 0.30, 0.95, DEFAULT_CONFIDENCE_THRESHOLD, 0.01,
            help="Top-1 cosine similarity below this is flagged as low retrieval confidence. "
                 "Calibrate it from the Evaluation tab (lowest top-1 similarity on the goldens).",
        )
        guardrail_enabled = st.toggle("Skip the LLM when confidence is low", value=False,
                                      help="Answer 'not enough information' instead of generating from weak context.")

    with st.expander("💰 Pricing (per 1M tokens)"):
        pc1, pc2 = st.columns(2)
        price_in = pc1.number_input("Input $", min_value=0.0, value=0.10, step=0.05, format="%.4f")
        price_out = pc2.number_input("Output $", min_value=0.0, value=0.40, step=0.05, format="%.4f")
        st.caption("Placeholder rates. Set these to your provider's pricing.")

    with st.expander("📥 Ingest document"):
        uploaded_file = st.file_uploader(
            "PDF, DOCX, image, email or text",
            type=["pdf", "docx", "doc", "png", "jpg", "jpeg", "webp", "eml", "msg", "txt", "md"],
        )
        if uploaded_file is not None and st.button("Ingest file", width="stretch", type="primary"):
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_path = upload_dir / uploaded_file.name
            saved_path.write_bytes(uploaded_file.getbuffer())
            with st.spinner(f"Ingesting {uploaded_file.name}..."):
                try:
                    t0 = time.perf_counter()
                    new_docs = load_document(saved_path)
                    if new_docs:
                        new_chunks = chunk_documents(new_docs, chunk_size=750, chunk_overlap=100, save_json=False)
                        vectorstore.add_documents(new_chunks)
                        existing = load_chunks()
                        kept = [c for c in existing if c.metadata.get("source") != uploaded_file.name]
                        save_chunks_to_json(kept + new_chunks, CHUNKS_FILE)
                        st.success(f"Added {len(new_chunks)} chunks in {time.perf_counter() - t0:.1f} s.")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.warning("No readable content could be extracted from the file.")
                except Exception as err:
                    st.error(f"Ingestion failed: {err}")

    with st.expander("☁️ Cloudinary CDN"):
        cld_status = get_cloudinary_status()
        if cld_status["configured"]:
            st.success(f"Connected: `{cld_status['cloud_name']}`")
        else:
            st.caption("Attach hosted images to chunks and show diagrams in answers.")
            cld_url_input = st.text_input("CLOUDINARY_URL", type="password",
                                          placeholder="cloudinary://key:secret@cloud_name")
            if st.button("Save Cloudinary config", width="stretch"):
                if raw_val := cld_url_input.strip().strip("'\""):
                    cld_val = raw_val
                    while "=" in cld_val and (cld_val.startswith("CLOUDINARY_URL=") or cld_val.startswith("export ")):
                        cld_val = cld_val.split("=", 1)[1].strip().strip("'\"")
                    env_file = Path(".env")
                    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.is_file() else []
                    lines = [l for l in lines if not l.startswith("CLOUDINARY_URL=")]
                    lines.append(f"CLOUDINARY_URL={cld_val}")
                    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    os.environ["CLOUDINARY_URL"] = cld_val
                    st.success("Saved. Reloading...")
                    time.sleep(0.5)
                    st.rerun()

    if st.button("🧹 Clear chat & session metrics", width="stretch"):
        st.session_state.messages = []
        st.session_state.metrics_log = []
        st.rerun()

settings: Dict[str, Any] = {
    "model": llm_model,
    "temperature": temperature,
    "max_tokens": int(max_tokens),
    "rerank_enabled": rerank_enabled,
    "rerank_model": rerank_model,
    "fetch_k": int(fetch_k),
    "top_n": int(top_n),
    "cache_enabled": cache_enabled,
    "cache_threshold": float(cache_threshold),
    "cache_ttl_s": float(cache_ttl_min) * 60,
    "grounding_enabled": grounding_enabled,
    "confidence_threshold": float(confidence_threshold),
    "guardrail_enabled": guardrail_enabled,
    "price_in": float(price_in),
    "price_out": float(price_out),
}


# -----------------------------------------------------------------------------
# Instrumented pipeline for one chat turn
# -----------------------------------------------------------------------------
def _grounding(answer: str, sources: list[dict], lat: dict) -> Optional[dict]:
    if not settings["grounding_enabled"]:
        return None
    t = time.perf_counter()
    report = check_grounding(answer, [s.get("content", "") for s in sources],
                             embed_fn=vectorstore.embeddings.embed_documents).as_dict()
    lat["grounding_s"] = time.perf_counter() - t
    return report


def run_rag_turn(prompt: str) -> Dict[str, Any]:
    t_start = time.perf_counter()
    lat: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": prompt,
        "model": settings["model"],
        "temperature": settings["temperature"],
        "latency": lat,
        "input": {
            "query_chars": len(prompt),
            "query_words": len(prompt.split()),
            "query_tokens": count_tokens(prompt),
            "system_prompt_tokens": count_tokens(SYSTEM_PROMPT),
        },
        "cache": {"enabled": settings["cache_enabled"], "hit": False, "threshold": settings["cache_threshold"]},
        "quality": {"threshold": settings["confidence_threshold"]},
    }
    price = {"input_price_per_m": settings["price_in"], "output_price_per_m": settings["price_out"]}

    # 1. Embed once (shared by cache lookup and retrieval)
    t = time.perf_counter()
    query_vec = vectorstore.embeddings.embed_query(prompt)
    lat["embed_s"] = time.perf_counter() - t

    # 2. Semantic cache
    if settings["cache_enabled"]:
        t = time.perf_counter()
        try:
            hit = sem_cache.lookup(prompt, vector=query_vec, model=settings["model"],
                                   threshold=settings["cache_threshold"], ttl_seconds=settings["cache_ttl_s"])
        except Exception as err:
            hit = {"hit": False, "best_similarity": None, "reason": f"cache error: {err}"}
        lat["cache_lookup_s"] = time.perf_counter() - t
        metrics["cache"].update({k: v for k, v in hit.items() if k not in ("answer", "sources", "original_metrics")})

        if hit["hit"]:
            answer, sources = hit["answer"], hit.get("sources", [])
            original = hit.get("original_metrics") or {}
            st.markdown(answer)
            metrics["quality"]["grounding"] = _grounding(answer, sources, lat)
            dists = [s["distance"] for s in sources if s.get("distance") is not None]
            if dists:
                metrics["quality"]["confidence"] = 1 - min(dists)
            lat["total_s"] = time.perf_counter() - t_start
            lat["retrieval_pipeline_s"] = lat["embed_s"]
            metrics["cache"]["saved_latency_s"] = max(0.0, (original.get("latency", {}).get("total_s") or 0) - lat["total_s"])
            metrics["cache"]["saved_cost"] = (original.get("cost") or {}).get("total_cost", 0.0)
            metrics["input"].update(prompt_tokens=0, context_tokens=0, context_chars=0, context_share_pct=None)
            metrics["chunks"] = {"fetched": 0, "returned": len(sources),
                                 "unique_sources": len({s.get("source") for s in sources}),
                                 "reranker_enabled": False, "distance": _stats([]), "rerank": _stats([]),
                                 "avg_chunk_chars": None, "content_types": {}, "table": []}
            metrics["output"] = {"completion_tokens": 0, "usage_reported": True, "answer_chars": len(answer),
                                 "answer_words": len(answer.split()), "tokens_per_s": None, "finish_reason": "cache",
                                 "reasoning_tokens": 0, "refusal": "enough information" in answer.lower()}
            metrics["cost"] = {**estimate_cost(0, 0, settings["price_in"], settings["price_out"]), **price}
            return {"answer": answer, "sources": sources, "inline_images": [], "metrics": metrics}

    # 3-4. Vector search + rerank
    with st.spinner("Retrieving and reranking..."):
        rr = retrieve_and_rank(vectorstore, prompt, fetch_k=settings["fetch_k"], top_n=settings["top_n"],
                               rerank_enabled=settings["rerank_enabled"], rerank_model=settings["rerank_model"],
                               query_vec=query_vec)
    lat.update(rr["timings"])
    candidates, kept = rr["candidates"], rr["kept"]
    lat["retrieval_pipeline_s"] = lat["embed_s"] + lat["retrieval_s"] + lat.get("rerank_s", 0.0)

    top_n = settings["top_n"]
    kept_ranks = {c["retrieval_rank"]: c for c in kept}
    content_types: Dict[str, int] = {}
    for c in kept:
        content_types[c["content_type"]] = content_types.get(c["content_type"], 0) + 1
    table = []
    for c in candidates:
        r = kept_ranks.get(c["retrieval_rank"], {})
        table.append({
            "To LLM": "✅" if c["retrieval_rank"] in kept_ranks else "",
            "Vector rank": c["retrieval_rank"],
            "Rerank rank": r.get("rerank_rank"),
            "Moved": (c["retrieval_rank"] - r["rerank_rank"]) if r.get("rerank_rank") else None,
            "Cosine sim": round(c["similarity"], 4),
            "Rerank score": round(r["rerank_score"], 3) if r.get("rerank_score") is not None else None,
            "Source": c["source"],
            "Type": c["content_type"],
            "Tokens": count_tokens(c["content"]),
            "Preview": c["content"][:120].replace("\n", " "),
        })
    context_texts = [c["content"] for c in kept]
    context_chars = sum(len(x) for x in context_texts)
    metrics["chunks"] = {
        "fetched": len(candidates),
        "returned": len(kept),
        "unique_sources": len({c["source"] for c in kept}),
        "reranker_enabled": settings["rerank_enabled"] and rr["reranker_error"] is None,
        "reranker_model": settings["rerank_model"] if settings["rerank_enabled"] else None,
        "reranker_error": rr["reranker_error"],
        "distance": _stats([c["distance"] for c in kept]),
        "rerank": _stats([c["rerank_score"] for c in kept if c.get("rerank_score") is not None]),
        "promoted": sum(1 for c in kept if c["retrieval_rank"] > top_n),
        "avg_chunk_chars": context_chars / len(kept) if kept else None,
        "content_types": content_types,
        "table": table,
    }

    # Retrieval confidence (top-1 cosine similarity of the vector search)
    confidence = candidates[0]["similarity"] if candidates else 0.0
    low_conf = confidence < settings["confidence_threshold"]
    metrics["quality"].update(confidence=confidence, low_confidence=low_conf)

    # 5. Generation
    gen_stats: Dict[str, Any] = {}
    if low_conf and settings["guardrail_enabled"]:
        answer = ("I don't have enough information to answer that question. "
                  f"(The best matching chunk only has similarity {confidence:.2f}.)")
        st.markdown(answer)
        metrics["quality"]["guardrail_triggered"] = True
        gen_stats = {"generation_s": 0.0, "usage_reported": True, "prompt_tokens": 0, "completion_tokens": 0,
                     "finish_reason": "guardrail"}
    else:
        if low_conf:
            st.caption(f"⚠️ Low retrieval confidence ({confidence:.2f} < {settings['confidence_threshold']:.2f}). "
                       "The answer may not be supported by the documents.")
        t_gen = time.perf_counter()
        try:
            answer = st.write_stream(stream_answer(prompt, context_texts, gen_stats, model=settings["model"],
                                                   temperature=settings["temperature"],
                                                   max_tokens=settings["max_tokens"] or None))
            answer = answer if isinstance(answer, str) else "".join(map(str, answer))
        except Exception as gen_err:
            # A failed call is not billed: record the time spent waiting, but zero tokens and cost.
            answer = f"Error communicating with LLM API: {gen_err}"
            st.error(answer)
            metrics["error"] = str(gen_err)[:500]
            gen_stats.update(generation_s=time.perf_counter() - t_gen, usage_reported=True, prompt_tokens=0,
                             completion_tokens=0, finish_reason="error", ttft_s=None)
    lat["generation_s"] = gen_stats.get("generation_s")
    lat["ttft_s"] = gen_stats.get("ttft_s")
    if lat["generation_s"] is not None and lat["ttft_s"] is not None:
        lat["stream_s"] = max(0.0, lat["generation_s"] - lat["ttft_s"])

    # Tokens: API-reported usage, else estimate
    context_tokens = count_tokens("\n\n".join(context_texts))
    usage_reported = bool(gen_stats.get("usage_reported"))
    prompt_tokens = gen_stats.get("prompt_tokens") if usage_reported else (
        count_tokens(SYSTEM_PROMPT) + count_tokens(build_user_content(prompt, context_texts)))
    completion_tokens = gen_stats.get("completion_tokens") if usage_reported else count_tokens(answer)
    reasoning_text = gen_stats.get("reasoning_text", "")
    metrics["input"].update(prompt_tokens=prompt_tokens, context_tokens=context_tokens, context_chars=context_chars,
                            context_share_pct=(context_tokens / prompt_tokens * 100) if prompt_tokens else None)
    stream_s = lat.get("stream_s")
    metrics["output"] = {
        "completion_tokens": completion_tokens,
        "usage_reported": usage_reported,
        "answer_chars": len(answer),
        "answer_words": len(answer.split()),
        "tokens_per_s": (completion_tokens / stream_s) if stream_s and completion_tokens else None,
        "finish_reason": gen_stats.get("finish_reason"),
        "reasoning_tokens": count_tokens(reasoning_text),
        "reasoning_text": reasoning_text[:20000],
        "refusal": "enough information" in answer.lower(),
    }
    metrics["quality"]["truncated"] = gen_stats.get("finish_reason") == "length"
    metrics["cost"] = {**estimate_cost(prompt_tokens or 0, completion_tokens or 0,
                                       settings["price_in"], settings["price_out"]), **price}

    # 6. Grounding check
    if not answer.startswith("Error communicating") and not metrics["quality"].get("guardrail_triggered"):
        metrics["quality"]["grounding"] = _grounding(answer, kept, lat)

    # 7. Inline figures
    wants_image = any(kw in prompt.lower() for kw in (
        "image", "img", "picture", "photo", "flowchart", "diagram", "figure", "table", "chart", "visual",
        "show", "display", "illustration", "look like", "draw", "see", "view"))
    images, seen = [], set()
    if wants_image or (kept and kept[0].get("distance", 1.0) < 0.7):
        for src in kept:
            url = src.get("image_url") or src.get("cloudinary_url")
            if url and url not in seen and url not in answer:
                seen.add(url)
                render_image_link(url, f"🖼️ {src.get('source', 'Figure')}")
                images.append({"url": url, "source": src.get("source", "Diagram")})

    lat["total_s"] = time.perf_counter() - t_start
    known = sum(lat.get(k) or 0 for k in ("embed_s", "cache_lookup_s", "retrieval_s", "rerank_s",
                                           "generation_s", "grounding_s"))
    lat["overhead_s"] = max(0.0, lat["total_s"] - known)

    # 8. Store in cache
    if settings["cache_enabled"] and not answer.startswith("Error communicating") \
            and not metrics["quality"].get("guardrail_triggered"):
        try:
            sem_cache.save(prompt, answer, vector=query_vec, model=settings["model"], sources=kept,
                           metrics={"latency": {"total_s": lat["total_s"]},
                                    "cost": {"total_cost": metrics["cost"]["total_cost"]}})
            metrics["cache"]["stored"] = True
        except Exception as err:
            metrics["cache"]["reason"] = f"{metrics['cache'].get('reason', '')} | save failed: {err}"

    return {"answer": answer, "sources": kept, "inline_images": images, "metrics": metrics}


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
indexed_count = len(vectorstore.get().get("ids", []))
st.markdown(
    '<div class="hero"><div class="hero-title">🧠 <span>RAG Intelligence Studio</span></div>'
    '<div class="hero-sub">Retrieval-augmented assistant with full pipeline observability: latency, tokens, '
    'cost, cache, chunk ranking and answer grounding.</div>'
    '<div class="pill-row">'
    + pill(f"model <b>{html.escape(settings['model'].split('/')[-1])}</b>", "accent")
    + (pill(f"reranker <b>{settings['fetch_k']} → {settings['top_n']}</b>", "good") if settings["rerank_enabled"]
       else pill(f"reranker off · top-<b>{settings['top_n']}</b>"))
    + (pill(f"cache on · ≥{settings['cache_threshold']:.2f}", "good") if settings["cache_enabled"] else pill("cache off"))
    + (pill("grounding check on", "good") if settings["grounding_enabled"] else pill("grounding check off"))
    + (pill(f"guardrail <b>&lt;{settings['confidence_threshold']:.2f}</b>", "warn") if settings["guardrail_enabled"] else "")
    + pill(f"<b>{indexed_count}</b> chunks indexed")
    + "</div></div>",
    unsafe_allow_html=True,
)

tab_chat, tab_session, tab_eval, tab_kb, tab_debug = st.tabs(
    ["💬 Chat", "📈 Session analytics", "🧪 Evaluation", "🗂️ Knowledge base", "🔬 Retrieval debugger"]
)


# -----------------------------------------------------------------------------
# TAB: Chat
# -----------------------------------------------------------------------------
with tab_chat:
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown("#### Ask anything about your documents")
        st.caption("Every answer comes with a latency waterfall, grounding check, token, cost, chunk and cache metrics.")
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for col, q in zip(cols, EXAMPLE_QUESTIONS):
            if col.button(q, width="stretch"):
                st.session_state.pending_prompt = q
                st.rerun()

    conversation = st.container()  # keeps messages above the chat input
    for i, msg in enumerate(st.session_state.messages):
        with conversation.chat_message(msg["role"]):
            if msg.get("metrics", {}).get("error"):
                st.error(msg["content"])
            else:
                st.markdown(msg["content"])
            for img in msg.get("inline_images") or []:
                if img["url"] not in msg["content"]:
                    render_image_link(img["url"], f"🖼️ {img.get('source', 'Figure')}")
            if msg.get("metrics"):
                answer_pills(msg["metrics"])
            if msg.get("sources"):
                render_sources(msg["sources"])
            if msg.get("metrics"):
                render_metrics(msg["metrics"], key=f"hist_{i}")

    typed = st.chat_input("Ask a question about your ingested documents...")
    prompt = typed or st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with conversation.chat_message("user"):
            st.markdown(prompt)
        with conversation.chat_message("assistant"):
            turn = run_rag_turn(prompt)
            answer_pills(turn["metrics"])
            if turn["sources"]:
                render_sources(turn["sources"])
            render_metrics(turn["metrics"], key=f"live_{len(st.session_state.messages)}", expanded=True)
        st.session_state.messages.append({"role": "assistant", "content": turn["answer"], "sources": turn["sources"],
                                          "inline_images": turn["inline_images"], "metrics": turn["metrics"]})
        st.session_state.metrics_log.append(turn["metrics"])


# -----------------------------------------------------------------------------
# TAB: Session analytics
# -----------------------------------------------------------------------------
def _line(df: pd.DataFrame, y: str, title: str, fmt_: str, domain=None):
    enc_y = alt.Y(f"{y}:Q", title=title, scale=alt.Scale(domain=domain) if domain else alt.Undefined,
                  axis=alt.Axis(gridOpacity=0.15))
    return (alt.Chart(df).mark_line(color=ACCENT, strokeWidth=2, point=alt.OverlayMarkDef(size=60, color=ACCENT))
            .encode(x=alt.X("#:O", title="Question"), y=enc_y,
                    tooltip=["#", "Question", "Cache", alt.Tooltip(f"{y}:Q", format=fmt_)])
            .properties(height=220).configure_view(strokeWidth=0))


with tab_session:
    log = st.session_state.metrics_log
    if not log:
        st.info("Ask a question in the Chat tab. Metrics for every answer are aggregated here.")
    else:
        rows = []
        for n, m in enumerate(log, start=1):
            lat, inp, out, chk, q = m["latency"], m["input"], m["output"], m["chunks"], m.get("quality", {})
            g = q.get("grounding") or {}
            rows.append({
                "#": n, "Time": m["timestamp"], "Question": m["question"], "Model": m["model"].split("/")[-1],
                "Cache": "HIT" if m["cache"]["hit"] else ("MISS" if m["cache"]["enabled"] else "OFF"),
                "Total s": lat.get("total_s"), "TTFT s": lat.get("ttft_s"),
                "Embed s": lat.get("embed_s"), "Cache lookup s": lat.get("cache_lookup_s"),
                "Search s": lat.get("retrieval_s"), "Rerank s": lat.get("rerank_s"),
                "Generation s": lat.get("generation_s"), "Grounding s": lat.get("grounding_s"),
                "Confidence": q.get("confidence"), "Low conf.": bool(q.get("low_confidence")),
                "Grounding": g.get("score") if g.get("applicable") else None,
                "Unsupported": g.get("n_unsupported") if g.get("applicable") else None,
                "Chunks": chk["returned"], "Prompt tok": inp.get("prompt_tokens"),
                "Completion tok": out.get("completion_tokens"), "Tok/s": out.get("tokens_per_s"),
                "Cost $": m["cost"]["total_cost"], "Saved $": m["cache"].get("saved_cost", 0.0),
                "Error": bool(m.get("error")),
            })
        df = pd.DataFrame(rows)
        totals = df["Total s"].dropna()
        hits = int((df["Cache"] == "HIT").sum())
        eligible = int((df["Cache"] != "OFF").sum())
        grounded = df["Grounding"].dropna()
        live = df[df["Cache"] != "HIT"]
        ttft = live["TTFT s"].dropna()

        kpi_grid([
            {"label": "Questions", "value": len(df), "tone": "accent"},
            {"label": "Avg latency", "value": fmt_s(totals.mean()), "sub": f"p95 {fmt_s(totals.quantile(0.95))}"},
            {"label": "Avg first token", "value": fmt_s(ttft.mean()) if not ttft.empty else "—"},
            {"label": "Cache hit rate", "value": f"{hits / eligible:.0%}" if eligible else "—", "sub": f"{hits} of {eligible}",
             "tone": "good" if hits else ""},
            {"label": "Avg grounding", "value": f"{grounded.mean():.0%}" if not grounded.empty else "—",
             "tone": "" if grounded.empty else ("good" if grounded.mean() >= 0.8 else ("warn" if grounded.mean() >= 0.5 else "bad")),
             "sub": f"{int(df['Unsupported'].fillna(0).sum())} unsupported claims"},
            {"label": "Low-confidence answers", "value": int(df["Low conf."].sum()),
             "tone": "warn" if df["Low conf."].any() else "good"},
            {"label": "Total tokens", "value": f"{int(df['Prompt tok'].fillna(0).sum() + df['Completion tok'].fillna(0).sum()):,}"},
            {"label": "Total cost", "value": fmt_cost(df["Cost $"].sum()), "sub": f"saved {fmt_cost(df['Saved $'].sum())}"},
            {"label": "LLM errors", "value": int(df["Error"].sum()), "tone": "bad" if df["Error"].any() else "good"},
        ])

        c1, c2 = st.columns(2)
        with c1:
            section("Latency per question")
            st.altair_chart(_line(df, "Total s", "Seconds", ".2f"), width="stretch")
        with c2:
            section("Grounding score per question", "Share of claims supported by the retrieved chunks.")
            gdf = df.dropna(subset=["Grounding"])
            if gdf.empty:
                st.caption("No grounded answers yet.")
            else:
                st.altair_chart(_line(gdf, "Grounding", "Score", ".0%", domain=[0, 1]), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            section("Average time per stage", "Non-cached questions. First-token time is part of generation.")
            stages = ["Embed s", "Cache lookup s", "Search s", "Rerank s", "TTFT s", "Generation s", "Grounding s"]
            sdf = pd.DataFrame({"Stage": [s[:-2] for s in stages],
                                "Seconds": [live[s].dropna().mean() if not live[s].dropna().empty else None
                                            for s in stages]}).dropna()
            if not sdf.empty:
                st.altair_chart(hbar(sdf, "Seconds", "Stage", "Mean seconds"), width="stretch")
        with c4:
            section("Cost per question")
            st.altair_chart(
                alt.Chart(df).mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(x=alt.X("#:O", title="Question"), y=alt.Y("Cost $:Q", title="USD", axis=alt.Axis(gridOpacity=0.15)),
                        tooltip=["#", "Question", "Cache", alt.Tooltip("Cost $:Q", format=".6f")])
                .properties(height=220).configure_view(strokeWidth=0),
                width="stretch",
            )

        section("Per-question log")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Grounding": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                                    "Confidence": st.column_config.NumberColumn(format="%.3f"),
                                    "Cost $": st.column_config.NumberColumn(format="%.6f")})
        st.download_button("⬇️ Download CSV", df.to_csv(index=False), "rag_session_metrics.csv", "text/csv")


# -----------------------------------------------------------------------------
# TAB: Evaluation
# -----------------------------------------------------------------------------
PCT = st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")

with tab_eval:
    try:
        goldens = load_goldens()
    except Exception as err:
        goldens = []
        st.error(f"Could not load goldens/goldens.json: {err}")

    ev_retr, ev_judge, ev_hist = st.tabs(["🎯 Retrieval (free)", "⚖️ LLM judge", "🕘 History"])

    with ev_retr:
        section("Retrieval evaluation",
                f"Runs the {len(goldens)} golden questions through retrieval only (no LLM calls). "
                "<b>Answer coverage@k</b> = share of the expected answer's key words found in the top-k chunks. "
                "<b>Source hit@k / MRR</b> = whether a chunk from the golden's source file ranks in the top k. "
                "With only a few source files, hit@k saturates, so read coverage first.")
        c1, c2 = st.columns([1, 2])
        compare = c1.toggle("Compare vector vs reranker", value=True)
        if c2.button("▶ Run retrieval eval", type="primary", disabled=not goldens):
            variants = [{"name": "vector only", "rerank_enabled": False, "rerank_model": settings["rerank_model"], "fetch_k": 5}]
            if compare:
                variants.append({"name": f"reranker ({max(settings['fetch_k'], 5)}→5)", "rerank_enabled": True,
                                 "rerank_model": settings["rerank_model"], "fetch_k": max(settings["fetch_k"], 5)})
            bar = st.progress(0.0, "Starting...")
            st.session_state.retrieval_result = evaluate_retrieval(
                vectorstore, goldens, variants, progress=lambda p, t: bar.progress(p, t))
            bar.empty()

        res = st.session_state.get("retrieval_result") or next(iter(list_results("retrieval")), None)
        if res:
            st.caption(f"Run {res['timestamp']} · {res['n_questions']} questions · saved to "
                       f"`{res.get('file') or res.get('_file')}`")
            summ = res["summary"]
            first_name, first = next(iter(summ.items()))
            best_name, best = max(summ.items(), key=lambda kv: kv[1]["coverage@3"])
            kpi_grid([
                {"label": "Best coverage@3", "value": f"{best['coverage@3']:.0%}", "sub": best_name, "tone": "accent"},
                {"label": "Coverage@1", "value": f"{first['coverage@1']:.0%}", "sub": first_name},
                {"label": "Source hit@1", "value": f"{first['hit@1']:.0%}", "sub": f"MRR {first['mrr']:.3f}"},
                {"label": "Top-1 similarity", "value": fmt(first["top1_similarity_mean"], ".3f"),
                 "sub": f"lowest {fmt(first['top1_similarity_min'], '.3f')}"},
                {"label": "Suggested threshold", "value": fmt((first["top1_similarity_min"] or 0) - 0.05, ".2f"),
                 "sub": "lowest golden top-1 − 0.05", "help": "Use as the low-confidence threshold in the sidebar."},
            ])
            sdf = pd.DataFrame([{"Variant": k, **v} for k, v in summ.items()])
            cfg = {c: PCT for c in sdf.columns if c.startswith(("hit@", "coverage@")) or c == "mrr"}
            cfg.update({c: st.column_config.NumberColumn(format="%.3f") for c in ("top1_similarity_mean", "top1_similarity_min")})
            cfg.update({c: st.column_config.NumberColumn(format="%.3f s") for c in ("latency_mean_s", "latency_p95_s")})
            st.dataframe(sdf, hide_index=True, width="stretch", column_config=cfg)

            # Coverage@k as small multiples (one panel per variant, single hue)
            long = pd.DataFrame([{"Variant": k, "k": f"@{kk.split('@')[1]}", "Coverage": v[kk]}
                                 for k, v in summ.items() for kk in v if kk.startswith("coverage@")])
            section("Answer coverage by k")
            st.altair_chart(
                alt.Chart(long).mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(x=alt.X("k:N", title=None),
                        y=alt.Y("Coverage:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", gridOpacity=0.15)),
                        tooltip=["Variant", "k", alt.Tooltip("Coverage:Q", format=".1%")])
                .properties(width=200, height=180)
                .facet(column=alt.Column("Variant:N", title=None))
                .configure_view(strokeWidth=0),
            )
            with st.expander("Per-question results"):
                st.dataframe(pd.DataFrame(res["rows"]), hide_index=True, width="stretch",
                             column_config={c: PCT for c in ("coverage@1", "coverage@3", "coverage@5", "mrr")})
        else:
            st.info("No retrieval eval yet. Click **Run retrieval eval** (takes a few seconds).")

    with ev_judge:
        section("LLM-judge evaluation (deepeval)",
                "Runs golden questions through the <b>current chat settings</b> (model, reranker, top-N), generates "
                "answers, then scores them with the NVIDIA judge. Each metric makes several judge calls "
                "spaced 2 s apart, so this takes minutes.")
        c1, c2 = st.columns([2, 1])
        chosen = c1.multiselect("Metrics", JUDGE_METRICS,
                                default=["Faithfulness", "Answer Relevancy", "Contextual Recall"])
        n_q = c2.number_input("Questions", 1, max(1, len(goldens)), min(3, max(1, len(goldens))))
        thr = c2.slider("Pass threshold", 0.0, 1.0, 0.5, 0.05)
        st.caption(f"≈ {n_q} answer generations + {n_q * len(chosen)} metric runs (each 1–4 judge calls).")
        if st.button("▶ Run judge eval", type="primary", disabled=not (goldens and chosen)):
            bar = st.progress(0.0, "Starting...")
            try:
                st.session_state.judge_result = evaluate_with_judge(
                    vectorstore, goldens[: int(n_q)], settings, chosen, threshold=thr,
                    progress=lambda p, t: bar.progress(min(p, 1.0), t))
            except Exception as err:
                st.error(f"Judge eval failed: {err}")
            bar.empty()

        jres = st.session_state.get("judge_result") or next(iter(list_results("judge")), None)
        if jres:
            s_ = jres["settings"]
            st.caption(f"Run {jres['timestamp']} · judge `{jres['judge_model']}` · {jres['n_questions']} questions · "
                       f"generator `{s_['model'].split('/')[-1]}` · reranker "
                       f"{'on' if s_['rerank_enabled'] else 'off'} ({s_['fetch_k']}→{s_['top_n']})")
            items = []
            for name, s in jres["summary"].items():
                mean = s["mean"]
                tone = "" if mean is None else ("good" if mean >= 0.8 else ("warn" if mean >= 0.5 else "bad"))
                sub = f"pass {s['pass_rate']:.0%}" if s.get("pass_rate") is not None else f"{s['n_scored']} scored"
                if s.get("n_errors"):
                    sub += f" · {s['n_errors']} errors"
                items.append({"label": name, "value": fmt(mean, ".2f"), "tone": tone, "sub": sub})
            kpi_grid(items)
            for i, row in enumerate(jres["rows"], start=1):
                with st.expander(f"Q{i}: {row['question']}"):
                    st.markdown(row["answer"])
                    st.dataframe(pd.DataFrame([
                        {"Metric": k, "Score": v, "Passed": row["passed"].get(k),
                         "Judge time s": row["judge_seconds"].get(k),
                         "Reason / error": row["reasons"].get(k) or row["errors"].get(k)}
                        for k, v in row["scores"].items()
                    ]), hide_index=True, width="stretch", column_config={"Score": PCT})
                    st.caption(f"Generation {row['generation_s']:.2f} s · lexical grounding "
                               f"{fmt(row['lexical_grounding'], '.0%')}")
        else:
            st.info("No judge eval yet.")

    with ev_hist:
        hist = []
        for r in list_results("retrieval"):
            for variant, s in r["summary"].items():
                hist.append({"When": r["timestamp"], "Kind": "retrieval", "Variant / settings": variant,
                             "Questions": r["n_questions"], "Coverage@3": s["coverage@3"], "Hit@1": s["hit@1"],
                             "MRR": s["mrr"], "Latency mean s": s["latency_mean_s"], "File": r["_file"]})
        for r in list_results("judge"):
            row = {"When": r["timestamp"], "Kind": "judge",
                   "Variant / settings": f"{r['settings']['model'].split('/')[-1]} · rerank "
                                         f"{'on' if r['settings']['rerank_enabled'] else 'off'}",
                   "Questions": r["n_questions"], "File": r["_file"]}
            row.update({k: v["mean"] for k, v in r["summary"].items()})
            hist.append(row)
        if hist:
            st.dataframe(pd.DataFrame(hist), hide_index=True, width="stretch")
            st.caption("All runs are saved in `evals/results/`.")
        else:
            st.info("No saved evaluation runs yet.")


# -----------------------------------------------------------------------------
# TAB: Knowledge base
# -----------------------------------------------------------------------------
with tab_kb:
    all_chunks = load_chunks()
    kb = knowledge_base_stats(all_chunks, indexed_count)
    kpi_grid([
        {"label": "Chunks in chunks.json", "value": kb["chunks_json"], "tone": "accent"},
        {"label": "Vectors in index", "value": kb["vectorstore"], "tone": "good" if kb["in_sync"] else "warn",
         "sub": "in sync" if kb["in_sync"] else f"{kb['chunks_json'] - kb['vectorstore']:+d} vs chunks.json"},
        {"label": "Sources", "value": kb["sources"]},
        {"label": "Content types", "value": len(kb["by_type"]),
         "sub": ", ".join(f"{k} {v}" for k, v in kb["by_type"].items())},
        {"label": "Chunk size", "value": fmt(kb["chars_mean"], ",.0f", " ch"),
         "sub": f"median {fmt(kb['chars_median'], ',.0f')} · {fmt(kb['chars_min'], ',')}–{fmt(kb['chars_max'], ',')}"},
        {"label": "Chunks with images", "value": kb["with_images"]},
        {"label": "Vision cache", "value": kb["vision_cache_entries"], "sub": "cached image descriptions"},
    ])
    if not kb["in_sync"]:
        st.warning("The vector index and `data/chunks.json` hold different numbers of chunks. Chunks that exist "
                   "only in the JSON are not searchable. Re-ingest those files from the sidebar to index them.")

    if kb["lengths"]:
        c1, c2 = st.columns(2)
        with c1:
            section("Chunk length distribution", "Characters per chunk in chunks.json.")
            st.altair_chart(
                alt.Chart(pd.DataFrame({"Characters": kb["lengths"]}))
                .mark_bar(color=ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(x=alt.X("Characters:Q", bin=alt.Bin(maxbins=20), title="Characters"),
                        y=alt.Y("count():Q", title="Chunks", axis=alt.Axis(gridOpacity=0.15)),
                        tooltip=[alt.Tooltip("count():Q", title="Chunks")])
                .properties(height=220).configure_view(strokeWidth=0),
                width="stretch",
            )
        with c2:
            section("Chunks per source")
            src_df = pd.DataFrame([{"Source": (k[:40] + "…") if len(k) > 40 else k, "Chunks": v}
                                   for k, v in sorted(kb["by_source"].items(), key=lambda kv: -kv[1])])
            st.altair_chart(hbar(src_df, "Chunks", "Source", "Chunks", ",.0f"), width="stretch")

    section("Chunk explorer")
    if all_chunks:
        search_query = st.text_input("Filter by keyword or source", "")
        filtered = [c for c in all_chunks if search_query.lower() in c.page_content.lower()
                    or search_query.lower() in str(c.metadata).lower()] if search_query else all_chunks
        st.caption(f"{len(filtered)} matching chunk(s)" + (" · showing first 50" if len(filtered) > 50 else ""))
        for i, chunk in enumerate(filtered[:50]):
            ctype = chunk.metadata.get("content_type", chunk.metadata.get("doc_type", "text"))
            source_name = chunk.metadata.get("source", "Unknown")
            with st.expander(f"#{i + 1} · {source_name[:60]} · {ctype} · {len(chunk.page_content)} chars"):
                img_url = chunk.metadata.get("image_url") or chunk.metadata.get("cloudinary_url")
                if img_url:
                    render_image_link(img_url, f"🖼️ {source_name}")
                st.json(chunk.metadata)
                st.code(chunk.page_content, language="markdown")
    else:
        st.warning("No `data/chunks.json` found. Upload documents to generate chunks.")


# -----------------------------------------------------------------------------
# TAB: Retrieval debugger
# -----------------------------------------------------------------------------
with tab_debug:
    section("Retrieval debugger", "See the raw vector ranking and how the reranker reorders it, before any LLM call.")
    debug_query = st.text_input("Test query", value="What is the distance metric does chroma use by default")
    c1, c2, c3 = st.columns(3)
    d_fetch = c1.number_input("Candidates (vector k)", 1, 50, 10)
    d_rerank = c2.toggle("Apply reranker", value=True)
    d_top = c3.number_input("Keep after rerank", 1, int(d_fetch), min(5, int(d_fetch)), disabled=not d_rerank)

    if st.button("▶ Run retrieval", type="primary"):
        rr = retrieve_and_rank(vectorstore, debug_query, fetch_k=int(d_fetch),
                               top_n=int(d_top) if d_rerank else int(d_fetch),
                               rerank_enabled=d_rerank, rerank_model=settings["rerank_model"])
        t = rr["timings"]
        top1 = rr["candidates"][0]["similarity"] if rr["candidates"] else None
        kpi_grid([
            {"label": "Embedding", "value": fmt_s(t.get("embed_s"))},
            {"label": "Vector search", "value": fmt_s(t.get("retrieval_s"))},
            {"label": "Rerank", "value": fmt_s(t.get("rerank_s")) if d_rerank else "off"},
            {"label": "Top-1 similarity", "value": fmt(top1, ".3f"),
             "tone": "" if top1 is None else ("warn" if top1 < settings["confidence_threshold"] else "good")},
        ])
        if rr["reranker_error"]:
            st.warning(f"Reranker failed: {rr['reranker_error']}")
        kept = {c["retrieval_rank"]: c for c in rr["kept"]}
        st.dataframe(pd.DataFrame([{
            "Kept": "✅" if c["retrieval_rank"] in kept else "",
            "Vector rank": c["retrieval_rank"],
            "Rerank rank": kept.get(c["retrieval_rank"], {}).get("rerank_rank"),
            "Cosine sim": round(c["similarity"], 4),
            "Rerank score": round(kept[c["retrieval_rank"]]["rerank_score"], 3)
            if kept.get(c["retrieval_rank"], {}).get("rerank_score") is not None else None,
            "Source": c["source"], "Type": c["content_type"], "Chars": len(c["content"]),
        } for c in rr["candidates"]]), hide_index=True, width="stretch",
            column_config={"Cosine sim": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")})
        render_sources(rr["kept"])
