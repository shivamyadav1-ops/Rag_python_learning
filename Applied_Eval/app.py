"""
Streamlit Web UI for Applied RAG Pipeline.

Features:
- Interactive RAG Chat with real-time response generation
- Transparent source attribution with expandable chunk citations
- Live Document Ingestion (PDF, Word DOCX, Flowchart Images, Emails, Transcripts)
- Chunk Explorer with search & JSON inspection
- Vector Store Management & Knowledge Base Statistics
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from dotenv import load_dotenv

# Pipeline imports
from src.generator import generate_answer, MODEL, client
from src.ingest import (
    load_document,
    load_multi_documents,
    load_transcripts,
    load_chunks_from_json,
    save_chunks_to_json,
    get_cloudinary_status,
    is_cloudinary_configured,
    upload_image_to_cloudinary,
)
from src.retriever import build_vectorstore, chunk_documents

load_dotenv()

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Intelligence Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Styling (Glassmorphic, Modern, Responsive)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Main container styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }
    /* Chunk card badges */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
        text-transform: uppercase;
    }
    .badge-pdf { background-color: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
    .badge-table { background-color: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-flowchart { background-color: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
    .badge-figure { background-color: rgba(20, 184, 166, 0.2); color: #2dd4bf; border: 1px solid rgba(20, 184, 166, 0.4); }
    .badge-scanned { background-color: rgba(236, 72, 153, 0.2); color: #f472b6; border: 1px solid rgba(236, 72, 153, 0.4); }
    .badge-email { background-color: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }
    .badge-transcript { background-color: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }
    .badge-default { background-color: rgba(148, 163, 184, 0.2); color: #94a3b8; border: 1px solid rgba(148, 163, 184, 0.4); }

    /* Source context cards */
    .source-box {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Cached Pipeline Resources
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Vector Store and Embeddings...")
def get_vectorstore(chunk_size: int = 750, chunk_overlap: int = 100):
    """
    Cache ChromaDB vectorstore instance to avoid reloading embedding weights on rerun.
    """
    return build_vectorstore(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def get_doc_badge(content_type: str) -> str:
    """Return colored HTML badge corresponding to document/chunk type."""
    ctype = content_type.lower()
    if "table" in ctype:
        return '<span class="badge badge-table">Table</span>'
    elif "flowchart" in ctype:
        return '<span class="badge badge-flowchart">Flowchart</span>'
    elif "scanned" in ctype:
        return '<span class="badge badge-scanned">Scanned Page</span>'
    elif "figure" in ctype or "image" in ctype:
        return '<span class="badge badge-figure">Figure</span>'
    elif "pdf" in ctype:
        return '<span class="badge badge-pdf">PDF</span>'
    elif "email" in ctype:
        return '<span class="badge badge-email">Email</span>'
    elif "transcript" in ctype:
        return '<span class="badge badge-transcript">Transcript</span>'
    return '<span class="badge badge-default">Text</span>'


# -----------------------------------------------------------------------------
# Sidebar: Settings, Knowledge Base Stats & File Upload
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Pipeline Settings")

    top_k = st.slider("Retrieval Top-K Chunks", min_value=1, max_value=10, value=5, step=1)
    temperature = st.slider("LLM Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

    llm_model = st.selectbox(
        "Generator Model",
        options=[
            MODEL,
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "meta/llama-3.1-70b-instruct",
            "meta/llama-3.1-8b-instruct",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 📊 Knowledge Base Stats")

    chunks_file = Path("data/chunks.json")
    total_cached_chunks = 0
    if chunks_file.is_file():
        try:
            cached_chunks = load_chunks_from_json(chunks_file)
            total_cached_chunks = len(cached_chunks)
        except Exception:
            total_cached_chunks = 0

    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        st.metric("Total Chunks", total_cached_chunks)
    with col_stat2:
        vectorstore = get_vectorstore()
        indexed_count = len(vectorstore.get().get("ids", []))
        st.metric("Vectorstore IDs", indexed_count)

    st.markdown("---")
    st.markdown("### 📥 Ingest New Document")
    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, Flowchart Image, Email, or TXT",
        type=["pdf", "docx", "doc", "png", "jpg", "jpeg", "webp", "eml", "msg", "txt", "md"],
    )

    if uploaded_file is not None:
        save_btn = st.button("Ingest Uploaded File", use_container_width=True)
        if save_btn:
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_path = upload_dir / uploaded_file.name
            saved_path.write_bytes(uploaded_file.getbuffer())

            with st.spinner(f"Ingesting {uploaded_file.name} with AI Vision & OCR..."):
                try:
                    new_docs = load_document(saved_path)
                    if new_docs:
                        new_chunks = chunk_documents(new_docs, chunk_size=750, chunk_overlap=100, save_json=False)
                        vectorstore.add_documents(new_chunks)

                        # Update data/chunks.json incrementally
                        existing = load_chunks_from_json(chunks_file) if chunks_file.is_file() else []
                        existing_filtered = [c for c in existing if c.metadata.get("source") != uploaded_file.name]
                        updated_chunks = existing_filtered + new_chunks
                        save_chunks_to_json(updated_chunks, chunks_file)

                        st.success(f"Successfully ingested {uploaded_file.name}! Added {len(new_chunks)} chunks.")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.warning("No readable content could be extracted from file.")
                except Exception as err:
                    st.error(f"Ingestion failed: {err}")

    st.markdown("---")
    st.markdown("### ☁️ Cloudinary CDN")
    cld_status = get_cloudinary_status()
    if cld_status["configured"]:
        st.success(f"🟢 Connected: `{cld_status['cloud_name']}`")
    else:
        st.warning("⚪ Cloudinary Not Connected")
        with st.expander("⚙️ Connect Cloudinary", expanded=False):
            st.caption("Attach hosted images to chunks and view diagrams during RAG retrieval.")
            cld_url_input = st.text_input(
                "CLOUDINARY_URL",
                type="password",
                placeholder="cloudinary://key:secret@cloud_name",
                help="Paste your CLOUDINARY_URL or set CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET in .env",
            )
            if st.button("Save Cloudinary Config", use_container_width=True):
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
                    st.success("Cloudinary configuration saved! Reloading...")
                    time.sleep(0.5)
                    st.rerun()

    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# -----------------------------------------------------------------------------
# Main Dashboard Header & Navigation
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🧠 RAG Intelligence Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Multi-Document Hybrid RAG with Table & Flowchart Ingestion, JSON Entity Chunking, and Generative Synthesis</div>',
    unsafe_allow_html=True,
)

tab_chat, tab_chunks, tab_inspect = st.tabs([
    "💬 RAG Chat Assistant",
    "📑 Chunk & Entity Explorer",
    "🔬 Retrieval Debugger",
])


# -----------------------------------------------------------------------------
# TAB 1: RAG Chat Assistant
# -----------------------------------------------------------------------------
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! I am your RAG Knowledge Assistant. Ask me anything about your documents, transcripts, tables, or flowcharts.",
                "sources": [],
            }
        ]

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("inline_images"):
                for img in msg["inline_images"]:
                    if img["url"] not in msg["content"]:
                        st.markdown(f"**Figure: {img.get('source', 'Diagram')}**")
                        st.image(img["url"], caption=f"🖼️ {img.get('source', 'Figure')}", use_container_width=True)
                        st.markdown(f'<a href="{img["url"]}" target="_blank" style="font-size:0.85rem; color:#818cf8; text-decoration:none;">🔗 Open Full Image on Cloudinary</a>', unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander(f"🔍 Cited Context ({len(msg['sources'])} Chunks)"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        badge_html = get_doc_badge(src.get("content_type", src.get("doc_type", "text")))
                        score_label = f"Distance: {src['distance']:.3f}" if src.get("distance") is not None else ""
                        st.markdown(
                            f"""
                            <div class="source-box">
                                <div>{badge_html} <b>Source:</b> {src.get('source', 'Unknown')} | {score_label}</div>
                                <hr style="margin: 6px 0; border-color: rgba(255,255,255,0.06);">
                                <pre style="white-space: pre-wrap; font-size: 0.85rem; margin: 0;">{src.get('content', '')}</pre>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        img_url = src.get("image_url") or src.get("cloudinary_url")
                        if img_url:
                            st.image(img_url, caption=f"🖼️ Attached Figure: {src.get('source', 'Diagram')}", use_container_width=True)
                            st.markdown(f'<a href="{img_url}" target="_blank" style="font-size:0.85rem; color:#818cf8; text-decoration:none;">🔗 Open Full Image on Cloudinary</a>', unsafe_allow_html=True)

    # User input
    if prompt := st.chat_input("Ask a question about your ingested documents..."):
        # Display user question
        st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant thinking & retrieval
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating response..."):
                vs = get_vectorstore()

                # Retrieve chunks with similarity score
                results_with_scores = vs.similarity_search_with_score(prompt, k=top_k)

                retrieved_sources = []
                retrieved_text_chunks = []

                for doc, score in results_with_scores:
                    retrieved_text_chunks.append(doc.page_content)
                    retrieved_sources.append({
                        "content": doc.page_content,
                        "source": doc.metadata.get("source", "Unknown"),
                        "doc_type": doc.metadata.get("doc_type", "unknown"),
                        "content_type": doc.metadata.get("content_type", doc.metadata.get("doc_type", "text")),
                        "distance": float(score),
                        "page": doc.metadata.get("page"),
                        "image_url": doc.metadata.get("image_url") or doc.metadata.get("cloudinary_url", ""),
                        "cloudinary_url": doc.metadata.get("cloudinary_url") or doc.metadata.get("image_url", ""),
                    })

                # Call generator
                try:
                    answer = generate_answer(
                        question=prompt,
                        context=retrieved_text_chunks,
                        model=llm_model,
                    )
                except Exception as gen_err:
                    answer = f"Error communicating with LLM API: {gen_err}"

                # Render answer
                st.markdown(answer)

                # Check if user asked to see an image or if top chunk is a visual diagram
                user_requests_image = any(kw in prompt.lower() for kw in [
                    "image", "img", "picture", "photo", "flowchart", "diagram", "figure",
                    "table", "chart", "visual", "show", "display", "illustration", "look like",
                    "draw", "see", "view"
                ])

                inline_images = []
                for src in retrieved_sources:
                    cld_url = src.get("image_url") or src.get("cloudinary_url")
                    if cld_url and cld_url not in [x["url"] for x in inline_images]:
                        inline_images.append({
                            "url": cld_url,
                            "source": src.get("source", "Diagram"),
                        })

                # Display image directly in the response if user asked or top chunk is visual
                images_to_display = []
                if inline_images and (user_requests_image or (retrieved_sources and retrieved_sources[0].get("distance", 1.0) < 0.7)):
                    for img in inline_images:
                        if img["url"] not in answer:
                            st.markdown(f"**Figure: {img.get('source', 'Diagram')}**")
                            st.image(img["url"], caption=f"🖼️ {img['source']}", use_container_width=True)
                            st.markdown(f'<a href="{img["url"]}" target="_blank" style="font-size:0.85rem; color:#818cf8; text-decoration:none;">🔗 Open Full Image on Cloudinary</a>', unsafe_allow_html=True)
                            images_to_display.append(img)

                # Render source citations
                if retrieved_sources:
                    with st.expander(f"🔍 Cited Context ({len(retrieved_sources)} Chunks)"):
                        for idx, src in enumerate(retrieved_sources, start=1):
                            badge_html = get_doc_badge(src.get("content_type", "text"))
                            st.markdown(
                                f"""
                                <div class="source-box">
                                    <div>{badge_html} <b>Source:</b> {src['source']} | Distance: <code>{src['distance']:.3f}</code></div>
                                    <hr style="margin: 6px 0; border-color: rgba(255,255,255,0.06);">
                                    <pre style="white-space: pre-wrap; font-size: 0.85rem; margin: 0;">{src['content']}</pre>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            img_url = src.get("image_url") or src.get("cloudinary_url")
                            if img_url:
                                st.image(img_url, caption=f"🖼️ Attached Figure: {src.get('source', 'Diagram')}", use_container_width=True)
                                st.markdown(f'<a href="{img_url}" target="_blank" style="font-size:0.85rem; color:#818cf8; text-decoration:none;">🔗 Open Full Image on Cloudinary</a>', unsafe_allow_html=True)

                # Append to session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved_sources,
                    "inline_images": images_to_display,
                })


# -----------------------------------------------------------------------------
# TAB 2: Chunk & Entity Explorer (JSON Inspection)
# -----------------------------------------------------------------------------
with tab_chunks:
    st.subheader("📑 Indexed Chunks & JSON Entity Store")

    if chunks_file.is_file():
        try:
            all_stored_chunks = load_chunks_from_json(chunks_file)
            st.info(f"Loaded **{len(all_stored_chunks)}** chunks currently serialized in `{chunks_file}`.")

            search_query = st.text_input("Filter chunks by keyword or source:", "")
            filtered_chunks = [
                c for c in all_stored_chunks
                if search_query.lower() in c.page_content.lower() or search_query.lower() in str(c.metadata).lower()
            ] if search_query else all_stored_chunks

            st.write(f"Displaying **{len(filtered_chunks)}** matching chunk(s):")

            for i, chunk in enumerate(filtered_chunks[:50]):  # display first 50
                ctype = chunk.metadata.get("content_type", chunk.metadata.get("doc_type", "text"))
                badge_html = get_doc_badge(ctype)
                source_name = chunk.metadata.get("source", "Unknown")

                with st.expander(f"Chunk #{i + 1} | {source_name} [{ctype}]"):
                    img_url = chunk.metadata.get("image_url") or chunk.metadata.get("cloudinary_url")
                    if img_url:
                        st.image(img_url, caption=f"🖼️ Attached Figure: {source_name}", use_container_width=True)
                        st.markdown(f'<a href="{img_url}" target="_blank" style="font-size:0.85rem; color:#818cf8; text-decoration:none;">🔗 View Full Image on Cloudinary</a>', unsafe_allow_html=True)
                    st.markdown(f"**Metadata:**")
                    st.json(chunk.metadata)
                    st.markdown(f"**Chunk Content:**")
                    st.code(chunk.page_content, language="markdown")

            if len(filtered_chunks) > 50:
                st.caption(f"Showing first 50 of {len(filtered_chunks)} chunks.")

        except Exception as e:
            st.error(f"Failed to read chunks JSON: {e}")
    else:
        st.warning("No `data/chunks.json` file found. Run ingestion or upload documents to generate chunks.")


# -----------------------------------------------------------------------------
# TAB 3: Retrieval Debugger
# -----------------------------------------------------------------------------
with tab_inspect:
    st.subheader("🔬 Similarity Search & Vector Retrieval Debugger")
    st.caption("Inspect raw vector distances and ranking before LLM synthesis.")

    debug_query = st.text_input(
        "Enter test retrieval query:",
        value="What is the distance metric does chroma use by default",
    )
    debug_k = st.number_input("K Nearest Neighbors", min_value=1, max_value=20, value=5)

    if st.button("Run Retrieval Test", type="primary"):
        vs = get_vectorstore()
        with st.spinner("Executing similarity search..."):
            results = vs.similarity_search_with_score(debug_query, k=debug_k)

            for rank, (doc, dist) in enumerate(results, start=1):
                ctype = doc.metadata.get("content_type", doc.metadata.get("doc_type", "text"))
                st.markdown(
                    f"#### Rank #{rank} (Distance: `{dist:.4f}`) — {doc.metadata.get('source')}"
                )
                col_meta, col_text = st.columns([1, 2])
                with col_meta:
                    st.json(doc.metadata)
                with col_text:
                    img_url = doc.metadata.get("image_url") or doc.metadata.get("cloudinary_url")
                    if img_url:
                        st.image(img_url, caption=f"🖼️ Retrieved Figure: {doc.metadata.get('source')}", use_container_width=True)
                        st.markdown(f'<a href="{img_url}" target="_blank" style="font-size:0.85rem; color:#818cf8; text-decoration:none;">🔗 View Full Image on Cloudinary</a>', unsafe_allow_html=True)
                    st.code(doc.page_content)
                st.markdown("---")
