"""
app.py — Drawing Q&A with Bounding Box Evidence
Run: streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # loads OPENAI_API_KEY from .env before anything else

import streamlit as st
from PIL import Image

from pipeline.highlight import draw_highlight
from pipeline.ocr import extract_blocks
from pipeline.pdf import render_all
from pipeline.qa import ask, MODEL

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Drawing Q&A", page_icon="📐", layout="wide")
st.title("📐 Drawing Q&A")
st.caption("Upload an engineering PDF, select a page, ask a question.")

# ── Guard — fail fast if key is missing ──────────────────────────────────────
if not os.environ.get("API_KEY"):
    st.error("API_KEY not found. Add it to your .env file and restart.")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0
if "pages" not in st.session_state:
    st.session_state.pages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.metric("Total API spend", f"${st.session_state.total_cost:.4f}")
    st.caption("Budget cap: $20.00")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload PDF drawing", type=["pdf"])
if uploaded:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = Path(tmp.name)

    with st.spinner("Rendering pages…"):
        st.session_state.pages = render_all(tmp_path)

# ── Main UI ───────────────────────────────────────────────────────────────────
pages = st.session_state.pages
if not pages:
    st.info("Upload a PDF to begin.")
    st.stop()

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    page_idx = st.selectbox(
        "Page",
        range(len(pages)),
        format_func=lambda i: f"Page {i + 1}",
    )
    img: Image.Image = pages[page_idx]
    st.image(img, use_container_width=True, caption=f"Page {page_idx + 1} (raw)")

with col_right:
    question = st.text_input("Question", placeholder="e.g. What is the shaft diameter?")

    if st.button("Ask", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Extracting text blocks…"):
                blocks = extract_blocks(img)

            if not blocks:
                st.warning("No text found on this page. Try a different page.")
            else:
                with st.spinner(f"Asking {MODEL}"):
                    result = ask(question, img, blocks)

                st.session_state.total_cost += result["cost_usd"]

                st.success(f"**Answer:** {result['answer']}")
                st.caption(f"Query cost: ${result['cost_usd']:.5f}")

                highlighted = draw_highlight(img, result["evidence"])
                st.image(highlighted, use_container_width=True, caption="Evidence highlighted")

                if result["evidence"]:
                    with st.expander("Evidence blocks"):
                        for b in result["evidence"]:
                            st.code(f"{b['text']}  →  bbox {b['bbox']}")
                else:
                    st.warning("Model returned no evidence blocks.")