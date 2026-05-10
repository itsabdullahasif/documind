"""Streamlit UI for DocuMind. Talks to the FastAPI backend over HTTP."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import requests
import streamlit as st


BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 120


# ---------- Backend helpers ----------

def _get(path: str) -> Any:
    r = requests.get(f"{BACKEND_URL}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _post_json(path: str, payload: Dict[str, Any]) -> Any:
    r = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _post_file(path: str, file_name: str, file_bytes: bytes) -> Any:
    files = {"file": (file_name, file_bytes, "application/pdf")}
    r = requests.post(f"{BACKEND_URL}{path}", files=files, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _delete(path: str) -> Any:
    r = requests.delete(f"{BACKEND_URL}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _backend_alive() -> bool:
    try:
        _get("/health")
        return True
    except Exception:
        return False


# ---------- Page setup ----------

st.set_page_config(page_title="DocuMind", page_icon=":books:", layout="wide")
st.title("DocuMind")
st.caption("Ask questions about your PDFs. Answers are grounded in the documents you upload.")

if "history" not in st.session_state:
    st.session_state.history: List[Dict[str, Any]] = []

backend_ok = _backend_alive()
if not backend_ok:
    st.error(
        f"Cannot reach the backend at {BACKEND_URL}. Start it with: "
        "`uvicorn app.api:app --reload`"
    )

# ---------- Sidebar ----------

with st.sidebar:
    st.header("Documents")

    if backend_ok:
        try:
            docs = _get("/documents")
        except Exception as exc:
            docs = []
            st.warning(f"Could not load documents: {exc}")

        if docs:
            for d in docs:
                col_a, col_b = st.columns([4, 1])
                with col_a:
                    st.write(
                        f"**{d['document_name']}**  \n"
                        f"{d['chunks']} chunks across {d['pages']} pages"
                    )
                with col_b:
                    if st.button("Remove", key=f"rm_{d['document_name']}"):
                        try:
                            _delete(f"/documents/{d['document_name']}")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to remove: {exc}")
        else:
            st.info("No documents yet. Upload a PDF below.")

    st.divider()
    st.subheader("Upload PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded is not None and backend_ok:
        if st.button("Ingest"):
            with st.spinner("Parsing, chunking, embedding..."):
                try:
                    result = _post_file("/ingest", uploaded.name, uploaded.getvalue())
                    st.success(
                        f"Ingested {result['document_name']}: "
                        f"{result['chunks_added']} chunks "
                        f"(replaced {result['chunks_replaced']})."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    if backend_ok and st.button("Clear all documents", type="secondary"):
        try:
            _delete("/documents")
            st.session_state.history = []
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to clear: {exc}")

# ---------- Chat ----------

# Render existing history.
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        sources = turn.get("sources") or []
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for i, s in enumerate(sources, start=1):
                    st.markdown(
                        f"**[{i}] {s.get('document_name', 'unknown')}** "
                        f"-- page {s.get('page', '?')} "
                        f"(distance: {s.get('distance', 0):.3f})"
                    )
                    st.write(s.get("text", ""))
                    st.divider()

# Input.
question = st.chat_input("Ask a question about your documents...")
if question and backend_ok:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = _post_json("/query", {"question": question})
                answer = result.get("answer", "")
                sources = result.get("sources", [])
                st.markdown(answer)
                if sources:
                    with st.expander(f"Sources ({len(sources)})"):
                        for i, s in enumerate(sources, start=1):
                            st.markdown(
                                f"**[{i}] {s.get('document_name', 'unknown')}** "
                                f"-- page {s.get('page', '?')} "
                                f"(distance: {s.get('distance', 0):.3f})"
                            )
                            st.write(s.get("text", ""))
                            st.divider()
                st.session_state.history.append(
                    {"question": question, "answer": answer, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Query failed: {exc}")
