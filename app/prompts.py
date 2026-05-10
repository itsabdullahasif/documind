"""Templates for rendering retrieved context into a human-readable answer.

DocuMind ships with a free, offline extractive synthesizer (no LLM call).
The functions here format the retrieved chunks into a cited answer block.

Two helpers exist:

* ``build_extractive_answer`` -- the default. Concatenates the top chunks
  with citations. No generation, no hallucination.

* ``build_user_prompt`` and ``RAG_SYSTEM_PROMPT`` -- the strict prompt
  templates you would feed to a generative model (e.g. a local Ollama
  instance) if you choose to wire one in. They are kept here as a
  reference and used by the test suite.
"""

from __future__ import annotations

from typing import Iterable, List, Mapping


RAG_SYSTEM_PROMPT = (
    "You are a careful research assistant for a document Q&A tool.\n"
    "Answer ONLY using the provided sources. If the answer is not in the "
    "sources, say \"I don't have enough information to answer that.\"\n"
    "When you use a source, cite it inline like [1], [2]. Cite every claim "
    "you draw from the sources. Be concise and factual; do not speculate, "
    "do not use outside knowledge, and do not invent citations."
)


def _format_chunk(idx: int, chunk: Mapping[str, object]) -> str:
    doc = chunk.get("document_name", "unknown")
    page = chunk.get("page", "?")
    text = chunk.get("text", "")
    return f"[{idx}] (source: {doc}, page {page})\n{text}"


def build_user_prompt(question: str, chunks: Iterable[Mapping[str, object]]) -> str:
    """Build a user-turn prompt for an LLM-backed implementation.

    Chunks are 1-indexed in the rendered prompt to match the citation
    convention requested in the system prompt. Used by the test suite and
    available if you wire in a local LLM.
    """
    chunk_list: List[Mapping[str, object]] = list(chunks)
    if not chunk_list:
        sources_block = "(no sources retrieved)"
    else:
        sources_block = "\n\n".join(
            _format_chunk(i + 1, c) for i, c in enumerate(chunk_list)
        )

    return (
        "Sources:\n"
        f"{sources_block}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Answer the question using only the sources above. Cite the source "
        "numbers you used in square brackets, e.g. [1]. If the sources do "
        "not contain the answer, say so explicitly."
    )


def build_extractive_answer(question: str, chunks: Iterable[Mapping[str, object]]) -> str:
    """Render the retrieved chunks as a structured, cited answer.

    The result is markdown-friendly: a short header, then numbered passages,
    each with an inline citation noting the document and page. Because every
    word originates from the documents themselves, this answer cannot
    hallucinate -- it can only fail to find a relevant passage.
    """
    chunk_list: List[Mapping[str, object]] = list(chunks)
    if not chunk_list:
        return (
            "I don't have enough information to answer that. "
            "No documents have been indexed yet, or none matched your question."
        )

    header = (
        f"Question: {question.strip()}\n\n"
        "Based on the indexed documents, the most relevant passages are:"
    )

    body_lines: List[str] = []
    for i, c in enumerate(chunk_list, start=1):
        doc = c.get("document_name", "unknown")
        page = c.get("page", "?")
        text = str(c.get("text", "")).strip()
        body_lines.append(f"\n[{i}] **{doc}**, page {page}\n{text}")

    return header + "\n" + "\n".join(body_lines)
