"""Prompt templates for the RAG pipeline."""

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
    """Build the user-turn prompt that contains the retrieved context.

    Chunks are 1-indexed in the rendered prompt to match the citation
    convention requested in the system prompt.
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
