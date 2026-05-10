"""Answer synthesis for DocuMind.

This module is intentionally LLM-free: it stitches together the top retrieved
chunks into a structured, cited answer. It does not generate new prose, so it
cannot hallucinate -- every word in the answer comes from the documents.

If you want generative answers, you can plug in a local LLM here (for example
Ollama running mistral or llama3) without any paid service. That is left as
an opt-in extension; the default path stays free and offline.
"""

from __future__ import annotations

from typing import Dict, List

from .config import settings
from .prompts import build_extractive_answer
from .retrieve import retrieve


def answer_question(question: str, top_k: int | None = None) -> Dict[str, object]:
    """End-to-end: retrieve context, build an extractive answer, return both.

    Returns a dict with keys ``answer``, ``sources``, ``usage``, ``model``.
    The shape mirrors what an LLM-backed implementation would return so the
    UI/eval code does not need to branch.
    """
    chunks: List[Dict[str, object]] = retrieve(question, top_k=top_k)

    if not chunks:
        return {
            "answer": (
                "I don't have enough information to answer that. "
                "No documents have been indexed yet, or none matched your question."
            ),
            "sources": [],
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "model": "extractive",
        }

    answer_text = build_extractive_answer(question, chunks)

    return {
        "answer": answer_text,
        "sources": chunks,
        "usage": {"input_tokens": 0, "output_tokens": 0},
        "model": "extractive",
    }


# Kept for callers that want just the retrieval step without synthesis.
__all__ = ["answer_question", "settings"]
