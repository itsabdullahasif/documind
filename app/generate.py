"""Generation step: call Claude with the retrieved context."""

from __future__ import annotations

from typing import Dict, List

from anthropic import Anthropic

from .config import settings
from .prompts import RAG_SYSTEM_PROMPT, build_user_prompt
from .retrieve import retrieve


_client: Anthropic | None = None


def _get_client() -> Anthropic:
    """Lazy Anthropic client (so import-time doesn't require an API key)."""
    global _client
    if _client is None:
        if not settings.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        _client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    return _client


def answer_question(question: str, top_k: int | None = None) -> Dict[str, object]:
    """End-to-end: retrieve context, call Claude, return answer + sources."""
    chunks: List[Dict[str, object]] = retrieve(question, top_k=top_k)
    user_prompt = build_user_prompt(question, chunks)

    if not chunks:
        # Skip the API call when we have nothing to ground on.
        return {
            "answer": "I don't have enough information to answer that. "
            "No documents have been indexed yet, or none matched your question.",
            "sources": [],
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "model": settings.MODEL,
        }

    client = _get_client()
    response = client.messages.create(
        model=settings.MODEL,
        max_tokens=settings.MAX_TOKENS,
        system=RAG_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    # Concatenate all text blocks defensively (usually a single block).
    parts: List[str] = []
    for block in response.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    answer_text = "\n".join(parts).strip()

    usage = {
        "input_tokens": getattr(response.usage, "input_tokens", 0),
        "output_tokens": getattr(response.usage, "output_tokens", 0),
    }

    return {
        "answer": answer_text,
        "sources": chunks,
        "usage": usage,
        "model": settings.MODEL,
    }
