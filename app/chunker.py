"""Paragraph-aware text chunker.

Strategy:
1. Normalise whitespace.
2. Split text into paragraphs on blank lines.
3. For paragraphs longer than `chunk_size`, split on sentence boundaries.
4. Greedily merge adjacent pieces until reaching `chunk_size`, carrying
   `overlap` characters of trailing context between consecutive chunks.
"""

from __future__ import annotations

import re
from typing import List

# Sentence-ish boundaries: keep delimiter with the preceding sentence.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PARA_RE = re.compile(r"\n\s*\n")


def _split_paragraphs(text: str) -> List[str]:
    parts = _PARA_RE.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def _split_sentences(paragraph: str) -> List[str]:
    sentences = _SENTENCE_RE.split(paragraph)
    return [s.strip() for s in sentences if s and s.strip()]


def _hard_split(piece: str, chunk_size: int) -> List[str]:
    """Last-resort splitter for sentences/blobs longer than chunk_size."""
    return [piece[i : i + chunk_size] for i in range(0, len(piece), chunk_size)]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into ~chunk_size pieces with paragraph/sentence awareness.

    Args:
        text: Raw input string.
        chunk_size: Target maximum characters per chunk.
        overlap: Approximate trailing-character overlap between chunks
            (helps preserve cross-boundary context for retrieval).

    Returns:
        List of non-empty chunk strings.
    """
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    # Step 1: gather candidate pieces (paragraphs, broken down if oversized).
    pieces: List[str] = []
    for para in _split_paragraphs(text):
        if len(para) <= chunk_size:
            pieces.append(para)
            continue
        for sent in _split_sentences(para):
            if len(sent) <= chunk_size:
                pieces.append(sent)
            else:
                pieces.extend(_hard_split(sent, chunk_size))

    if not pieces:
        return []

    # Step 2: greedy merge with overlap tail.
    chunks: List[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
            continue
        # +2 accounts for the joining "\n\n".
        if len(buf) + len(piece) + 2 <= chunk_size:
            buf = f"{buf}\n\n{piece}"
        else:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap else ""
            buf = f"{tail}\n\n{piece}" if tail else piece
            # If even the seeded buffer overflows, hard-split it.
            if len(buf) > chunk_size:
                hard = _hard_split(buf, chunk_size)
                chunks.extend(hard[:-1])
                buf = hard[-1]
    if buf:
        chunks.append(buf)

    # Final pass: drop empties, trim.
    return [c.strip() for c in chunks if c and c.strip()]
