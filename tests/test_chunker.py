"""Tests for app.chunker."""

from __future__ import annotations

import pytest

from app.chunker import chunk_text


def test_empty_input_returns_empty_list():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_input_returns_single_chunk():
    text = "A short paragraph that is well under the limit."
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert chunks == [text]


def test_paragraph_boundaries_preferred():
    p1 = "First paragraph. " * 5
    p2 = "Second paragraph. " * 5
    p3 = "Third paragraph. " * 5
    text = f"{p1}\n\n{p2}\n\n{p3}"
    chunks = chunk_text(text, chunk_size=120, overlap=10)
    assert len(chunks) >= 2
    # No chunk should massively exceed chunk_size + overlap room.
    for c in chunks:
        assert len(c) <= 200


def test_long_paragraph_split_on_sentences():
    sents = [f"Sentence number {i} contains some text." for i in range(20)]
    text = " ".join(sents)
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) >= 3
    # Each chunk should contain at least one period (sentence boundary).
    assert all("." in c for c in chunks)


def test_overlap_carries_context_between_chunks():
    text = "alpha beta gamma. " * 30
    chunks = chunk_text(text, chunk_size=80, overlap=20)
    assert len(chunks) >= 2
    # Adjacent chunks should share *some* characters via the overlap tail.
    # Skip the final pair if the trailing chunk is tiny (e.g. only punctuation
    # remainder) -- overlap is meant to help substantive chunks.
    overlapped_pairs = 0
    for prev, nxt in zip(chunks, chunks[1:]):
        if len(nxt.strip()) < 10:
            continue
        tail = prev[-20:]
        tokens = [t for t in tail.split() if len(t) >= 3]
        assert any(t in nxt[:60] for t in tokens), (prev, nxt)
        overlapped_pairs += 1
    assert overlapped_pairs >= 1


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, overlap=-1)


def test_invalid_chunk_size_rejected():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=0, overlap=0)
