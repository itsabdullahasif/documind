"""Tests for prompt construction. No LLM calls."""

from __future__ import annotations

from app.prompts import RAG_SYSTEM_PROMPT, build_user_prompt


def test_system_prompt_is_strict():
    sp = RAG_SYSTEM_PROMPT
    assert "ONLY" in sp
    assert "I don't have enough information" in sp
    assert "[1]" in sp


def test_user_prompt_contains_question_and_all_chunks():
    chunks = [
        {"text": "Photosynthesis converts light into chemical energy.",
         "document_name": "biology.pdf", "page": 12},
        {"text": "Chlorophyll absorbs red and blue light most strongly.",
         "document_name": "biology.pdf", "page": 13},
        {"text": "ATP is the energy currency of the cell.",
         "document_name": "biology.pdf", "page": 47},
    ]
    question = "How do plants capture energy?"
    prompt = build_user_prompt(question, chunks)

    assert question in prompt
    for i, c in enumerate(chunks, start=1):
        assert f"[{i}]" in prompt
        assert c["text"] in prompt
        assert c["document_name"] in prompt
        assert str(c["page"]) in prompt


def test_user_prompt_handles_empty_chunks():
    prompt = build_user_prompt("anything?", [])
    assert "anything?" in prompt
    assert "no sources retrieved" in prompt.lower()


def test_user_prompt_orders_chunks_one_indexed():
    chunks = [
        {"text": "first", "document_name": "a.pdf", "page": 1},
        {"text": "second", "document_name": "a.pdf", "page": 2},
    ]
    prompt = build_user_prompt("q?", chunks)
    # [1] must come before [2] in the rendered prompt.
    assert prompt.index("[1]") < prompt.index("[2]")
    # No 0-indexed citation.
    assert "[0]" not in prompt
