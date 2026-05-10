"""Tests for retrieval. Uses a real local Chroma collection with the
configured sentence-transformer embedder. No LLM calls.

Skips cleanly if the embedding model can't be downloaded or chromadb is
not installed (e.g. minimal CI).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def isolated_collection():
    """Build a tiny temporary Chroma collection wired into app.ingest."""
    chromadb = pytest.importorskip("chromadb")
    pytest.importorskip("sentence_transformers")
    from chromadb.utils import embedding_functions  # noqa: WPS433

    from app import ingest  # local import after skip checks

    tmp = tempfile.mkdtemp(prefix="documind_test_")
    try:
        client = chromadb.PersistentClient(path=tmp)
        embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        coll = client.get_or_create_collection(
            name="documind_test",
            embedding_function=embedder,
            metadata={"hnsw:space": "cosine"},
        )

        coll.add(
            ids=["a1", "a2", "a3"],
            documents=[
                "The mitochondrion is the powerhouse of the cell.",
                "Photosynthesis converts sunlight into chemical energy in plants.",
                "The Eiffel Tower is a wrought-iron lattice tower in Paris.",
            ],
            metadatas=[
                {"document_name": "bio.pdf", "page": 1, "chunk_index": 0},
                {"document_name": "bio.pdf", "page": 2, "chunk_index": 1},
                {"document_name": "travel.pdf", "page": 5, "chunk_index": 0},
            ],
        )

        # Patch the module singletons so retrieve() uses our isolated store.
        ingest._client = client
        ingest._collection = coll
        ingest._embedder = embedder
        yield coll
    except Exception as exc:  # pragma: no cover -- env-dependent
        pytest.skip(f"Could not build local Chroma + embedder: {exc}")
    finally:
        # Reset module state so other tests don't see this collection.
        from app import ingest as _ingest
        _ingest._client = None
        _ingest._collection = None
        _ingest._embedder = None


def test_retrieve_returns_relevant_chunk_first(isolated_collection):
    from app.retrieve import retrieve

    results = retrieve("How do plants make energy from light?", top_k=2)
    assert len(results) >= 1
    top = results[0]
    assert "Photosynthesis" in str(top["text"])
    assert top["document_name"] == "bio.pdf"
    assert top["page"] == 2
    assert top["distance"] is not None


def test_retrieve_respects_top_k(isolated_collection):
    from app.retrieve import retrieve

    results = retrieve("anything", top_k=1)
    assert len(results) == 1


def test_retrieve_empty_question_returns_empty(isolated_collection):
    from app.retrieve import retrieve

    assert retrieve("") == []
    assert retrieve("   ") == []
