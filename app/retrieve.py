"""Retrieve top-k chunks from Chroma for a given query."""

from __future__ import annotations

from typing import Dict, List

from .config import settings
from .ingest import _get_collection


def retrieve(question: str, top_k: int | None = None) -> List[Dict[str, object]]:
    """Return the top-k most similar chunks for `question`.

    Each result has: text, document_name, page, chunk_index, distance.
    """
    if not question or not question.strip():
        return []
    k = int(top_k or settings.TOP_K)
    coll = _get_collection()

    res = coll.query(query_texts=[question], n_results=k)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    out: List[Dict[str, object]] = []
    for text, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        out.append(
            {
                "text": text,
                "document_name": meta.get("document_name", "unknown"),
                "page": meta.get("page", None),
                "chunk_index": meta.get("chunk_index", None),
                "distance": float(dist) if dist is not None else None,
            }
        )
    return out
