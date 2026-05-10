"""PDF ingestion pipeline: parse -> chunk -> embed -> store in Chroma."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

from .chunker import chunk_text
from .config import settings


# Chroma client + collection are cached at the module level so we don't
# reinstantiate the embedding model on every call.
_client: chromadb.api.client.Client | None = None
_collection = None
_embedder = None


def _get_collection():
    """Lazily build (or fetch) the persistent Chroma collection."""
    global _client, _collection, _embedder
    if _collection is not None:
        return _collection

    Path(settings.CHROMA_PATH).mkdir(parents=True, exist_ok=True)
    _client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
    _embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.EMBEDDING_MODEL
    )
    _collection = _client.get_or_create_collection(
        name=settings.COLLECTION_NAME,
        embedding_function=_embedder,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


def _read_pdf_pages(data: bytes) -> List[str]:
    """Return one string per page (in order). Empty pages are kept as ''."""
    reader = PdfReader(io.BytesIO(data))
    pages: List[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            # pypdf occasionally chokes on malformed pages; treat as empty.
            pages.append("")
    return pages


def _delete_existing(document_name: str) -> int:
    """Remove all chunks for a document. Returns count deleted."""
    coll = _get_collection()
    existing = coll.get(where={"document_name": document_name})
    ids = existing.get("ids") or []
    if ids:
        coll.delete(ids=ids)
    return len(ids)


def ingest_pdf_bytes(data: bytes, document_name: str) -> Dict[str, object]:
    """Ingest a PDF given its raw bytes and a stable display name.

    Re-ingesting the same `document_name` replaces previously stored chunks.
    """
    if not data:
        raise ValueError("empty PDF data")
    if not document_name:
        raise ValueError("document_name is required")

    pages = _read_pdf_pages(data)
    coll = _get_collection()

    # Idempotency: drop old chunks for this name first.
    deleted = _delete_existing(document_name)

    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict[str, object]] = []

    chunk_index_global = 0
    for page_num, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue
        for piece in chunk_text(
            page_text,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
        ):
            ids.append(f"{document_name}::p{page_num}::c{chunk_index_global}")
            docs.append(piece)
            metas.append(
                {
                    "document_name": document_name,
                    "page": page_num,
                    "chunk_index": chunk_index_global,
                }
            )
            chunk_index_global += 1

    if docs:
        coll.add(ids=ids, documents=docs, metadatas=metas)

    return {
        "document_name": document_name,
        "pages": len(pages),
        "chunks_added": len(docs),
        "chunks_replaced": deleted,
    }


def ingest_pdf_path(path: str | os.PathLike) -> Dict[str, object]:
    """Convenience wrapper around `ingest_pdf_bytes` for a file path."""
    p = Path(path)
    data = p.read_bytes()
    return ingest_pdf_bytes(data, document_name=p.name)


def list_documents() -> List[Dict[str, object]]:
    """Return summary records for each ingested document."""
    coll = _get_collection()
    res = coll.get()
    metas = res.get("metadatas") or []
    summary: Dict[str, Dict[str, object]] = {}
    for meta in metas:
        if not meta:
            continue
        name = str(meta.get("document_name", "unknown"))
        if name not in summary:
            summary[name] = {"document_name": name, "chunks": 0, "pages": set()}
        summary[name]["chunks"] = int(summary[name]["chunks"]) + 1  # type: ignore[arg-type]
        page = meta.get("page")
        if page is not None:
            summary[name]["pages"].add(page)  # type: ignore[union-attr]
    out: List[Dict[str, object]] = []
    for entry in summary.values():
        pages = entry["pages"]  # type: ignore[assignment]
        entry["pages"] = len(pages) if isinstance(pages, set) else 0
        out.append(entry)
    out.sort(key=lambda r: str(r["document_name"]).lower())
    return out


def delete_document(document_name: str) -> Dict[str, object]:
    """Remove all chunks for a single document."""
    deleted = _delete_existing(document_name)
    return {"document_name": document_name, "chunks_deleted": deleted}


def clear_all() -> Dict[str, object]:
    """Drop and rebuild the collection. Used by `Clear all` in the UI."""
    global _collection, _client, _embedder
    coll = _get_collection()
    name = coll.name
    assert _client is not None
    _client.delete_collection(name=name)
    _collection = None  # force re-create on next call
    _ = _get_collection()
    return {"cleared": True}
