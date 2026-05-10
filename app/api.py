"""FastAPI surface for DocuMind."""

from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .config import settings
from .generate import answer_question
from .ingest import (
    clear_all,
    delete_document,
    ingest_pdf_bytes,
    list_documents,
)


app = FastAPI(
    title="DocuMind API",
    description="Retrieval-augmented Q&A over user-uploaded PDFs.",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class SourceChunk(BaseModel):
    text: str
    document_name: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    distance: Optional[float] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    usage: dict
    model: str


class DocumentSummary(BaseModel):
    document_name: str
    chunks: int
    pages: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": settings.MODEL}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        result = ingest_pdf_bytes(data, document_name=file.filename)
    except Exception as exc:  # surface parsing/ingestion failures cleanly
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    return result


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    try:
        result = answer_question(req.question, top_k=req.top_k)
    except RuntimeError as exc:
        # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return QueryResponse(**result)


@app.get("/documents", response_model=List[DocumentSummary])
def documents() -> List[DocumentSummary]:
    return [DocumentSummary(**d) for d in list_documents()]


@app.delete("/documents/{name}")
def remove_document(name: str) -> dict:
    return delete_document(name)


@app.delete("/documents")
def clear_documents() -> dict:
    return clear_all()
