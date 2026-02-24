"""
Document Management API
Upload, list, and delete documents.
"""
import os
import uuid
import logging
import asyncio
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi import Depends

from app.core.config import settings
from app.models.schemas import (
    DocumentUploadResponse, DocumentListResponse, DocumentDeleteResponse,
    DocumentMetadata, DocumentStatus
)
from app.services.document_store import get_document_store, DocumentStore
from app.services.vector_store import get_vector_store, VectorStore
from app.services.ingestion import IngestionPipeline

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE = settings.MAX_FILE_SIZE_MB * 1024 * 1024  # bytes


def get_ingestion_pipeline(
    vector_store: VectorStore = Depends(get_vector_store),
    document_store: DocumentStore = Depends(get_document_store),
) -> IngestionPipeline:
    return IngestionPipeline(vector_store, document_store)


@router.post("/upload", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    tags: Optional[str] = Query(default=None, description="Comma-separated tags"),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
):
    """
    Upload a document for ingestion.
    
    Processing is async — document status moves: pending → processing → ready.
    Poll GET /documents/{id} to check status.
    
    Supported formats: PDF, DOCX, TXT, MD
    """
    # Validate extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Read and validate size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.MAX_FILE_SIZE_MB}MB"
        )

    # Save to disk
    document_id = str(uuid.uuid4())
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / f"{document_id}{suffix}"

    with open(file_path, "wb") as f:
        f.write(content)

    # Parse tags
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    # Kick off async ingestion
    background_tasks.add_task(
        _run_ingestion,
        pipeline=pipeline,
        file_path=str(file_path),
        document_id=document_id,
        filename=file.filename,
        tags=tag_list,
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename,
        status=DocumentStatus.PENDING,
        message="Document accepted for processing. Poll /documents/{id} for status.",
    )


async def _run_ingestion(pipeline, file_path, document_id, filename, tags):
    """Background task wrapper with error logging."""
    try:
        await pipeline.ingest(file_path, document_id, filename, tags)
    except Exception as e:
        logger.error(f"Background ingestion failed for {document_id}: {e}", exc_info=True)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    document_store: DocumentStore = Depends(get_document_store),
):
    """List all ingested documents with pagination."""
    docs, total = await document_store.list_all(page=page, page_size=page_size)
    return DocumentListResponse(
        documents=docs,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{document_id}", response_model=DocumentMetadata)
async def get_document(
    document_id: str,
    document_store: DocumentStore = Depends(get_document_store),
):
    """Get metadata for a specific document."""
    doc = await document_store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return doc


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: str,
    document_store: DocumentStore = Depends(get_document_store),
    vector_store: VectorStore = Depends(get_vector_store),
):
    """Delete a document and all its chunks from the vector store."""
    doc = await document_store.get(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")

    # Remove from vector store
    deleted_chunks = await vector_store.delete_document(document_id)

    # Remove metadata
    await document_store.delete(document_id)

    # Remove file from disk
    upload_dir = Path(settings.UPLOAD_DIR)
    for f in upload_dir.glob(f"{document_id}.*"):
        f.unlink(missing_ok=True)

    return DocumentDeleteResponse(
        document_id=document_id,
        deleted=True,
        message=f"Document deleted. Removed {deleted_chunks} chunks from vector store.",
    )
