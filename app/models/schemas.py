"""
Pydantic models for all API request/response schemas.
"""
from __future__ import annotations
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field
import uuid


# ── Enums ─────────────────────────────────────────────────────────────────────

class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


# ── Document Models ───────────────────────────────────────────────────────────

class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    status: DocumentStatus
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime
    tags: List[str] = []
    custom_metadata: Dict[str, Any] = {}


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    status: DocumentStatus
    message: str
    chunk_count: int = 0


class DocumentListResponse(BaseModel):
    documents: List[DocumentMetadata]
    total: int
    page: int
    page_size: int


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    message: str


# ── Chunk Models ──────────────────────────────────────────────────────────────

class ChunkMetadata(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    total_chunks: int
    start_char: int
    end_char: int
    page_number: Optional[int] = None
    section: Optional[str] = None


class Chunk(BaseModel):
    """A single text chunk with embedding-ready content."""
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None


# ── Query / RAG Models ────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Minimum similarity score")
    document_ids: Optional[List[str]] = Field(default=None, description="Filter to specific documents")
    include_metadata: bool = Field(default=True, description="Include chunk metadata in response")
    stream: bool = Field(default=False, description="Stream the LLM response")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the key findings about Q3 revenue?",
                "top_k": 5,
                "score_threshold": 0.3,
                "document_ids": None,
                "include_metadata": True,
            }
        }


class Citation(BaseModel):
    """A grounded citation linking answer text to source document."""
    citation_id: int
    document_id: str
    filename: str
    chunk_index: int
    page_number: Optional[int] = None
    score: float = Field(..., description="Cosine similarity score")
    excerpt: str = Field(..., description="Relevant text excerpt from source")


class QueryResponse(BaseModel):
    query_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    answer: str
    citations: List[Citation]
    retrieved_chunks: int
    latency_ms: float
    model_used: str
    tokens_used: Optional[int] = None
    metadata: Dict[str, Any] = {}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    document_ids: Optional[List[str]] = None


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    text: str
    score: float
    chunk_index: int
    page_number: Optional[int] = None


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int
    latency_ms: float


# ── Health Models ─────────────────────────────────────────────────────────────

class ComponentHealth(BaseModel):
    status: str
    latency_ms: Optional[float] = None
    details: Dict[str, Any] = {}


class HealthResponse(BaseModel):
    status: str
    version: str
    components: Dict[str, ComponentHealth]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
