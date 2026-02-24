"""
Enterprise RAG System - Main Application Entry Point
"""
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import documents, query, health
from app.core.config import settings
from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown events."""
    logger.info("🚀 Starting RAG System...")
    logger.info(f"Vector store: {settings.VECTOR_STORE}")
    logger.info(f"Embedding model: {settings.EMBEDDING_MODEL}")
    logger.info(f"LLM provider: {settings.LLM_PROVIDER}")
    yield
    logger.info("🛑 Shutting down RAG System...")


app = FastAPI(
    title="Enterprise Document Intelligence System",
    description="""
    End-to-end Retrieval-Augmented Generation (RAG) API.
    
    Upload documents, ask questions, and get grounded answers with source citations.
    
    ## Features
    - 📄 Document ingestion (PDF, DOCX, TXT, MD)
    - 🔍 Semantic search with vector similarity
    - 🤖 Grounded Q&A with citation tracking
    - 📊 Latency and quality metrics
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request timing middleware
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"
    return response


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


# Routers
app.include_router(health.router, tags=["Health"])
app.include_router(documents.router, prefix="/api/v1/documents", tags=["Documents"])
app.include_router(query.router, prefix="/api/v1/query", tags=["Query"])


@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Enterprise RAG System",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
