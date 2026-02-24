"""
Document Ingestion Service
Handles parsing, chunking, and embedding generation for uploaded documents.
"""
import os
import uuid
import logging
import time
from pathlib import Path
from typing import List, Tuple, Optional
from datetime import datetime

from app.core.config import settings
from app.models.schemas import Chunk, ChunkMetadata, DocumentMetadata, DocumentStatus

logger = logging.getLogger(__name__)


# ── Text Extraction ────────────────────────────────────────────────────────────

def extract_text(file_path: str, file_type: str) -> Tuple[str, dict]:
    """
    Extract raw text from a document.
    Returns (text, extraction_metadata).
    Supports: .pdf, .docx, .txt, .md
    """
    file_type = file_type.lower().lstrip(".")
    metadata = {}

    if file_type == "pdf":
        text, metadata = _extract_pdf(file_path)
    elif file_type == "docx":
        text, metadata = _extract_docx(file_path)
    elif file_type in ("txt", "md"):
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

    logger.info(f"Extracted {len(text)} chars from {file_path}")
    return text, metadata


def _extract_pdf(file_path: str) -> Tuple[str, dict]:
    try:
        import pymupdf  # PyMuPDF
        doc = pymupdf.open(file_path)
        pages = []
        for i, page in enumerate(doc):
            pages.append({"page": i + 1, "text": page.get_text()})
        text = "\n\n".join(p["text"] for p in pages)
        return text, {"page_count": len(pages), "pages": pages}
    except ImportError:
        # Fallback: pypdf
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        pages = [{"page": i + 1, "text": page.extract_text() or ""} for i, page in enumerate(reader.pages)]
        return "\n\n".join(p["text"] for p in pages), {"page_count": len(pages)}


def _extract_docx(file_path: str) -> Tuple[str, dict]:
    from docx import Document
    doc = Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs), {"paragraph_count": len(paragraphs)}


# ── Chunking ───────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    document_id: str,
    filename: str,
    strategy: str = None,
    chunk_size: int = None,
    chunk_overlap: int = None,
    page_metadata: Optional[List[dict]] = None,
) -> List[Chunk]:
    """
    Split text into overlapping chunks using the configured strategy.
    
    Strategies:
      - recursive: Split on paragraph → sentence → word boundaries (recommended)
      - fixed:     Hard split every N characters
      - semantic:  Split on semantic similarity shifts (requires embeddings)
    """
    strategy = strategy or settings.CHUNKING_STRATEGY
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    logger.info(f"Chunking '{filename}' with strategy={strategy}, size={chunk_size}, overlap={chunk_overlap}")

    if strategy == "recursive":
        raw_chunks = _recursive_chunk(text, chunk_size, chunk_overlap)
    elif strategy == "fixed":
        raw_chunks = _fixed_chunk(text, chunk_size, chunk_overlap)
    else:
        raw_chunks = _recursive_chunk(text, chunk_size, chunk_overlap)

    chunks = []
    for i, (chunk_text_str, start, end) in enumerate(raw_chunks):
        page_num = _find_page_number(start, page_metadata) if page_metadata else None
        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                text=chunk_text_str,
                metadata=ChunkMetadata(
                    chunk_id="",  # filled below
                    document_id=document_id,
                    filename=filename,
                    chunk_index=i,
                    total_chunks=len(raw_chunks),
                    start_char=start,
                    end_char=end,
                    page_number=page_num,
                ),
            )
        )
        chunks[-1].metadata.chunk_id = chunks[-1].chunk_id

    logger.info(f"Created {len(chunks)} chunks from '{filename}'")
    return chunks


def _recursive_chunk(text: str, chunk_size: int, overlap: int) -> List[Tuple[str, int, int]]:
    """Split on paragraph → newline → sentence → space boundaries."""
    separators = ["\n\n", "\n", ". ", " ", ""]
    return _split_recursive(text, separators, chunk_size, overlap, 0)


def _split_recursive(text: str, separators: List[str], chunk_size: int, overlap: int, offset: int) -> List[Tuple[str, int, int]]:
    if len(text) <= chunk_size:
        return [(text, offset, offset + len(text))]

    sep = next((s for s in separators if s in text), "")
    parts = text.split(sep) if sep else [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - overlap)]

    results = []
    current = ""
    current_start = offset

    for part in parts:
        candidate = current + (sep if current else "") + part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                results.append((current, current_start, current_start + len(current)))
            # Start next chunk with overlap
            overlap_text = current[-overlap:] if overlap and current else ""
            current_start = current_start + len(current) - len(overlap_text)
            current = overlap_text + (sep if overlap_text else "") + part

    if current:
        results.append((current, current_start, current_start + len(current)))

    return results


def _fixed_chunk(text: str, chunk_size: int, overlap: int) -> List[Tuple[str, int, int]]:
    results = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        end = min(i + chunk_size, len(text))
        results.append((text[i:end], i, end))
        if end == len(text):
            break
    return results


def _find_page_number(char_offset: int, page_metadata: List[dict]) -> Optional[int]:
    if not page_metadata:
        return None
    cumulative = 0
    for p in page_metadata:
        cumulative += len(p.get("text", ""))
        if char_offset <= cumulative:
            return p.get("page")
    return page_metadata[-1].get("page")


# ── Embedding Generation ───────────────────────────────────────────────────────

class EmbeddingService:
    """
    Generates embeddings for text chunks.
    Supports OpenAI and HuggingFace providers.
    """

    def __init__(self):
        self.provider = settings.EMBEDDING_PROVIDER
        self._client = None
        self._hf_model = None

    def _get_openai_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=settings.OPENAI_API_KEY)
        return self._client

    def _get_hf_model(self):
        if self._hf_model is None:
            from sentence_transformers import SentenceTransformer
            self._hf_model = SentenceTransformer(settings.HF_EMBEDDING_MODEL)
        return self._hf_model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Batch embed a list of texts. Returns list of float vectors."""
        if not texts:
            return []

        t0 = time.perf_counter()

        if self.provider == "openai":
            embeddings = self._embed_openai(texts)
        else:
            embeddings = self._embed_huggingface(texts)

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(f"Embedded {len(texts)} texts in {elapsed:.1f}ms via {self.provider}")
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        client = self._get_openai_client()
        batch_size = settings.EMBEDDING_BATCH_SIZE
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # Clean text (OpenAI doesn't allow empty strings)
            batch = [t.replace("\n", " ").strip() or "." for t in batch]
            response = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])

        return all_embeddings

    def _embed_huggingface(self, texts: List[str]) -> List[List[float]]:
        model = self._get_hf_model()
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()


# ── Ingestion Pipeline ─────────────────────────────────────────────────────────

class IngestionPipeline:
    """
    End-to-end document ingestion: parse → chunk → embed → store.
    """

    def __init__(self, vector_store, document_store):
        self.vector_store = vector_store
        self.document_store = document_store
        self.embedding_service = EmbeddingService()

    async def ingest(self, file_path: str, document_id: str, filename: str, tags: List[str] = None) -> DocumentMetadata:
        """Full ingestion pipeline for a single document."""
        file_type = Path(filename).suffix.lstrip(".")
        file_size = os.path.getsize(file_path)
        now = datetime.utcnow()

        # Update status → processing
        meta = DocumentMetadata(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            file_size_bytes=file_size,
            status=DocumentStatus.PROCESSING,
            created_at=now,
            updated_at=now,
            tags=tags or [],
        )
        await self.document_store.save(meta)

        try:
            # 1. Extract text
            text, extraction_meta = extract_text(file_path, file_type)

            # 2. Chunk
            page_metadata = extraction_meta.get("pages")
            chunks = chunk_text(text, document_id, filename, page_metadata=page_metadata)

            # 3. Embed
            texts = [c.text for c in chunks]
            embeddings = self.embedding_service.embed_texts(texts)
            for chunk, emb in zip(chunks, embeddings):
                chunk.embedding = emb

            # 4. Store in vector DB
            await self.vector_store.upsert(chunks)

            # 5. Update metadata → ready
            meta.status = DocumentStatus.READY
            meta.chunk_count = len(chunks)
            meta.updated_at = datetime.utcnow()
            meta.custom_metadata = {"char_count": len(text), **extraction_meta}
            await self.document_store.save(meta)

            logger.info(f"✅ Ingested '{filename}' → {len(chunks)} chunks")
            return meta

        except Exception as e:
            meta.status = DocumentStatus.FAILED
            meta.updated_at = datetime.utcnow()
            meta.custom_metadata = {"error": str(e)}
            await self.document_store.save(meta)
            logger.error(f"❌ Ingestion failed for '{filename}': {e}", exc_info=True)
            raise
