"""
Vector Store Abstraction
Supports FAISS (local/dev) and Qdrant (production).
Swap backends via VECTOR_STORE env var — zero code changes needed.
"""
import logging
import json
import os
from abc import ABC, abstractmethod
from typing import List, Optional
from pathlib import Path

from app.core.config import settings
from app.models.schemas import Chunk, SearchResult

logger = logging.getLogger(__name__)


# ── Abstract Interface ─────────────────────────────────────────────────────────

class VectorStore(ABC):
    @abstractmethod
    async def upsert(self, chunks: List[Chunk]) -> None:
        """Store chunks with their embeddings."""

    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        top_k: int,
        score_threshold: float,
        filter_document_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        """Similarity search. Returns results sorted by score desc."""

    @abstractmethod
    async def delete_document(self, document_id: str) -> int:
        """Delete all chunks for a document. Returns count deleted."""

    @abstractmethod
    async def health_check(self) -> dict:
        """Return health info dict."""


# ── FAISS Backend ──────────────────────────────────────────────────────────────

class FAISSVectorStore(VectorStore):
    """
    Local FAISS index — ideal for development and single-node deployments.
    Persists index + metadata to disk at FAISS_INDEX_PATH.
    
    Trade-offs:
      ✅ Zero infra cost, fast on single machine, simple setup
      ❌ No distributed search, metadata filtering is post-hoc (slower)
    """

    def __init__(self):
        self.index_path = Path(settings.FAISS_INDEX_PATH)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.dim = settings.EMBEDDING_DIMENSION
        self._index = None
        self._metadata: List[dict] = []  # parallel to FAISS vectors
        self._load()

    def _load(self):
        import faiss
        meta_file = self.index_path / "metadata.json"
        index_file = self.index_path / "index.faiss"

        if index_file.exists() and meta_file.exists():
            self._index = faiss.read_index(str(index_file))
            with open(meta_file) as f:
                self._metadata = json.load(f)
            logger.info(f"Loaded FAISS index with {self._index.ntotal} vectors")
        else:
            # Inner product index → use normalized vectors for cosine similarity
            self._index = faiss.IndexFlatIP(self.dim)
            self._metadata = []
            logger.info(f"Created new FAISS index (dim={self.dim})")

    def _save(self):
        import faiss
        faiss.write_index(self._index, str(self.index_path / "index.faiss"))
        with open(self.index_path / "metadata.json", "w") as f:
            json.dump(self._metadata, f)

    async def upsert(self, chunks: List[Chunk]) -> None:
        import numpy as np
        import faiss

        vectors = np.array([c.embedding for c in chunks], dtype="float32")
        # Normalize for cosine similarity via inner product
        faiss.normalize_L2(vectors)
        self._index.add(vectors)

        for chunk in chunks:
            self._metadata.append({
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.metadata.document_id,
                "filename": chunk.metadata.filename,
                "chunk_index": chunk.metadata.chunk_index,
                "page_number": chunk.metadata.page_number,
                "text": chunk.text,
            })

        self._save()
        logger.info(f"Upserted {len(chunks)} chunks → FAISS ({self._index.ntotal} total)")

    async def search(
        self,
        query_vector: List[float],
        top_k: int,
        score_threshold: float,
        filter_document_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        import numpy as np
        import faiss

        if self._index.ntotal == 0:
            return []

        q = np.array([query_vector], dtype="float32")
        faiss.normalize_L2(q)

        # Fetch more if filtering so we still get top_k after filter
        fetch_k = top_k * 5 if filter_document_ids else top_k
        scores, indices = self._index.search(q, min(fetch_k, self._index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < score_threshold:
                continue
            meta = self._metadata[idx]
            if filter_document_ids and meta["document_id"] not in filter_document_ids:
                continue
            results.append(
                SearchResult(
                    chunk_id=meta["chunk_id"],
                    document_id=meta["document_id"],
                    filename=meta["filename"],
                    text=meta["text"],
                    score=float(score),
                    chunk_index=meta["chunk_index"],
                    page_number=meta.get("page_number"),
                )
            )
            if len(results) >= top_k:
                break

        return results

    async def delete_document(self, document_id: str) -> int:
        """Rebuild index without the deleted document's chunks."""
        import numpy as np
        import faiss

        keep_indices = [i for i, m in enumerate(self._metadata) if m["document_id"] != document_id]
        deleted = len(self._metadata) - len(keep_indices)

        if deleted == 0:
            return 0

        # Reconstruct vectors for kept indices
        all_vectors = self._index.reconstruct_n(0, self._index.ntotal)
        kept_vectors = np.array([all_vectors[i] for i in keep_indices], dtype="float32")

        self._index = faiss.IndexFlatIP(self.dim)
        if len(kept_vectors) > 0:
            self._index.add(kept_vectors)
        self._metadata = [self._metadata[i] for i in keep_indices]
        self._save()

        logger.info(f"Deleted {deleted} chunks for document {document_id}")
        return deleted

    async def health_check(self) -> dict:
        return {
            "status": "ok",
            "backend": "faiss",
            "total_vectors": self._index.ntotal if self._index else 0,
            "dimension": self.dim,
            "index_path": str(self.index_path),
        }


# ── Qdrant Backend ─────────────────────────────────────────────────────────────

class QdrantVectorStore(VectorStore):
    """
    Qdrant vector store — recommended for production.
    
    Trade-offs:
      ✅ Native metadata filtering, distributed, REST + gRPC APIs, payload indexing
      ❌ Requires running Qdrant server or Qdrant Cloud
    
    Setup:
      docker run -p 6333:6333 qdrant/qdrant
      Or use Qdrant Cloud: https://cloud.qdrant.io
    """

    def __init__(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.collection = settings.QDRANT_COLLECTION
        self.client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY or None,
        )
        self._ensure_collection()

    def _ensure_collection(self):
        from qdrant_client.models import Distance, VectorParams
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=settings.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created Qdrant collection '{self.collection}'")

    async def upsert(self, chunks: List[Chunk]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=chunk.embedding,
                payload={
                    "document_id": chunk.metadata.document_id,
                    "filename": chunk.metadata.filename,
                    "chunk_index": chunk.metadata.chunk_index,
                    "page_number": chunk.metadata.page_number,
                    "text": chunk.text,
                },
            )
            for chunk in chunks
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        logger.info(f"Upserted {len(points)} chunks → Qdrant '{self.collection}'")

    async def search(
        self,
        query_vector: List[float],
        top_k: int,
        score_threshold: float,
        filter_document_ids: Optional[List[str]] = None,
    ) -> List[SearchResult]:
        from qdrant_client.models import Filter, FieldCondition, MatchAny

        qdrant_filter = None
        if filter_document_ids:
            qdrant_filter = Filter(
                must=[FieldCondition(key="document_id", match=MatchAny(any=filter_document_ids))]
            )

        hits = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        )

        return [
            SearchResult(
                chunk_id=str(hit.id),
                document_id=hit.payload["document_id"],
                filename=hit.payload["filename"],
                text=hit.payload["text"],
                score=hit.score,
                chunk_index=hit.payload["chunk_index"],
                page_number=hit.payload.get("page_number"),
            )
            for hit in hits
        ]

    async def delete_document(self, document_id: str) -> int:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        result = self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
        )
        logger.info(f"Deleted chunks for document {document_id} from Qdrant")
        return 0  # Qdrant doesn't return count directly

    async def health_check(self) -> dict:
        try:
            info = self.client.get_collection(self.collection)
            return {
                "status": "ok",
                "backend": "qdrant",
                "collection": self.collection,
                "vectors_count": info.vectors_count,
                "url": settings.QDRANT_URL,
            }
        except Exception as e:
            return {"status": "error", "backend": "qdrant", "error": str(e)}


# ── Factory ────────────────────────────────────────────────────────────────────

_instance: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Singleton factory — returns configured vector store."""
    global _instance
    if _instance is None:
        if settings.VECTOR_STORE == "qdrant":
            _instance = QdrantVectorStore()
            logger.info("Using Qdrant vector store")
        else:
            _instance = FAISSVectorStore()
            logger.info("Using FAISS vector store")
    return _instance
