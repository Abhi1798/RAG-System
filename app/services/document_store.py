"""
Document Store — persists document metadata (not vectors).
Uses JSON files for local dev; swap for DynamoDB/RDS in production.
"""
import json
import logging
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime

from app.core.config import settings
from app.models.schemas import DocumentMetadata, DocumentStatus

logger = logging.getLogger(__name__)


class DocumentStore:
    """Simple JSON-backed document metadata store."""

    def __init__(self):
        self._store_path = Path(settings.UPLOAD_DIR) / "metadata.json"
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, dict] = {}
        self._load()

    def _load(self):
        if self._store_path.exists():
            with open(self._store_path) as f:
                self._data = json.load(f)

    def _persist(self):
        with open(self._store_path, "w") as f:
            json.dump(self._data, f, indent=2, default=str)

    async def save(self, meta: DocumentMetadata) -> None:
        self._data[meta.document_id] = meta.model_dump()
        self._persist()

    async def get(self, document_id: str) -> Optional[DocumentMetadata]:
        d = self._data.get(document_id)
        return DocumentMetadata(**d) if d else None

    async def list_all(self, page: int = 1, page_size: int = 20) -> tuple[List[DocumentMetadata], int]:
        all_docs = [DocumentMetadata(**v) for v in self._data.values()]
        all_docs.sort(key=lambda d: d.created_at, reverse=True)
        total = len(all_docs)
        start = (page - 1) * page_size
        return all_docs[start:start + page_size], total

    async def delete(self, document_id: str) -> bool:
        if document_id in self._data:
            del self._data[document_id]
            self._persist()
            return True
        return False

    async def health_check(self) -> dict:
        return {
            "status": "ok",
            "backend": "json",
            "total_documents": len(self._data),
            "store_path": str(self._store_path),
        }


_instance: Optional[DocumentStore] = None


def get_document_store() -> DocumentStore:
    global _instance
    if _instance is None:
        _instance = DocumentStore()
    return _instance
