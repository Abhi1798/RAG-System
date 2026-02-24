"""
Integration tests for the RAG API.
Run: pytest tests/ -v
"""
import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    """Test client with mocked dependencies."""
    with patch("app.services.vector_store.get_vector_store") as mock_vs, \
         patch("app.services.document_store.get_document_store") as mock_ds:

        # Mock vector store
        vs = AsyncMock()
        vs.health_check.return_value = {"status": "ok", "backend": "faiss", "total_vectors": 0}
        vs.upsert.return_value = None
        vs.search.return_value = []
        vs.delete_document.return_value = 0
        mock_vs.return_value = vs

        # Mock document store
        ds = AsyncMock()
        ds.health_check.return_value = {"status": "ok", "backend": "json", "total_documents": 0}
        ds.list_all.return_value = ([], 0)
        ds.get.return_value = None
        ds.save.return_value = None
        ds.delete.return_value = True
        mock_ds.return_value = ds

        from app.main import app
        yield TestClient(app)


# ── Health Tests ───────────────────────────────────────────────────────────────

def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert "components" in body


def test_liveness(client):
    resp = client.get("/health/live")
    assert resp.status_code == 200


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "version" in resp.json()


# ── Document Tests ─────────────────────────────────────────────────────────────

def test_list_documents_empty(client):
    resp = client.get("/api/v1/documents")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0
    assert body["documents"] == []


def test_upload_unsupported_type(client):
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("test.xyz", b"content", "application/octet-stream")},
    )
    assert resp.status_code == 415


def test_upload_txt(client):
    content = b"This is a test document about quarterly earnings."
    with patch("app.api.routes.documents.IngestionPipeline") as mock_pipeline_cls:
        mock_pipeline = AsyncMock()
        mock_pipeline_cls.return_value = mock_pipeline

        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", content, "text/plain")},
        )
    # 202 Accepted — processing happens in background
    assert resp.status_code == 202
    body = resp.json()
    assert "document_id" in body
    assert body["status"] == "pending"


def test_get_document_not_found(client):
    resp = client.get("/api/v1/documents/nonexistent-id")
    assert resp.status_code == 404


# ── Query Tests ────────────────────────────────────────────────────────────────

def test_query_no_results(client):
    with patch("app.services.rag.get_rag_service") as mock_rag:
        from app.models.schemas import QueryResponse
        rag = AsyncMock()
        rag.query.return_value = QueryResponse(
            query="test question",
            answer="I couldn't find any relevant information.",
            citations=[],
            retrieved_chunks=0,
            latency_ms=10.0,
            model_used="openai/gpt-4o-mini",
        )
        mock_rag.return_value = rag

        resp = client.post("/api/v1/query/ask", json={"query": "test question"})
        assert resp.status_code == 200
        body = resp.json()
        assert "answer" in body
        assert "citations" in body
        assert "latency_ms" in body


def test_semantic_search(client):
    with patch("app.services.rag.get_rag_service") as mock_rag:
        from app.models.schemas import SearchResponse
        rag = AsyncMock()
        rag.semantic_search.return_value = SearchResponse(
            query="test",
            results=[],
            total_results=0,
            latency_ms=5.0,
        )
        mock_rag.return_value = rag

        resp = client.post("/api/v1/query/search", json={"query": "test"})
        assert resp.status_code == 200


def test_query_validation(client):
    # Empty query should fail
    resp = client.post("/api/v1/query/ask", json={"query": ""})
    assert resp.status_code == 422


# ── Chunking Unit Tests ────────────────────────────────────────────────────────

def test_fixed_chunking():
    from app.services.ingestion import _fixed_chunk
    text = "A" * 1000
    chunks = _fixed_chunk(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    for chunk_text, start, end in chunks:
        assert len(chunk_text) <= 200


def test_recursive_chunking():
    from app.services.ingestion import chunk_text
    text = "\n\n".join([f"Paragraph {i}: " + ("word " * 50) for i in range(10)])
    chunks = chunk_text(text, "doc-1", "test.txt", strategy="recursive", chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text
        assert chunk.metadata.document_id == "doc-1"


def test_chunk_metadata():
    from app.services.ingestion import chunk_text
    text = "Hello world. " * 100
    chunks = chunk_text(text, "doc-42", "sample.txt")
    assert all(c.metadata.total_chunks == len(chunks) for c in chunks)
    assert [c.metadata.chunk_index for c in chunks] == list(range(len(chunks)))
