"""
Query API — RAG Q&A and semantic search endpoints.
"""
from fastapi import APIRouter, Depends, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, SearchRequest, SearchResponse
from app.services.rag import get_rag_service, RAGService

router = APIRouter()


@router.post("/ask", response_model=QueryResponse)
async def ask(
    request: QueryRequest,
    rag: RAGService = Depends(get_rag_service),
):
    """
    Ask a question over your uploaded documents.
    
    Returns a grounded answer with:
    - **answer**: LLM-generated response using only retrieved document context
    - **citations**: Source chunks with document name, page, and similarity score
    - **latency_ms**: End-to-end latency breakdown
    
    **Tip:** Use `document_ids` to narrow search to specific documents.
    """
    try:
        return await rag.query(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=SearchResponse)
async def semantic_search(
    request: SearchRequest,
    rag: RAGService = Depends(get_rag_service),
):
    """
    Pure semantic search — returns similar chunks without LLM generation.
    
    Useful for:
    - Exploring what's in your documents
    - Debugging retrieval quality
    - Building custom pipelines
    """
    try:
        return await rag.semantic_search(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
