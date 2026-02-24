"""
RAG Query Service
Retrieves relevant chunks and generates grounded answers with citations.
"""
import logging
import time
from typing import List, Optional
import uuid

from app.core.config import settings
from app.models.schemas import (
    QueryRequest, QueryResponse, Citation, SearchResult,
    SearchRequest, SearchResponse
)
from app.services.vector_store import VectorStore
from app.services.ingestion import EmbeddingService

logger = logging.getLogger(__name__)


# ── Prompt Templates ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert document analyst. Your job is to answer questions 
based ONLY on the provided source documents. 

Rules:
1. Only use information from the provided context chunks.
2. If the answer is not in the context, say "I couldn't find information about this in the provided documents."
3. Always cite your sources using [1], [2], etc. referencing the chunk numbers provided.
4. Be precise and concise. Prefer quoting exact figures and facts from the source.
5. Never make up information or use outside knowledge.
"""

RAG_PROMPT_TEMPLATE = """Here are the relevant document excerpts:

{context}

---
Question: {query}

Please provide a comprehensive answer based solely on the above excerpts. 
Use citation markers [1], [2], etc. to reference specific chunks."""


def _build_context(results: List[SearchResult]) -> str:
    """Format retrieved chunks into a numbered context block."""
    blocks = []
    for i, r in enumerate(results, 1):
        page_info = f" (Page {r.page_number})" if r.page_number else ""
        blocks.append(
            f"[{i}] Source: {r.filename}{page_info} | Score: {r.score:.3f}\n{r.text}"
        )
    return "\n\n---\n\n".join(blocks)


# ── LLM Clients ───────────────────────────────────────────────────────────────

class LLMClient:
    """Unified LLM interface supporting OpenAI, Anthropic, and AWS Bedrock."""

    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        self.model = settings.LLM_MODEL
        self._openai = None
        self._anthropic = None

    def complete(self, system: str, user: str) -> tuple[str, Optional[int]]:
        """Returns (answer_text, tokens_used)."""
        if self.provider == "openai":
            return self._openai_complete(system, user)
        elif self.provider == "anthropic":
            return self._anthropic_complete(system, user)
        elif self.provider == "bedrock":
            return self._bedrock_complete(system, user)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

    def _openai_complete(self, system: str, user: str) -> tuple[str, int]:
        from openai import OpenAI
        if not self._openai:
            self._openai = OpenAI(api_key=settings.OPENAI_API_KEY)

        resp = self._openai.chat.completions.create(
            model=self.model,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content, resp.usage.total_tokens

    def _anthropic_complete(self, system: str, user: str) -> tuple[str, int]:
        import anthropic
        if not self._anthropic:
            self._anthropic = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

        resp = self._anthropic.messages.create(
            model=self.model,
            system=system,
            max_tokens=settings.LLM_MAX_TOKENS,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text, resp.usage.input_tokens + resp.usage.output_tokens

    def _bedrock_complete(self, system: str, user: str) -> tuple[str, int]:
        import boto3, json
        client = boto3.client(
            "bedrock-runtime",
            region_name=settings.AWS_REGION,
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID or None,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY or None,
        )
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": settings.LLM_MAX_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        })
        resp = client.invoke_model(modelId=settings.BEDROCK_MODEL_ID, body=body)
        result = json.loads(resp["body"].read())
        text = result["content"][0]["text"]
        usage = result.get("usage", {})
        tokens = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        return text, tokens


# ── RAG Service ────────────────────────────────────────────────────────────────

class RAGService:
    """
    Core RAG pipeline: embed query → retrieve chunks → generate grounded answer.
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.embedding_service = EmbeddingService()
        self.llm = LLMClient()

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Full RAG pipeline."""
        t0 = time.perf_counter()

        # 1. Embed the query
        query_vector = self.embedding_service.embed_query(request.query)

        # 2. Retrieve similar chunks
        results = await self.vector_store.search(
            query_vector=query_vector,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            filter_document_ids=request.document_ids,
        )

        if not results:
            return QueryResponse(
                query=request.query,
                answer="I couldn't find any relevant information in the uploaded documents for your question.",
                citations=[],
                retrieved_chunks=0,
                latency_ms=(time.perf_counter() - t0) * 1000,
                model_used=f"{settings.LLM_PROVIDER}/{settings.LLM_MODEL}",
            )

        # 3. Build context + generate answer
        context = _build_context(results)
        prompt = RAG_PROMPT_TEMPLATE.format(context=context, query=request.query)
        answer, tokens = self.llm.complete(system=SYSTEM_PROMPT, user=prompt)

        # 4. Build citations
        citations = [
            Citation(
                citation_id=i + 1,
                document_id=r.document_id,
                filename=r.filename,
                chunk_index=r.chunk_index,
                page_number=r.page_number,
                score=r.score,
                excerpt=r.text[:500] + ("..." if len(r.text) > 500 else ""),
            )
            for i, r in enumerate(results)
        ]

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"RAG query completed | chunks={len(results)} | "
            f"tokens={tokens} | latency={latency_ms:.0f}ms"
        )

        return QueryResponse(
            query=request.query,
            answer=answer,
            citations=citations,
            retrieved_chunks=len(results),
            latency_ms=latency_ms,
            model_used=f"{settings.LLM_PROVIDER}/{settings.LLM_MODEL}",
            tokens_used=tokens,
        )

    async def semantic_search(self, request: SearchRequest) -> SearchResponse:
        """Pure semantic search without LLM generation."""
        t0 = time.perf_counter()
        query_vector = self.embedding_service.embed_query(request.query)
        results = await self.vector_store.search(
            query_vector=query_vector,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            filter_document_ids=request.document_ids,
        )
        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


# ── Singleton ──────────────────────────────────────────────────────────────────

_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    from app.services.vector_store import get_vector_store
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(vector_store=get_vector_store())
    return _rag_service
