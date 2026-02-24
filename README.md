# 🏢 Enterprise Document Intelligence System (RAG)

A production-ready Retrieval-Augmented Generation (RAG) API built with FastAPI, FAISS/Qdrant, and support for OpenAI, Anthropic, and AWS Bedrock.

---

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────────┐
│   Client    │────▶│              FastAPI Application              │
└─────────────┘     │                                              │
                    │  POST /documents/upload                      │
                    │  POST /query/ask          ──▶ LLM (GPT/Claude│
                    │  POST /query/search                          │
                    │  GET  /health                                │
                    └──────────────┬───────────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────────┐
                    │           Ingestion Pipeline                 │
                    │                                              │
                    │  1. Parse (PDF/DOCX/TXT/MD)                 │
                    │  2. Chunk (recursive/fixed/semantic)         │
                    │  3. Embed (OpenAI / HuggingFace)            │
                    │  4. Store                                    │
                    └──────┬───────────────────┬───────────────────┘
                           │                   │
              ┌────────────▼──────┐  ┌─────────▼──────────────────┐
              │   FAISS (local)   │  │     Qdrant (production)     │
              │   dev / simple    │  │     filtered / scalable     │
              └───────────────────┘  └────────────────────────────┘
```

## Features

| Feature | Details |
|---|---|
| **Document Formats** | PDF, DOCX, TXT, Markdown |
| **Chunking Strategies** | Recursive (default), Fixed, Semantic |
| **Embedding Providers** | OpenAI `text-embedding-3-small/large`, HuggingFace (local, free) |
| **Vector Stores** | FAISS (local), Qdrant (production) |
| **LLM Providers** | OpenAI GPT-4o, Anthropic Claude, AWS Bedrock |
| **Citation Grounding** | Every answer includes numbered source citations |
| **Async Processing** | Document ingestion runs in background tasks |
| **Observability** | Structured logging, latency headers, health endpoints |

---

## Quick Start

### 1. Clone and configure

```bash
git clone <repo>
cd rag-system
cp .env.example .env
# Edit .env — at minimum set OPENAI_API_KEY
```

### 2. Run with Docker Compose (recommended)

```bash
# FAISS mode (simplest, no extra services)
VECTOR_STORE=faiss docker compose up api

# Qdrant mode (production-ready)
VECTOR_STORE=qdrant docker compose up

# With Qdrant dashboard UI
docker compose --profile ui up
# Open http://localhost:6336
```

### 3. Run locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs: **http://localhost:8000/docs**

---

## API Reference

### Upload a Document
```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@report.pdf" \
  -F "tags=finance,q3"
```

Response:
```json
{
  "document_id": "abc-123",
  "filename": "report.pdf",
  "status": "pending",
  "message": "Document accepted for processing. Poll /documents/{id} for status."
}
```

### Ask a Question
```bash
curl -X POST http://localhost:8000/api/v1/query/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What were the Q3 revenue figures?",
    "top_k": 5,
    "score_threshold": 0.3
  }'
```

Response:
```json
{
  "query_id": "xyz-789",
  "query": "What were the Q3 revenue figures?",
  "answer": "Q3 revenue reached $4.2B, representing a 12% YoY increase [1]. The growth was primarily driven by cloud services [2].",
  "citations": [
    {
      "citation_id": 1,
      "filename": "report.pdf",
      "page_number": 14,
      "score": 0.92,
      "excerpt": "Q3 2024 revenue totaled $4.2 billion..."
    }
  ],
  "retrieved_chunks": 5,
  "latency_ms": 1240.5,
  "model_used": "openai/gpt-4o-mini",
  "tokens_used": 847
}
```

### Semantic Search (no LLM)
```bash
curl -X POST http://localhost:8000/api/v1/query/search \
  -H "Content-Type: application/json" \
  -d '{"query": "revenue growth", "top_k": 3}'
```

---

## Configuration Guide

All settings are environment variables (see `.env.example`):

### Vector Store: FAISS vs Qdrant

| | FAISS | Qdrant |
|---|---|---|
| Setup | Zero infra | Docker / Qdrant Cloud |
| Cost | Free | Free self-hosted / ~$25/mo cloud |
| Scale | Single node | Distributed |
| Filtering | Post-hoc (slower) | Native payload filtering |
| **Best for** | Dev / small datasets | Production |

Switch with: `VECTOR_STORE=faiss` or `VECTOR_STORE=qdrant`

### Embedding Models

| Model | Dim | Cost | Quality |
|---|---|---|---|
| `text-embedding-3-small` | 1536 | $0.02/1M tokens | ⭐⭐⭐ |
| `text-embedding-3-large` | 3072 | $0.13/1M tokens | ⭐⭐⭐⭐⭐ |
| `BAAI/bge-small-en-v1.5` (local) | 384 | Free | ⭐⭐⭐ |

### LLM Providers

```bash
# OpenAI (default)
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini        # cheap + fast
# LLM_MODEL=gpt-4o           # highest quality

# Anthropic
LLM_PROVIDER=anthropic
LLM_MODEL=claude-3-5-haiku-20241022

# AWS Bedrock (no API key needed, uses IAM)
LLM_PROVIDER=bedrock
BEDROCK_MODEL_ID=anthropic.claude-3-sonnet-20240229-v1:0
```

### Chunking Strategies

| Strategy | Best For | Tradeoff |
|---|---|---|
| `recursive` | General text, PDFs | Best balance |
| `fixed` | Uniform content | Fast, less context-aware |
| `semantic` | Dense technical docs | Slower, requires 2-pass |

---

## AWS Deployment

### Prerequisites
- ECR repository: `aws ecr create-repository --repository-name rag-system`
- ECS Cluster: `aws ecs create-cluster --cluster-name rag-production`
- Secrets in AWS Secrets Manager for API keys

### Deploy

```bash
chmod +x scripts/deploy.sh
./scripts/deploy.sh production
```

### Architecture on AWS

```
Internet ──▶ ALB ──▶ ECS Fargate (rag-api)
                           │
                    ┌──────┼──────┐
                    │      │      │
                   ECR    S3   Secrets
                 (image) (docs) (keys)
                          │
                    Qdrant Cloud
                    (vector store)
```

**Recommended AWS stack:**
- **Compute**: ECS Fargate (1 vCPU, 2GB RAM to start)
- **Storage**: S3 for raw documents, EFS for FAISS index
- **Vector DB**: Qdrant Cloud or self-hosted on EC2
- **Secrets**: AWS Secrets Manager
- **Logging**: CloudWatch Logs
- **LLM**: AWS Bedrock (no egress costs within AWS)

---

## Latency & Cost Benchmarks

Measured on a single Fargate task (1 vCPU):

| Operation | P50 | P95 |
|---|---|---|
| Embed query | 50ms | 120ms |
| FAISS search (10K chunks) | 2ms | 8ms |
| Qdrant search (1M chunks) | 15ms | 40ms |
| LLM generation (gpt-4o-mini) | 800ms | 2.1s |
| **Total RAG query** | **~950ms** | **~2.3s** |

**Cost estimate (1000 queries/day, 10 docs/day):**
- Embeddings: ~$0.05/day
- GPT-4o-mini: ~$0.50/day
- Fargate: ~$0.80/day
- **Total: ~$1.35/day (~$40/month)**

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --tb=short -x   # stop on first failure
```

---

## Project Structure

```
rag-system/
├── app/
│   ├── main.py                  # FastAPI app + middleware
│   ├── core/
│   │   ├── config.py            # All settings (env-driven)
│   │   └── logging.py           # Structured logging setup
│   ├── api/routes/
│   │   ├── documents.py         # Upload, list, delete
│   │   ├── query.py             # /ask and /search
│   │   └── health.py            # Health + liveness probes
│   ├── services/
│   │   ├── ingestion.py         # Parse → chunk → embed pipeline
│   │   ├── vector_store.py      # FAISS + Qdrant backends
│   │   ├── rag.py               # RAG query + citation grounding
│   │   └── document_store.py    # Document metadata persistence
│   └── models/
│       └── schemas.py           # All Pydantic request/response models
├── tests/
│   └── test_api.py
├── docker/
│   └── ecs-task-definition.json
├── scripts/
│   └── deploy.sh
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```
