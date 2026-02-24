"""
Configuration - all settings driven by environment variables.
Copy .env.example to .env and fill in your values.
"""
from typing import Literal, List
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # ── App ──────────────────────────────────────────────────────────────────
    APP_ENV: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: str = "INFO"
    ALLOWED_ORIGINS: List[str] = ["*"]

    # ── Vector Store ─────────────────────────────────────────────────────────
    VECTOR_STORE: Literal["faiss", "qdrant"] = "faiss"

    # FAISS
    FAISS_INDEX_PATH: str = "./data/faiss_index"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION: str = "documents"

    # ── Embeddings ───────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "text-embedding-3-small"        # OpenAI default
    EMBEDDING_PROVIDER: Literal["openai", "huggingface"] = "openai"
    EMBEDDING_DIMENSION: int = 1536                        # text-embedding-3-small
    EMBEDDING_BATCH_SIZE: int = 100

    # HuggingFace alternative (free, local)
    HF_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

    # ── LLM ──────────────────────────────────────────────────────────────────
    LLM_PROVIDER: Literal["openai", "anthropic", "bedrock"] = "openai"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 1024

    # OpenAI
    OPENAI_API_KEY: str = ""

    # Anthropic
    ANTHROPIC_API_KEY: str = ""

    # AWS Bedrock
    AWS_REGION: str = "us-east-1"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    BEDROCK_MODEL_ID: str = "anthropic.claude-3-sonnet-20240229-v1:0"

    # ── Chunking ─────────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 512           # tokens per chunk
    CHUNK_OVERLAP: int = 64         # overlap between chunks
    CHUNKING_STRATEGY: Literal["fixed", "semantic", "recursive"] = "recursive"

    # ── Retrieval ────────────────────────────────────────────────────────────
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_SCORE_THRESHOLD: float = 0.3   # cosine similarity minimum
    RERANKING_ENABLED: bool = False

    # ── Storage ──────────────────────────────────────────────────────────────
    UPLOAD_DIR: str = "./data/uploads"
    MAX_FILE_SIZE_MB: int = 50

    # AWS S3 (optional, for production document storage)
    S3_BUCKET: str = ""
    S3_PREFIX: str = "rag-uploads/"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
