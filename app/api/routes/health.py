"""Health check endpoints."""
import time
from fastapi import APIRouter
from app.models.schemas import HealthResponse, ComponentHealth
from app.services.vector_store import get_vector_store
from app.services.document_store import get_document_store

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    """Full system health check — checks vector store and document store."""
    components = {}

    # Vector store
    t0 = time.perf_counter()
    try:
        vs_health = await get_vector_store().health_check()
        components["vector_store"] = ComponentHealth(
            status=vs_health.get("status", "ok"),
            latency_ms=(time.perf_counter() - t0) * 1000,
            details=vs_health,
        )
    except Exception as e:
        components["vector_store"] = ComponentHealth(status="error", details={"error": str(e)})

    # Document store
    t0 = time.perf_counter()
    try:
        ds_health = await get_document_store().health_check()
        components["document_store"] = ComponentHealth(
            status=ds_health.get("status", "ok"),
            latency_ms=(time.perf_counter() - t0) * 1000,
            details=ds_health,
        )
    except Exception as e:
        components["document_store"] = ComponentHealth(status="error", details={"error": str(e)})

    overall = "ok" if all(c.status == "ok" for c in components.values()) else "degraded"

    return HealthResponse(status=overall, version="1.0.0", components=components)


@router.get("/health/live", include_in_schema=False)
async def liveness():
    """Kubernetes liveness probe."""
    return {"status": "ok"}


@router.get("/health/ready", include_in_schema=False)
async def readiness():
    """Kubernetes readiness probe."""
    return {"status": "ok"}
