"""FastAPI application entrypoint for cvforge."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import get_settings
from app.db.seed import seed_offers_if_empty
from app.db.session import cleanup_expired_pii, get_db_manager
from app.services.embeddings import get_embedding_provider

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize DB schema and seed IT job offers on startup."""
    settings = get_settings()
    manager = get_db_manager(settings)
    await manager.init_schema()
    async with manager.session_factory() as session:
        await seed_offers_if_empty(session, embedder=get_embedding_provider(settings))
        if settings.cv_run_retention_days > 0:
            await cleanup_expired_pii(session, settings.cv_run_retention_days)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="cvforge",
        version="0.1.0",
        description=(
            "Full-Python ATS CV tailoring engine & hybrid job matcher powered by "
            "FastAPI, LangGraph, SQLAlchemy async, and pgvector."
        ),
        lifespan=lifespan,
    )

    app.include_router(api_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
