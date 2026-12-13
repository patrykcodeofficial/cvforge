"""FastAPI application entrypoint for cvforge."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import get_settings
from app.db.seed import seed_offers_if_empty
from app.db.session import cleanup_expired_pii, get_db_manager
from app.services.embeddings import get_embedding_provider

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


async def _bootstrap_database(settings, manager) -> None:
    """Initialize DB schema, seed empty dev DB, and purge expired PII."""
    await manager.init_schema()
    async with manager.session_factory() as session:
        await seed_offers_if_empty(session, embedder=get_embedding_provider(settings))
        if settings.cv_run_retention_days > 0:
            await cleanup_expired_pii(session, settings.cv_run_retention_days)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Keep cold-start HTTP binding instant on PostgreSQL; run DB bootstrap in background."""
    settings = get_settings()
    manager = get_db_manager(settings)
    bg_task: asyncio.Task[None] | None = None

    if settings.is_postgres:
        async def _safe_pg_bootstrap() -> None:
            for attempt in range(1, 4):
                try:
                    await _bootstrap_database(settings, manager)
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if attempt >= 3:
                        logger.exception("Background PostgreSQL bootstrap failed after %d attempts", attempt)
                        return
                    logger.warning(
                        "Background PostgreSQL bootstrap attempt %d failed; retrying in %ds",
                        attempt,
                        attempt * 2,
                        exc_info=True,
                    )
                    await asyncio.sleep(attempt * 2)

        bg_task = asyncio.create_task(_safe_pg_bootstrap())
    else:
        await _bootstrap_database(settings, manager)

    try:
        yield
    finally:
        if bg_task is not None:
            if not bg_task.done():
                bg_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await bg_task
        await manager.dispose()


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

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    app.include_router(api_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    return app


app = create_app()
