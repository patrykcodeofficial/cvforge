"""REST & SSE endpoints for cvforge."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.rate_limit import match_rate_limit_dependency, rate_limit_dependency
from app.config import Settings, get_settings
from app.db.models import CandidateProfileModel, CvRunModel, JobOfferModel
from app.db.seed import get_demo_profile
from app.db.session import cleanup_expired_pii, get_db_manager, get_db_session
from app.graph.state import CvGraphState
from app.schemas.cv import (
    CvContent,
    CvGenerateRequest,
    CvGenerateResponse,
    CvUpdateRequest,
    CvUpdateResponse,
)
from app.schemas.offer import JobOfferOut, OfferMatchRequest, OfferMatchResponse
from app.schemas.profile import CandidateProfile
from app.services.ats_renderer import check_one_page_fit_async, render_cv_html
from app.services.embeddings import get_embedding_provider
from app.services.llm import LlmRateLimitError, LlmUnavailableError, get_llm_provider
from app.services.matching import clear_match_cache, match_job_offers
from app.services.pdf_export import is_weasyprint_available, render_pdf_bytes_async
from app.services.pdf_parser import parse_freeform_experience_text, parse_pdf_bytes
from app.services.skills import slugify
from app.services.sync import (
    SyncResult,
    hydrate_missing_offer_dates,
    resolve_offer_apply_url,
    sync_eldorado_offers,
)

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_PDF_UPLOAD_BYTES = 10 * 1024 * 1024
PDF_READ_CHUNK_BYTES = 64 * 1024
SSE_HEARTBEAT_SECONDS = 6.0
_SYNC_LOCK = asyncio.Lock()


def _normalize_profile_input(profile: CandidateProfile) -> CandidateProfile:
    """If freeform raw_experience_text was sent without structured entries, parse it cleanly."""
    if (
        profile.raw_experience_text
        and not profile.experience
        and not profile.projects
        and not profile.education
    ):
        parsed = parse_freeform_experience_text(
            profile.raw_experience_text,
            fallback_role=profile.role,
            file_name=profile.file_name or "manual.txt",
        )
        return profile.model_copy(
            update={
                "summary": profile.summary or parsed.summary,
                "experience": parsed.experience,
                "projects": parsed.projects,
                "education": parsed.education or profile.education,
                "languages": parsed.languages or profile.languages,
                "raw_experience_text": None,
            }
        )
    return profile


async def _prepare_initial_state(
    req: CvGenerateRequest,
    settings: Settings,
) -> CvGraphState:
    profile = _normalize_profile_input(req.profile)
    offer_text = (req.offer_text or "").strip()
    title_hint = ""
    company_hint = ""
    keywords_hint: list[str] = []
    language_hint: str | None = None

    if req.offer_id is not None:
        # Short-lived session released BEFORE long-running LLM/WeasyPrint workflow
        manager = get_db_manager()
        async with manager.session_factory() as lookup_session:
            offer_row = await lookup_session.get(JobOfferModel, req.offer_id)
        if offer_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job offer id={req.offer_id} not found.",
            )
        offer_text = offer_text or offer_row.description
        title_hint = offer_row.title
        company_hint = offer_row.company
        keywords_hint = list(offer_row.keywords or [])
        language_hint = offer_row.language
    elif not offer_text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide either offer_id or non-empty offer_text.",
        )

    return CvGraphState(
        profile=profile,
        offer_text=offer_text,
        offer_id=req.offer_id,
        offer_title_hint=title_hint,
        offer_company_hint=company_hint,
        offer_keywords_hint=keywords_hint,
        offer_language_hint=language_hint,
        requested_language=req.language,
        validation_errors=[],
        fits_one_page=True,
        page_fill=0.0,
        attempt=0,
        max_attempts=settings.max_cv_attempts,
        rendered_html="",
        provider=settings.effective_llm_provider,
        step_events=[],
    )


async def _persist_cv_run(
    session: AsyncSession,
    profile: CandidateProfile,
    final_state: dict[str, Any],
    latency_ms: int,
) -> CvRunModel:
    profile_row = CandidateProfileModel(
        id=str(uuid.uuid4()),
        name=(profile.name or "")[:160],
        email=(profile.email or "")[:160],
        location=profile.location[:120] if profile.location else None,
        role=(profile.role or "")[:160],
        links=[lnk.model_dump() for lnk in profile.links],
        skills=list(profile.skills),
        experience=[e.model_dump() for e in profile.experience],
        projects=[p.model_dump() for p in profile.projects],
        education=[ed.model_dump() for ed in profile.education],
        languages=[lg.model_dump() for lg in profile.languages],
    )
    session.add(profile_row)

    parsed_offer = final_state["parsed_offer"]
    materialized_cv: CvContent = final_state["materialized_cv"]
    errors = list(final_state.get("validation_errors") or [])
    fits = bool(final_state.get("fits_one_page", True))
    verified = len(errors) == 0 and fits

    run_row = CvRunModel(
        id=str(uuid.uuid4()),
        profile_id=profile_row.id,
        offer_title=(parsed_offer.title or "")[:200],
        offer_company=(parsed_offer.company or "")[:140],
        language=materialized_cv.language,
        status="verified" if verified else "warning",
        attempts=int(final_state.get("attempt", 1)),
        hallucination_violations=errors,
        fits_one_page=fits,
        latency_ms=latency_ms,
        provider=str(final_state.get("provider", "local"))[:40],
        cv_json=materialized_cv.model_dump(),
        rendered_html=str(final_state.get("rendered_html", "")),
    )
    session.add(run_row)
    await session.commit()
    return run_row


async def _persist_cv_run_short_lived(
    profile: CandidateProfile,
    final_state: dict[str, Any],
    latency_ms: int,
) -> CvRunModel:
    """Persist CV run using a fresh short-lived DB session after LLM/PDF work completes."""
    manager = get_db_manager()
    async with manager.session_factory() as session:
        return await _persist_cv_run(session, profile, final_state, latency_ms)


@router.get("/health")
async def health_check(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Return service health, DB dialect, offer count, and active providers."""
    offers_count = await session.scalar(select(func.count()).select_from(JobOfferModel))
    dialect = session.bind.dialect.name if session.bind is not None else "unknown"
    return {
        "status": "ok",
        "database": dialect,
        "offers_count": int(offers_count or 0),
        "llm_provider": settings.effective_llm_provider,
        "llm_models": settings.active_llm_models,
        "llm_reasoning_effort": settings.llm_reasoning_effort,
        "embedding_provider": settings.effective_embedding_provider,
        "pdf_export_available": is_weasyprint_available(),
    }


@router.get("/api/profile/demo", response_model=CandidateProfile)
async def get_demo_candidate_profile(
    settings: Settings = Depends(get_settings),
) -> CandidateProfile:
    """Return canonical demo candidate profile JSON (or override from DEMO_PROFILE_PATH)."""
    return get_demo_profile(settings)


@router.post(
    "/api/profile/parse-pdf",
    response_model=CandidateProfile,
    dependencies=[Depends(rate_limit_dependency)],
)
async def parse_uploaded_pdf(file: UploadFile = File(...)) -> CandidateProfile:
    """Extract candidate skills, experience, and contact info from an uploaded PDF via pypdf."""
    filename = file.filename or "uploaded.pdf"
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(PDF_READ_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_PDF_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="PDF file exceeds 10 MB limit.",
            )
        chunks.append(chunk)
    content = b"".join(chunks)
    try:
        return await asyncio.to_thread(parse_pdf_bytes, content, file_name=filename)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post(
    "/api/offers/match",
    response_model=OfferMatchResponse,
    dependencies=[Depends(match_rate_limit_dependency)],
)
async def match_offers(
    req: OfferMatchRequest,
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> OfferMatchResponse:
    """Run hybrid exact/alias + semantic vector matching against indexed IT job offers."""
    embedder = get_embedding_provider(settings)
    result = await match_job_offers(session=session, request=req, embedder=embedder)
    if any(
        m.offer.posted_at is None
        and (m.offer.url or "").startswith("https://czyjesteldorado.pl/praca/")
        for m in result.matches
    ):
        # Release the read session before bounded concurrent HTTP date hydration
        if session.in_transaction():
            await session.rollback()
        await hydrate_missing_offer_dates(
            [m.offer for m in result.matches],
            get_db_manager(),
        )
    return result


@router.get(
    "/api/offers/{offer_id}",
    response_model=JobOfferOut,
    dependencies=[Depends(match_rate_limit_dependency)],
)
async def get_single_offer(
    offer_id: int,
    session: AsyncSession = Depends(get_db_session),
) -> JobOfferOut:
    """Return full details for a single indexed job offer (used when opening offers in a new tab)."""
    offer_row = await session.get(JobOfferModel, offer_id)
    if offer_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job offer id={offer_id} not found.",
        )
    lang = "en" if offer_row.language == "en" else "pl"
    return JobOfferOut(
        id=offer_row.id,
        slug=offer_row.slug,
        title=offer_row.title,
        company=offer_row.company,
        city=offer_row.city,
        work_mode=offer_row.work_mode,
        salary=offer_row.salary,
        seniority=offer_row.seniority,
        language=lang,
        keywords=list(offer_row.keywords or []),
        description=offer_row.description,
        url=offer_row.url,
        apply_url=offer_row.apply_url,
        source=offer_row.source,
        posted_at=offer_row.posted_at,
    )


@router.get(
    "/api/offers/{offer_id}/apply",
    dependencies=[Depends(match_rate_limit_dependency)],
)
async def redirect_to_original_offer(offer_id: int) -> RedirectResponse:
    """Redirect directly to the source job portal (resolving & caching apply_url on demand)."""
    manager = get_db_manager()
    async with manager.session_factory() as session:
        offer_row = await session.get(JobOfferModel, offer_id)
        if offer_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job offer id={offer_id} not found.",
            )
        cached_apply = (offer_row.apply_url or "").strip()
        offer_url = (offer_row.url or "").strip()

    target_url = cached_apply
    if not target_url and offer_url.startswith("https://czyjesteldorado.pl/"):
        resolved_apply, resolved_source = await resolve_offer_apply_url(offer_url)
        if resolved_apply:
            target_url = resolved_apply
            # Cache resolved apply_url & source in DB using a short-lived session
            async with manager.session_factory() as update_session:
                row = await update_session.get(JobOfferModel, offer_id)
                if row is not None:
                    row.apply_url = resolved_apply[:300]
                    if resolved_source and not row.source:
                        row.source = resolved_source[:120]
                    await update_session.commit()

    final_url = target_url or offer_url
    if not final_url or not final_url.startswith(("https://", "http://")):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Offer has no external URL.",
        )

    return RedirectResponse(url=final_url, status_code=status.HTTP_302_FOUND)


@router.post("/api/sync/run", response_model=SyncResult)
async def run_offer_sync(
    max_pages: int = Query(default=80, ge=1, le=300),
    x_sync_token: str | None = Header(default=None, alias="X-Sync-Token"),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> SyncResult:
    """Sync newest IT job offers from czyjesteldorado.pl (protected by X-Sync-Token)."""
    expected_token = (settings.sync_token or "").strip()
    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Offer sync is disabled: SYNC_TOKEN is not configured.",
        )
    if not hmac.compare_digest(x_sync_token or "", expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-Sync-Token header.",
        )

    if _SYNC_LOCK.locked():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Offer sync is already running.",
        )

    async with _SYNC_LOCK:
        result = await sync_eldorado_offers(
            session=session,
            embedder=get_embedding_provider(settings),
            sitemap_url=settings.sync_sitemap_url,
            max_pages=max_pages,
            delay_seconds=settings.sync_delay_seconds,
        )
        clear_match_cache()
        if settings.cv_run_retention_days > 0:
            await cleanup_expired_pii(session, settings.cv_run_retention_days)
        return result


@router.post(
    "/api/cv/generate",
    response_model=CvGenerateResponse,
    dependencies=[Depends(rate_limit_dependency)],
)
async def generate_cv_sync(
    req: CvGenerateRequest,
    settings: Settings = Depends(get_settings),
) -> CvGenerateResponse:
    """Run the 4-node LangGraph CV workflow synchronously and persist the result."""
    from app.graph.workflow import build_cv_graph

    initial_state = await _prepare_initial_state(req, settings)
    graph = build_cv_graph(
        llm=get_llm_provider(settings),
        embedder=get_embedding_provider(settings),
    )

    started = time.perf_counter()
    try:
        final_state: dict[str, Any] = await graph.ainvoke(initial_state)
    except LlmRateLimitError as exc:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers=headers,
        ) from exc
    except LlmUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    latency_ms = int((time.perf_counter() - started) * 1000)

    run_row = await _persist_cv_run_short_lived(initial_state["profile"], final_state, latency_ms)
    materialized_cv: CvContent = final_state["materialized_cv"]
    errors = list(final_state.get("validation_errors") or [])
    fits = bool(final_state.get("fits_one_page", True))

    return CvGenerateResponse(
        run_id=run_row.id,
        language=materialized_cv.language,
        verified=(len(errors) == 0 and fits),
        fits_one_page=fits,
        page_fill=float(final_state.get("page_fill", 0.0)),
        attempts=int(final_state.get("attempt", 1)),
        provider=str(final_state.get("provider", "local")),
        latency_ms=latency_ms,
        validation_errors=errors,
        cv=materialized_cv,
        html=str(final_state.get("rendered_html", "")),
    )


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post(
    "/api/cv/generate/stream",
    dependencies=[Depends(rate_limit_dependency)],
)
async def generate_cv_stream(
    req: CvGenerateRequest,
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Stream real-time Server-Sent Events (SSE) for each node in the LangGraph CV workflow."""
    from app.graph.workflow import build_cv_graph

    initial_state = await _prepare_initial_state(req, settings)
    graph = build_cv_graph(
        llm=get_llm_provider(settings),
        embedder=get_embedding_provider(settings),
    )

    async def event_stream() -> AsyncIterator[str]:
        started = time.perf_counter()
        merged_state: dict[str, Any] = dict(initial_state)

        try:
            stream_iter = graph.astream(initial_state, stream_mode="updates").__aiter__()
            pending_next: asyncio.Task[Any] | None = None
            try:
                while True:
                    if pending_next is None:
                        pending_next = asyncio.create_task(stream_iter.__anext__())
                    done, _ = await asyncio.wait({pending_next}, timeout=SSE_HEARTBEAT_SECONDS)
                    if not done:
                        yield ": ping\n\n"
                        continue
                    task = pending_next
                    pending_next = None
                    try:
                        chunk = task.result()
                    except StopAsyncIteration:
                        break

                    for node_name, update in chunk.items():
                        if isinstance(update, dict):
                            merged_state.update(update)
                        step_payload: dict[str, Any] = {
                            "node": node_name,
                            "status": "done",
                            "attempt": int(merged_state.get("attempt", 1)),
                        }
                        if node_name == "parse_offer" and "parsed_offer" in merged_state:
                            step_payload["language"] = merged_state["parsed_offer"].language
                            step_payload["skillsCount"] = len(
                                merged_state["parsed_offer"].required_skills
                            )
                        elif node_name == "match_evidence" and "matched_evidence" in merged_state:
                            step_payload["matchedSkills"] = len(
                                merged_state["matched_evidence"].matched_skills
                            )
                        elif node_name == "verify_and_fit":
                            step_payload["fitsOnePage"] = bool(
                                merged_state.get("fits_one_page", True)
                            )
                            step_payload["violations"] = len(
                                merged_state.get("validation_errors") or []
                            )

                        yield _format_sse("step", step_payload)
            finally:
                if pending_next is not None:
                    if not pending_next.done():
                        pending_next.cancel()
                    with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                        await pending_next
                aclose = getattr(stream_iter, "aclose", None)
                if callable(aclose):
                    with contextlib.suppress(Exception):
                        await aclose()

            latency_ms = int((time.perf_counter() - started) * 1000)
            run_row = await _persist_cv_run_short_lived(
                initial_state["profile"], merged_state, latency_ms
            )

            materialized_cv: CvContent = merged_state["materialized_cv"]
            errors = list(merged_state.get("validation_errors") or [])
            fits = bool(merged_state.get("fits_one_page", True))

            final_payload = {
                "runId": run_row.id,
                "language": materialized_cv.language,
                "verified": len(errors) == 0 and fits,
                "fitsOnePage": fits,
                "pageFill": float(merged_state.get("page_fill", 0.0)),
                "attempts": int(merged_state.get("attempt", 1)),
                "provider": str(merged_state.get("provider", "local")),
                "latencyMs": latency_ms,
                "validationErrors": errors,
                "cv": materialized_cv.model_dump(),
                "html": str(merged_state.get("rendered_html", "")),
            }
            yield _format_sse("complete", final_payload)
        except asyncio.CancelledError:
            raise
        except LlmRateLimitError as exc:
            yield _format_sse(
                "error",
                {
                    "code": "rate_limit",
                    "retryAfter": exc.retry_after,
                    "detail": str(exc),
                },
            )
        except LlmUnavailableError as exc:
            yield _format_sse(
                "error",
                {
                    "code": "llm_unavailable",
                    "detail": str(exc),
                },
            )
        except Exception:
            logger.exception("Unhandled error during CV SSE generation")
            yield _format_sse(
                "error",
                {"detail": "Nie udało się wygenerować CV. Spróbuj ponownie za chwilę."},
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.put(
    "/api/cv/{run_id}",
    response_model=CvUpdateResponse,
    dependencies=[Depends(rate_limit_dependency)],
)
async def update_cv_run(
    run_id: str,
    req: CvUpdateRequest,
) -> CvUpdateResponse:
    """Persist user edits to a generated CV, re-render monochrome ATS HTML, and verify 1-page fit."""
    manager = get_db_manager()
    async with manager.session_factory() as check_session:
        existing = await check_session.get(CvRunModel, run_id)
        if existing is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CV run not found.")

    rendered_html = render_cv_html(req.cv)
    fit = await check_one_page_fit_async(req.cv, rendered_html)

    async with manager.session_factory() as save_session:
        run_row = await save_session.get(CvRunModel, run_id)
        if run_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CV run not found.")
        run_row.language = req.cv.language
        run_row.cv_json = req.cv.model_dump()
        run_row.rendered_html = rendered_html
        run_row.fits_one_page = fit.fits_one_page
        await save_session.commit()

    return CvUpdateResponse(
        run_id=run_id,
        fits_one_page=fit.fits_one_page,
        page_fill=fit.page_fill,
        cv=req.cv,
        html=rendered_html,
    )


@router.get("/api/cv/{run_id}/html", response_class=HTMLResponse)
async def get_cv_html(
    run_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> HTMLResponse:
    """Return the standalone monochrome ATS Layout A HTML document for a run."""
    run_row = await session.get(CvRunModel, run_id)
    if run_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CV run not found.")
    return HTMLResponse(
        content=run_row.rendered_html,
        status_code=status.HTTP_200_OK,
        headers={
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
            ),
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )


@router.get(
    "/api/cv/{run_id}/pdf",
    dependencies=[Depends(rate_limit_dependency)],
)
async def get_cv_pdf(
    run_id: str,
) -> Response:
    """Return an A4 PDF via WeasyPrint when available, or HTTP 501 with print-fallback hint."""
    # Release DB connection BEFORE waiting on WeasyPrint Semaphore(1) / rendering
    manager = get_db_manager()
    async with manager.session_factory() as session:
        run_row = await session.get(CvRunModel, run_id)
        if run_row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="CV run not found.")
        rendered_html = run_row.rendered_html
        cv_json = run_row.cv_json
        offer_company = (run_row.offer_company or "").strip()

    pdf_bytes = await render_pdf_bytes_async(rendered_html)
    if pdf_bytes is None:
        return JSONResponse(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            content={
                "detail": (
                    "Server-side PDF rendering via WeasyPrint requires GTK/Pango libraries "
                    "(pre-installed in Docker). Use the browser print-to-PDF fallback."
                ),
                "fallback": "window.print",
                "html_url": f"/api/cv/{run_id}/html",
            },
        )

    name = ""
    if isinstance(cv_json, dict):
        basics = cv_json.get("basics")
        if isinstance(basics, dict):
            name = str(basics.get("name", ""))
    company_slug = ""
    if offer_company and offer_company.lower() not in ("unknown company", "własna oferta", "wlasna oferta"):
        company_slug = slugify(offer_company, fallback="")[:48].strip("-")
    base_slug = slugify(name or "cv")
    filename = f"CV_{base_slug}_{company_slug}.pdf" if company_slug else f"CV_{base_slug}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
