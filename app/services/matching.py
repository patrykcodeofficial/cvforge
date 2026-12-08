"""Hybrid job offer matching: normalized alias skill overlap + pgvector/cosine semantic similarity."""

from __future__ import annotations

import math

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import JobOfferModel
from app.schemas.offer import JobOfferOut, OfferMatchItem, OfferMatchRequest, OfferMatchResponse
from app.services.embeddings import EmbeddingProvider, cosine_similarity, get_embedding_provider
from app.services.skills import skill_key, strip_diacritics

RRF_K = 60.0


def _build_query_text(req: OfferMatchRequest) -> str:
    parts = [req.role.strip(), " ".join(req.skills), req.summary.strip()]
    return " ".join(p for p in parts if p)


def _offer_to_schema(model: JobOfferModel) -> JobOfferOut:
    lang = "en" if model.language == "en" else "pl"
    return JobOfferOut(
        id=model.id,
        slug=model.slug,
        title=model.title,
        company=model.company,
        city=model.city,
        work_mode=model.work_mode,
        salary=model.salary,
        seniority=model.seniority,
        language=lang,
        keywords=list(model.keywords or []),
        description=model.description,
        url=model.url,
    )


async def match_job_offers(
    session: AsyncSession,
    request: OfferMatchRequest,
    embedder: EmbeddingProvider | None = None,
) -> OfferMatchResponse:
    """Rank indexed job offers via hybrid exact/alias skill overlap + vector similarity (RRF + weighted)."""
    provider = embedder or get_embedding_provider()
    query_text = _build_query_text(request)
    query_vec = await provider.embed(query_text) if query_text else []

    dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"

    # On PostgreSQL with pgvector, delegate vector cosine distance to pgvector `<=>` operator
    rows_with_semantic: list[tuple[JobOfferModel, float]] = []
    has_nonzero_query = bool(query_vec) and any(v != 0.0 for v in query_vec)
    if dialect_name == "postgresql" and has_nonzero_query:
        distance_expr = JobOfferModel.embedding.cosine_distance(query_vec).label("distance")
        stmt = select(JobOfferModel, distance_expr).order_by(distance_expr)
        result = await session.execute(stmt)
        for offer_row, dist in result.all():
            if dist is not None:
                dist_f = float(dist)
                sim = max(0.0, min(1.0, 1.0 - dist_f)) if math.isfinite(dist_f) else 0.0
            else:
                sim = 0.0
            rows_with_semantic.append((offer_row, sim))
    else:
        offers = list((await session.scalars(select(JobOfferModel))).all())
        for offer_row in offers:
            emb = offer_row.embedding or []
            sim = cosine_similarity(query_vec, emb) if (query_vec and emb) else 0.0
            rows_with_semantic.append((offer_row, sim))

    if not rows_with_semantic:
        return OfferMatchResponse(total_offers=0, matches=[])

    # Build canonical user skill map
    user_skill_keys = {skill_key(s) for s in request.skills if s.strip()}
    role_tokens = {
        tok
        for tok in strip_diacritics(request.role).lower().replace("/", " ").replace("-", " ").split()
        if len(tok) >= 2
    }

    scored_entries: list[dict[str, object]] = []
    for offer_row, semantic_sim in rows_with_semantic:
        keywords = list(offer_row.keywords or [])
        matched: list[str] = []
        missing: list[str] = []
        for kw in keywords:
            if skill_key(kw) in user_skill_keys:
                matched.append(kw)
            else:
                missing.append(kw)

        skill_score = (len(matched) / len(keywords)) if keywords else 0.0

        # Small role-title affinity tie-breaker (e.g. "frontend" vs "backend")
        offer_title_folded = strip_diacritics(offer_row.title).lower()
        role_hits = sum(1 for tok in role_tokens if tok in offer_title_folded)
        role_bonus = min(0.08, role_hits * 0.03)

        scored_entries.append(
            {
                "offer": offer_row,
                "matched": matched,
                "missing": missing,
                "skill_score": skill_score,
                "semantic_score": semantic_sim,
                "role_bonus": role_bonus,
            }
        )

    # Reciprocal Rank Fusion (RRF) across lexical skill ranking & semantic vector ranking
    by_skill_rank = sorted(
        range(len(scored_entries)),
        key=lambda i: (
            float(scored_entries[i]["skill_score"]),  # type: ignore[arg-type]
            len(scored_entries[i]["matched"]),  # type: ignore[arg-type]
        ),
        reverse=True,
    )
    by_semantic_rank = sorted(
        range(len(scored_entries)),
        key=lambda i: float(scored_entries[i]["semantic_score"]),  # type: ignore[arg-type]
        reverse=True,
    )

    skill_rank_pos = {idx: rank + 1 for rank, idx in enumerate(by_skill_rank)}
    semantic_rank_pos = {idx: rank + 1 for rank, idx in enumerate(by_semantic_rank)}

    max_rrf = (1.0 / (RRF_K + 1.0)) + (1.0 / (RRF_K + 1.0))

    items: list[OfferMatchItem] = []
    for idx, entry in enumerate(scored_entries):
        skill_score = float(entry["skill_score"])  # type: ignore[arg-type]
        semantic_score = float(entry["semantic_score"])  # type: ignore[arg-type]
        role_bonus = float(entry["role_bonus"])  # type: ignore[arg-type]

        rrf_raw = (1.0 / (RRF_K + skill_rank_pos[idx])) + (1.0 / (RRF_K + semantic_rank_pos[idx]))
        rrf_norm = rrf_raw / max_rrf

        # Weighted hybrid score combining direct skill coverage, cosine similarity, and RRF rank consensus
        hybrid_score = round(
            min(1.0, 0.65 * skill_score + 0.25 * semantic_score + 0.10 * rrf_norm + role_bonus),
            4,
        )
        # User-facing match percentage reflects clear skill overlap weighted lightly by semantic relevance
        if user_skill_keys:
            match_pct = int(round(min(100.0, (0.85 * skill_score + 0.15 * semantic_score) * 100.0)))
            # Keep exact 100% when all required skills match
            if skill_score >= 1.0:
                match_pct = 100
        else:
            match_pct = int(round(semantic_score * 100.0))

        items.append(
            OfferMatchItem(
                offer=_offer_to_schema(entry["offer"]),  # type: ignore[arg-type]
                match_pct=match_pct,
                matched_skills=list(entry["matched"]),  # type: ignore[arg-type]
                missing_skills=list(entry["missing"]),  # type: ignore[arg-type]
                skill_score=round(skill_score, 4),
                semantic_score=round(semantic_score, 4),
                hybrid_score=hybrid_score,
            )
        )

    items.sort(
        key=lambda m: (m.hybrid_score, m.skill_score, len(m.matched_skills), m.semantic_score),
        reverse=True,
    )

    return OfferMatchResponse(
        total_offers=len(rows_with_semantic),
        matches=items[: request.limit],
    )
