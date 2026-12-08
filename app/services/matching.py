"""Hybrid job offer matching: implied-skill overlap, seniority alignment, and pgvector similarity."""

from __future__ import annotations

import math
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import JobOfferModel
from app.schemas.offer import JobOfferOut, OfferMatchItem, OfferMatchRequest, OfferMatchResponse
from app.services.embeddings import EmbeddingProvider, cosine_similarity, get_embedding_provider
from app.services.skills import (
    expand_implied_skills,
    extract_skills_from_text,
    is_noise_keyword,
    skill_key,
    strip_diacritics,
)

RRF_K = 60.0

ROLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "developer",
        "engineer",
        "inzynier",
        "programista",
        "specjalista",
        "specialist",
        "junior",
        "jr",
        "mid",
        "middle",
        "regular",
        "senior",
        "sr",
        "lead",
        "principal",
        "staff",
        "architect",
        "architekt",
        "intern",
        "internship",
        "trainee",
        "staz",
        "stazysta",
        "praktykant",
        "manager",
        "consultant",
        "konsultant",
        "software",
        "expert",
        "ekspert",
        "remote",
        "zdalnie",
        "hybrid",
        "hybrydowo",
        "k/m",
        "m/f",
        "f/m",
        "m/f/d",
        "k/m/x",
        "it",
        "and",
        "or",
        "the",
        "for",
        "with",
        "of",
        "in",
        "do",
        "w",
        "z",
        "na",
        "i",
        "oraz",
    }
)

_SENIOR_RE = re.compile(
    r"\b(?:senior|sr|lead|tech\s+lead|team\s+lead|principal|staff|"
    r"architect|architekt|head\s+of|director|expert|ekspert|starszy|starsza)\b"
)
_JUNIOR_RE = re.compile(
    r"\b(?:junior|jr|intern|internship|staz|stazysta|trainee|entry|entry-level|"
    r"graduate|mlodszy|mlodsza|praktykant|praktyki)\b"
)
_MID_RE = re.compile(r"\b(?:mid|middle|regular|intermediate|medior)\b")

_SENIORITY_LEVELS: dict[str, int] = {"junior": 0, "mid": 1, "senior": 2}


def _normalize_role_phrase(text: str) -> str:
    folded = strip_diacritics(text or "").lower()
    folded = re.sub(r"\bfull[\s-]+stack\b", "fullstack", folded)
    folded = re.sub(r"\bfront[\s-]+end\b", "frontend", folded)
    folded = re.sub(r"\bback[\s-]+end\b", "backend", folded)
    return folded


def _extract_role_tokens(text: str) -> set[str]:
    """Extract domain-meaningful role tokens, filtering generic title/seniority stop-words."""
    normalized = _normalize_role_phrase(text)
    raw_tokens = re.findall(r"[a-z0-9+#]+", normalized)
    return {tok for tok in raw_tokens if len(tok) >= 2 and tok not in ROLE_STOPWORDS}


def _infer_seniority_from_text(text: str) -> str | None:
    """Infer 'junior', 'mid', or 'senior' from a role title, seniority field, or summary."""
    folded = strip_diacritics(text or "").lower()
    if not folded.strip():
        return None
    has_junior = bool(_JUNIOR_RE.search(folded))
    has_mid = bool(_MID_RE.search(folded))
    has_senior = bool(_SENIOR_RE.search(folded))

    # Handle dual-level titles like "Junior / Mid" (open to juniors) or "Mid / Senior"
    if has_junior and not has_senior:
        return "junior"
    if has_mid and has_senior and not has_junior:
        return "mid"
    if has_senior:
        return "senior"
    if has_junior:
        return "junior"
    if has_mid:
        return "mid"
    return None


def _infer_candidate_seniority(role: str, summary: str) -> str | None:
    level = _infer_seniority_from_text(role)
    if level is not None:
        return level
    # Check only the opening sentence of summary, ignoring mentoring/working-with-senior phrases
    snippet = re.sub(
        r"\b(?:mentoring|with|od|pod\s+okiem)\s+senior\w*",
        "",
        strip_diacritics(summary or "")[:140].lower(),
    )
    return _infer_seniority_from_text(snippet)


def _infer_offer_seniority(title: str, seniority_field: str) -> str | None:
    # Title is authoritative (JSON-LD fallback and some boards default seniority_field to "mid")
    level = _infer_seniority_from_text(title)
    if level is not None:
        return level
    return _infer_seniority_from_text(seniority_field)


def _seniority_adjustment(candidate_level: str | None, offer_level: str | None) -> float:
    """Return gentle seniority score adjustment: +0.08 match, 0.0 adjacent, -0.14 mismatch."""
    if candidate_level is None or offer_level is None:
        return 0.0
    diff = abs(_SENIORITY_LEVELS[candidate_level] - _SENIORITY_LEVELS[offer_level])
    if diff == 0:
        return 0.08
    if diff == 1:
        return 0.0
    return -0.14


def _extract_offer_tech_keywords(offer_row: JobOfferModel) -> list[str]:
    """Filter non-tech HR/soft noise tags and enrich sparse keyword lists from title/description."""
    raw_keywords = list(offer_row.keywords or [])
    tech_keywords: list[str] = []
    seen_keys: set[str] = set()

    for kw in raw_keywords:
        if not isinstance(kw, str) or is_noise_keyword(kw):
            continue
        k = skill_key(kw)
        if k and k not in seen_keys:
            seen_keys.add(k)
            tech_keywords.append(kw)

    # Enrich sparse offers (<3 tech tags) from title, and if still empty from description
    if len(tech_keywords) < 3 and offer_row.title:
        for extracted in extract_skills_from_text(offer_row.title):
            k = skill_key(extracted)
            if k and k not in seen_keys and not is_noise_keyword(extracted):
                seen_keys.add(k)
                tech_keywords.append(extracted)

    if not tech_keywords and offer_row.description:
        for extracted in extract_skills_from_text(offer_row.description[:800]):
            k = skill_key(extracted)
            if k and k not in seen_keys and not is_noise_keyword(extracted):
                seen_keys.add(k)
                tech_keywords.append(extracted)

    if not tech_keywords and raw_keywords:
        return raw_keywords

    return tech_keywords


def _compute_skill_score(n_matched: int, n_tech: int) -> float:
    """Blend core requirement hit-rate (up to 5 core skills) with full tech-tag coverage.

    Keeps exact 1.0 when all tech keywords match and avoids overly harsh scores on real
    job-board offers that list 10-16 mixed must-have + nice-to-have tags.
    """
    if n_tech <= 0 or n_matched <= 0:
        return 0.0
    if n_matched >= n_tech:
        return 1.0
    coverage = n_matched / n_tech
    core_hit = min(1.0, n_matched / min(n_tech, 5))
    return 0.55 * core_hit + 0.45 * coverage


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
    """Rank indexed job offers via hybrid implied-skill overlap, seniority, and vector similarity."""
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

    # Build direct & implied user skill maps (implied skills are strictly for offer matching)
    direct_user_keys = {skill_key(s) for s in request.skills if s.strip()}
    expanded_user_keys = expand_implied_skills(request.skills)
    role_tokens = _extract_role_tokens(request.role)
    candidate_seniority = _infer_candidate_seniority(request.role, request.summary)

    scored_entries: list[dict[str, object]] = []
    for offer_row, semantic_sim in rows_with_semantic:
        tech_keywords = _extract_offer_tech_keywords(offer_row)
        direct_matched: list[str] = []
        implied_matched: list[str] = []
        missing: list[str] = []

        for kw in tech_keywords:
            kw_key = skill_key(kw)
            if kw_key in direct_user_keys:
                direct_matched.append(kw)
            elif kw_key in expanded_user_keys:
                implied_matched.append(kw)
            else:
                missing.append(kw)

        matched = direct_matched + implied_matched
        skill_score = _compute_skill_score(len(matched), len(tech_keywords))

        # Domain-specific role-title affinity (whole-token match, stop-words filtered)
        offer_title_tokens = _extract_role_tokens(offer_row.title)
        role_hits = len(role_tokens & offer_title_tokens) if role_tokens else 0
        if direct_user_keys and not matched:
            role_bonus = min(0.02, role_hits * 0.01)
        else:
            role_bonus = min(0.08, role_hits * 0.03)

        offer_seniority = _infer_offer_seniority(offer_row.title, offer_row.seniority)
        seniority_adj = _seniority_adjustment(candidate_seniority, offer_seniority)
        if direct_user_keys and not matched and seniority_adj > 0.0:
            seniority_adj = 0.0

        scored_entries.append(
            {
                "offer": offer_row,
                "matched": matched,
                "direct_count": len(direct_matched),
                "missing": missing,
                "skill_score": skill_score,
                "semantic_score": semantic_sim,
                "role_bonus": role_bonus,
                "seniority_adj": seniority_adj,
            }
        )

    # Reciprocal Rank Fusion (RRF) across lexical skill ranking & semantic vector ranking
    by_skill_rank = sorted(
        range(len(scored_entries)),
        key=lambda i: (
            float(scored_entries[i]["skill_score"]),  # type: ignore[arg-type]
            len(scored_entries[i]["matched"]),  # type: ignore[arg-type]
            int(scored_entries[i]["direct_count"]),  # type: ignore[arg-type]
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

    ranked_pairs: list[tuple[int, OfferMatchItem]] = []
    for idx, entry in enumerate(scored_entries):
        skill_score = float(entry["skill_score"])  # type: ignore[arg-type]
        semantic_score = float(entry["semantic_score"])  # type: ignore[arg-type]
        role_bonus = float(entry["role_bonus"])  # type: ignore[arg-type]
        seniority_adj = float(entry["seniority_adj"])  # type: ignore[arg-type]
        matched_list = list(entry["matched"])  # type: ignore[arg-type]
        direct_count = int(entry["direct_count"])  # type: ignore[arg-type]

        rrf_raw = (1.0 / (RRF_K + skill_rank_pos[idx])) + (1.0 / (RRF_K + semantic_rank_pos[idx]))
        rrf_norm = rrf_raw / max_rrf

        if direct_user_keys:
            if not matched_list:
                # Zero matched skills can never outrank an offer with >= 1 matched tech skill
                raw_zero = 0.25 * semantic_score + role_bonus + min(0.0, seniority_adj)
                hybrid_score = round(max(0.0, min(0.12, raw_zero)), 4)
                match_pct = int(round(hybrid_score * 100.0))
            else:
                raw_score = (
                    0.65 * skill_score
                    + 0.22 * semantic_score
                    + 0.08 * rrf_norm
                    + role_bonus
                    + seniority_adj
                )
                if skill_score >= 1.0 and seniority_adj >= 0.0:
                    hybrid_score = round(max(0.13, min(1.0, raw_score)), 4)
                    match_pct = 100
                else:
                    upper_cap = 0.98 if skill_score < 1.0 else 0.95
                    hybrid_score = round(max(0.13, min(upper_cap, raw_score)), 4)
                    match_pct = int(round(hybrid_score * 100.0))
        else:
            raw_sem = 0.85 * semantic_score + 0.15 * rrf_norm + role_bonus + seniority_adj
            hybrid_score = round(max(0.0, min(1.0, raw_sem)), 4)
            match_pct = int(round(hybrid_score * 100.0))

        item = OfferMatchItem(
            offer=_offer_to_schema(entry["offer"]),  # type: ignore[arg-type]
            match_pct=match_pct,
            matched_skills=matched_list,
            missing_skills=list(entry["missing"]),  # type: ignore[arg-type]
            skill_score=round(skill_score, 4),
            semantic_score=round(semantic_score, 4),
            hybrid_score=hybrid_score,
        )
        ranked_pairs.append((direct_count, item))

    # Sort strictly by displayed match_pct first so percentages are ALWAYS non-increasing
    ranked_pairs.sort(
        key=lambda pair: (
            pair[1].match_pct,
            pair[1].hybrid_score,
            pair[0],
            len(pair[1].matched_skills),
            pair[1].skill_score,
            pair[1].semantic_score,
        ),
        reverse=True,
    )

    return OfferMatchResponse(
        total_offers=len(rows_with_semantic),
        matches=[pair[1] for pair in ranked_pairs[: request.limit]],
    )
