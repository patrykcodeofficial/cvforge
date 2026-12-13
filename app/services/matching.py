"""Hybrid job offer matching: 2-stage PG retrieval (GIN + HNSW), implied skills, and seniority."""

from __future__ import annotations

import logging
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import BigInteger, Float, Text, any_, case, cast, func, literal, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import JobOfferModel
from app.schemas.offer import JobOfferOut, OfferMatchItem, OfferMatchRequest, OfferMatchResponse
from app.services.embeddings import EmbeddingProvider, cosine_similarity, get_embedding_provider
from app.services.skills import (
    SKILL_CATALOG,
    canonical_skill_name,
    expand_implied_skills,
    extract_skills_from_text,
    is_noise_keyword,
    skill_key,
    slugify,
    strip_diacritics,
)

logger = logging.getLogger(__name__)

RRF_K = 60.0
MAX_MATCH_RESULTS = 50
PG_CANDIDATE_POOL_PER_CHANNEL = 250
PG_HNSW_EF_SEARCH = 300
MATCH_CACHE_TTL_SECONDS = 60.0
MATCH_CACHE_MAX_ENTRIES = 64

# Bounded short-TTL LRU cache of lightweight Top-50 results (without descriptions)
# Eliminates 5x repeat PostgreSQL scans during infinite scroll (pages 1..4 take ~20ms!)
_PG_MATCH_CACHE: OrderedDict[tuple[Any, ...], tuple[float, int, list[OfferMatchItem]]] = OrderedDict()


def clear_match_cache() -> None:
    """Clear in-process Top-50 match cache (called after offer sync and in tests)."""
    _PG_MATCH_CACHE.clear()


def _normalize_requested_seniorities(seniorities: list[str] | None) -> frozenset[str] | None:
    """Return normalized seniority filter set, or None when unfiltered (empty or all 3 levels)."""
    if not seniorities:
        return None
    valid = frozenset(s.strip().lower() for s in seniorities if s and s.strip().lower() in _SENIORITY_LEVELS)
    if not valid or len(valid) >= len(_SENIORITY_LEVELS):
        return None
    return valid


def _normalize_excluded_ids(raw_ids: list[int] | None) -> tuple[int, ...]:
    if not raw_ids:
        return ()
    return tuple(sorted({int(oid) for oid in raw_ids if isinstance(oid, int) and oid > 0}))[:500]


def _normalize_excluded_companies(raw_companies: list[str] | None) -> tuple[str, ...]:
    if not raw_companies:
        return ()
    slugs: set[str] = set()
    for raw in raw_companies:
        s = slugify(str(raw or ""), fallback="")
        if len(s) >= 2:
            slugs.add(s)
    return tuple(sorted(slugs))[:250]


def _is_company_excluded(company_name: str, excluded_prefixes: tuple[str, ...]) -> bool:
    if not excluded_prefixes or not company_name:
        return False
    comp_slug = slugify(company_name, fallback="")
    if not comp_slug:
        return False
    for prefix in excluded_prefixes:
        if comp_slug == prefix or (len(prefix) >= 3 and comp_slug.startswith(prefix)):
            return True
    return False


_REMOTE_WORK_MODE_VALUES: tuple[str, ...] = (
    "zdalnie",
    "remote",
    "praca zdalna",
    "100% remote",
    "fully remote",
)


def _is_remote_work_mode(work_mode: str | None) -> bool:
    norm = " ".join((work_mode or "").strip().lower().split())
    return norm in _REMOTE_WORK_MODE_VALUES


def _make_match_cache_key(bind_id: int, request: OfferMatchRequest) -> tuple[Any, ...]:
    norm_skills = tuple(sorted({skill_key(s) for s in request.skills if s.strip()}))
    norm_seniorities = tuple(sorted(_normalize_requested_seniorities(request.seniorities) or ()))
    norm_excl_ids = _normalize_excluded_ids(request.exclude_offer_ids)
    norm_excl_companies = _normalize_excluded_companies(request.exclude_companies)
    return (
        bind_id,
        request.role.strip().lower(),
        norm_skills,
        request.summary.strip().lower()[:600],
        norm_seniorities,
        bool(request.remote_only),
        request.sort_by,
        norm_excl_ids,
        norm_excl_companies,
    )


def _get_cached_pg_match(
    cache_key: tuple[Any, ...],
) -> tuple[int, list[OfferMatchItem]] | None:
    entry = _PG_MATCH_CACHE.get(cache_key)
    if entry is None:
        return None
    expires_at, total_offers, items = entry
    if time.monotonic() >= expires_at:
        _PG_MATCH_CACHE.pop(cache_key, None)
        return None
    _PG_MATCH_CACHE.move_to_end(cache_key)
    return total_offers, [item.model_copy(deep=True) for item in items]


def _set_cached_pg_match(
    cache_key: tuple[Any, ...],
    total_offers: int,
    items: list[OfferMatchItem],
) -> None:
    _PG_MATCH_CACHE[cache_key] = (
        time.monotonic() + MATCH_CACHE_TTL_SECONDS,
        total_offers,
        [item.model_copy(deep=True) for item in items],
    )
    _PG_MATCH_CACHE.move_to_end(cache_key)
    while len(_PG_MATCH_CACHE) > MATCH_CACHE_MAX_ENTRIES:
        _PG_MATCH_CACHE.popitem(last=False)

_LIGHTWEIGHT_OFFER_COLUMNS = (
    JobOfferModel.id,
    JobOfferModel.slug,
    JobOfferModel.title,
    JobOfferModel.company,
    JobOfferModel.city,
    JobOfferModel.work_mode,
    JobOfferModel.salary,
    JobOfferModel.seniority,
    JobOfferModel.language,
    JobOfferModel.keywords,
    JobOfferModel.url,
    JobOfferModel.posted_at,
)

_CANONICAL_KEY_TO_TERMS: dict[str, tuple[str, ...]] = {}
for _entry in SKILL_CATALOG:
    _terms: set[str] = {
        _entry.canonical,
        _entry.canonical.lower(),
        _entry.canonical.upper(),
    }
    for _alias in _entry.aliases:
        _terms.add(_alias)
        _terms.add(_alias.title())
        _terms.add(_alias.upper())
    _CANONICAL_KEY_TO_TERMS[skill_key(_entry.canonical)] = tuple(sorted(_terms))


@dataclass(slots=True)
class _OfferCandidate:
    id: int
    slug: str
    title: str
    company: str
    city: str
    work_mode: str
    salary: str
    seniority: str
    language: str
    keywords: list[str]
    url: str | None
    posted_at: datetime | None = None
    description: str = ""
    apply_url: str | None = None
    source: str | None = None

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

_SENIORITY_DB_VALUES: dict[str, tuple[str, ...]] = {
    "junior": ("junior", "intern", "internship", "trainee", "entry", "entry-level", "graduate", "staz", "staż"),
    "mid": ("mid", "middle", "regular", "intermediate", "medior"),
    "senior": (
        "senior",
        "lead",
        "tech lead",
        "team lead",
        "principal",
        "staff",
        "expert",
        "architect",
        "manager",
        "head",
        "director",
        "c-level",
    ),
}


def _seniority_db_values_for(selected: frozenset[str] | None) -> tuple[str, ...] | None:
    if not selected:
        return None
    values: list[str] = []
    for level in sorted(selected):
        values.extend(_SENIORITY_DB_VALUES.get(level, ()))
    return tuple(values) or None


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


def _extract_offer_tech_keywords(
    offer_row: JobOfferModel | _OfferCandidate,
    *,
    allow_description_fallback: bool = True,
) -> list[str]:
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

    # Always include explicit tech skills named in the job title (e.g. "Python Dev z AI / RAG")
    if offer_row.title:
        for extracted in extract_skills_from_text(offer_row.title):
            k = skill_key(extracted)
            if k and k not in seen_keys and not is_noise_keyword(extracted):
                seen_keys.add(k)
                tech_keywords.append(extracted)

    if allow_description_fallback and not tech_keywords and offer_row.description:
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


def _build_lexical_lookup_terms(raw_skills: list[str], expanded_keys: set[str]) -> list[str]:
    """Build exact string lookup terms for PostgreSQL JSONB `?|` GIN candidate retrieval."""
    terms: set[str] = set()
    for key in expanded_keys:
        terms.update(_CANONICAL_KEY_TO_TERMS.get(key, ()))
        canon = canonical_skill_name(key)
        for variant in (canon, key, key.upper(), key.title()):
            if variant:
                terms.add(variant)
    for raw in raw_skills:
        cleaned = " ".join(raw.strip().split())
        if not cleaned:
            continue
        canon = canonical_skill_name(cleaned)
        for variant in (cleaned, canon, cleaned.lower(), cleaned.upper(), cleaned.title()):
            if variant:
                terms.add(variant)
    return sorted(terms)


def _distance_to_similarity(dist: Any) -> float:
    if dist is None:
        return 0.0
    dist_f = float(dist)
    if not math.isfinite(dist_f):
        return 0.0
    return max(0.0, min(1.0, 1.0 - dist_f))


_SLUG_SOURCE_ID_RE = re.compile(r"^(\d+)-")
_URL_SOURCE_ID_RE = re.compile(r"/praca/(\d+)-")


def _extract_source_id(slug: str | None, url: str | None, fallback_id: int) -> int:
    """Extract monotonic source offer ID from slug/url for accurate chronological fallback."""
    if slug:
        m = _SLUG_SOURCE_ID_RE.match(slug)
        if m:
            return int(m.group(1))
    if url:
        m = _URL_SOURCE_ID_RE.search(url)
        if m:
            return int(m.group(1))
    return int(fallback_id)


def _offer_recency_key(offer: JobOfferModel | _OfferCandidate | JobOfferOut) -> tuple[int, float, int, int]:
    """Return comparable chronological key: real `posted_at` first, then monotonic source_id, then DB id."""
    posted = getattr(offer, "posted_at", None)
    source_id = _extract_source_id(offer.slug, offer.url, offer.id)
    if isinstance(posted, datetime):
        aware = posted if posted.tzinfo is not None else posted.replace(tzinfo=UTC)
        return (1, aware.timestamp(), source_id, int(offer.id))
    return (0, 0.0, source_id, int(offer.id))


def _pg_source_id_expr() -> Any:
    """PostgreSQL SQL expression extracting numeric source ID prefix from slug, falling back to id."""
    return case(
        (
            JobOfferModel.slug.op("~")("^[0-9]+-"),
            cast(func.split_part(JobOfferModel.slug, "-", 1), BigInteger),
        ),
        else_=cast(JobOfferModel.id, BigInteger),
    )


def _row_to_candidate(row: Any) -> tuple[_OfferCandidate, float]:
    """Convert a lightweight Stage-1 SQL row (12 cols + distance, or legacy 11 + distance) to (_OfferCandidate, sim)."""
    if len(row) >= 13:
        posted_at = row[11]
        distance_val = row[12]
    else:
        posted_at = None
        distance_val = row[11]
    candidate = _OfferCandidate(
        id=int(row[0]),
        slug=str(row[1]),
        title=str(row[2]),
        company=str(row[3]),
        city=str(row[4]),
        work_mode=str(row[5]),
        salary=str(row[6]),
        seniority=str(row[7]),
        language=str(row[8]),
        keywords=list(row[9] or []),
        url=str(row[10]) if row[10] is not None else None,
        posted_at=posted_at,
        description="",
    )
    return candidate, _distance_to_similarity(distance_val)


def build_pg_lexical_candidate_stmt(
    skill_terms: list[str],
    query_vec: list[float] | None,
    limit: int = PG_CANDIDATE_POOL_PER_CHANNEL,
    seniority_values: tuple[str, ...] | None = None,
    sort_by: str = "match_newest",
    exclude_offer_ids: tuple[int, ...] | None = None,
    remote_only: bool = False,
) -> Any:
    """Build Stage-1 Channel A (JSONB GIN `?|` ordered by relevance and/or chronological recency)."""
    terms_arr = cast(skill_terms, postgresql.ARRAY(Text))
    gin_filter = JobOfferModel.keywords.op("?|")(terms_arr)
    kw_elem = func.jsonb_array_elements_text(JobOfferModel.keywords).table_valued("value").alias("kw_elem")
    overlap_count = (
        select(func.count())
        .select_from(kw_elem)
        .where(kw_elem.c.value == any_(terms_arr))
        .correlate(JobOfferModel)
        .scalar_subquery()
    )
    src_id = _pg_source_id_expr()
    if query_vec:
        dist_expr = JobOfferModel.embedding.cosine_distance(query_vec)
        stmt = select(*_LIGHTWEIGHT_OFFER_COLUMNS, dist_expr.label("distance")).where(gin_filter)
        if seniority_values:
            stmt = stmt.where(func.lower(JobOfferModel.seniority).in_(seniority_values))
        if remote_only:
            stmt = stmt.where(func.lower(JobOfferModel.work_mode).in_(_REMOTE_WORK_MODE_VALUES))
        if exclude_offer_ids:
            stmt = stmt.where(JobOfferModel.id.notin_(exclude_offer_ids))
        if sort_by == "newest":
            return stmt.order_by(
                JobOfferModel.posted_at.desc().nulls_last(),
                src_id.desc(),
                overlap_count.desc(),
                dist_expr.asc(),
            ).limit(limit)
        if sort_by == "oldest":
            return stmt.order_by(
                JobOfferModel.posted_at.asc().nulls_first(),
                src_id.asc(),
                overlap_count.desc(),
                dist_expr.asc(),
            ).limit(limit)
        if sort_by == "match_newest":
            return stmt.order_by(
                overlap_count.desc(),
                JobOfferModel.posted_at.desc().nulls_last(),
                src_id.desc(),
                dist_expr.asc(),
            ).limit(limit)
        return stmt.order_by(overlap_count.desc(), dist_expr.asc(), JobOfferModel.id.desc()).limit(limit)

    stmt = select(*_LIGHTWEIGHT_OFFER_COLUMNS, literal(None, type_=Float).label("distance")).where(gin_filter)
    if seniority_values:
        stmt = stmt.where(func.lower(JobOfferModel.seniority).in_(seniority_values))
    if remote_only:
        stmt = stmt.where(func.lower(JobOfferModel.work_mode).in_(_REMOTE_WORK_MODE_VALUES))
    if exclude_offer_ids:
        stmt = stmt.where(JobOfferModel.id.notin_(exclude_offer_ids))
    if sort_by == "newest":
        return stmt.order_by(
            JobOfferModel.posted_at.desc().nulls_last(),
            src_id.desc(),
            overlap_count.desc(),
        ).limit(limit)
    if sort_by == "oldest":
        return stmt.order_by(
            JobOfferModel.posted_at.asc().nulls_first(),
            src_id.asc(),
            overlap_count.desc(),
        ).limit(limit)
    if sort_by == "match_newest":
        return stmt.order_by(
            overlap_count.desc(),
            JobOfferModel.posted_at.desc().nulls_last(),
            src_id.desc(),
        ).limit(limit)
    return stmt.order_by(overlap_count.desc(), JobOfferModel.id.desc()).limit(limit)


def build_pg_vector_candidate_stmt(
    query_vec: list[float],
    limit: int = PG_CANDIDATE_POOL_PER_CHANNEL,
    seniority_values: tuple[str, ...] | None = None,
    exclude_offer_ids: tuple[int, ...] | None = None,
    remote_only: bool = False,
) -> Any:
    """Build Stage-1 Channel B (pgvector HNSW `<=>` vector candidate query without description)."""
    dist_expr = JobOfferModel.embedding.cosine_distance(query_vec)
    stmt = select(*_LIGHTWEIGHT_OFFER_COLUMNS, dist_expr.label("distance")).where(
        JobOfferModel.embedding.is_not(None)
    )
    if seniority_values:
        stmt = stmt.where(func.lower(JobOfferModel.seniority).in_(seniority_values))
    if remote_only:
        stmt = stmt.where(func.lower(JobOfferModel.work_mode).in_(_REMOTE_WORK_MODE_VALUES))
    if exclude_offer_ids:
        stmt = stmt.where(JobOfferModel.id.notin_(exclude_offer_ids))
    return stmt.order_by(dist_expr).limit(limit)


def build_pg_fallback_candidate_stmt(
    limit: int = PG_CANDIDATE_POOL_PER_CHANNEL,
    seniority_values: tuple[str, ...] | None = None,
    sort_by: str = "match_newest",
    exclude_offer_ids: tuple[int, ...] | None = None,
    remote_only: bool = False,
) -> Any:
    """Build Stage-1 fallback query when neither skills nor query text are provided."""
    stmt = select(*_LIGHTWEIGHT_OFFER_COLUMNS, literal(None, type_=Float).label("distance"))
    if seniority_values:
        stmt = stmt.where(func.lower(JobOfferModel.seniority).in_(seniority_values))
    if remote_only:
        stmt = stmt.where(func.lower(JobOfferModel.work_mode).in_(_REMOTE_WORK_MODE_VALUES))
    if exclude_offer_ids:
        stmt = stmt.where(JobOfferModel.id.notin_(exclude_offer_ids))
    if sort_by == "oldest":
        return stmt.order_by(
            JobOfferModel.posted_at.asc().nulls_first(),
            _pg_source_id_expr().asc(),
            JobOfferModel.id.asc(),
        ).limit(limit)
    return stmt.order_by(JobOfferModel.id.desc()).limit(limit)


def _offer_to_schema(model: JobOfferModel | _OfferCandidate) -> JobOfferOut:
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
        apply_url=getattr(model, "apply_url", None),
        source=getattr(model, "source", None),
        posted_at=getattr(model, "posted_at", None),
    )


async def match_job_offers(
    session: AsyncSession,
    request: OfferMatchRequest,
    embedder: EmbeddingProvider | None = None,
) -> OfferMatchResponse:
    """Rank indexed job offers via 2-stage PG retrieval (GIN + HNSW) or SQLite hybrid scoring."""
    provider = embedder or get_embedding_provider()
    query_text = _build_query_text(request)
    query_vec = await provider.embed(query_text) if query_text else []

    dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"
    effective_limit = min(request.limit, max(0, MAX_MATCH_RESULTS - request.offset))

    # Fast path: serve paginated scroll pages (offset > 0 or repeat query) from 60s Top-50 cache
    cache_key: tuple[Any, ...] | None = None
    if dialect_name == "postgresql":
        cache_key = _make_match_cache_key(id(session.bind), request)
        cached = _get_cached_pg_match(cache_key)
        if cached is not None:
            cached_total_offers, cached_top_items = cached
            if cached_total_offers == 0 or effective_limit <= 0:
                return OfferMatchResponse(
                    total_offers=cached_total_offers,
                    offset=request.offset,
                    limit=request.limit,
                    max_results=MAX_MATCH_RESULTS,
                    has_more=False,
                    matches=[],
                )
            capped_total = min(MAX_MATCH_RESULTS, len(cached_top_items))
            page_items = cached_top_items[request.offset : request.offset + effective_limit]
            has_more = (request.offset + len(page_items)) < capped_total
            if page_items:
                page_ids = [item.offer.id for item in page_items]
                desc_stmt = select(
                    JobOfferModel.id,
                    JobOfferModel.description,
                    JobOfferModel.apply_url,
                    JobOfferModel.source,
                    JobOfferModel.posted_at,
                ).where(JobOfferModel.id.in_(page_ids))
                desc_rows = (await session.execute(desc_stmt)).all()
                meta_by_id = {
                    int(row[0]): (
                        str(row[1] or ""),
                        row[2] if len(row) > 2 else None,
                        row[3] if len(row) > 3 else None,
                        row[4] if len(row) > 4 else None,
                    )
                    for row in desc_rows
                }
                for item in page_items:
                    if item.offer.id in meta_by_id:
                        desc, apply_url, source, posted_at = meta_by_id[item.offer.id]
                        item.offer.description = desc
                        item.offer.apply_url = apply_url
                        item.offer.source = source
                        if posted_at is not None:
                            item.offer.posted_at = posted_at
            return OfferMatchResponse(
                total_offers=cached_total_offers,
                offset=request.offset,
                limit=request.limit,
                max_results=MAX_MATCH_RESULTS,
                has_more=has_more,
                matches=page_items,
            )

    # Build direct & implied user skill maps (implied skills are strictly for offer matching)
    direct_user_keys = {skill_key(s) for s in request.skills if s.strip()}
    expanded_user_keys = expand_implied_skills(request.skills)
    role_tokens = _extract_role_tokens(request.role)
    candidate_seniority = _infer_candidate_seniority(request.role, request.summary)
    selected_seniorities = _normalize_requested_seniorities(request.seniorities)
    seniority_db_values = _seniority_db_values_for(selected_seniorities)
    remote_only = bool(request.remote_only)
    excluded_ids = _normalize_excluded_ids(request.exclude_offer_ids)
    excluded_id_set = set(excluded_ids)
    excluded_companies = _normalize_excluded_companies(request.exclude_companies)
    pg_pool_limit = (
        max(PG_CANDIDATE_POOL_PER_CHANNEL, 350)
        if excluded_companies
        else PG_CANDIDATE_POOL_PER_CHANNEL
    )

    rows_with_semantic: list[tuple[JobOfferModel | _OfferCandidate, float]] = []
    has_nonzero_query = bool(query_vec) and any(v != 0.0 for v in query_vec)
    total_offers = 0

    if dialect_name == "postgresql":
        count_stmt = select(func.count()).select_from(JobOfferModel)
        if seniority_db_values:
            count_stmt = count_stmt.where(func.lower(JobOfferModel.seniority).in_(seniority_db_values))
        if remote_only:
            count_stmt = count_stmt.where(func.lower(JobOfferModel.work_mode).in_(_REMOTE_WORK_MODE_VALUES))
        if excluded_ids:
            count_stmt = count_stmt.where(JobOfferModel.id.notin_(excluded_ids))
        total_offers = int((await session.scalar(count_stmt)) or 0)
        if total_offers == 0 or effective_limit <= 0:
            return OfferMatchResponse(
                total_offers=total_offers,
                offset=request.offset,
                limit=request.limit,
                max_results=MAX_MATCH_RESULTS,
                has_more=False,
                matches=[],
            )

        # Raise pgvector HNSW ef_search from default 40 -> 300 so Channel B returns full pool
        if has_nonzero_query and hasattr(session, "begin_nested"):
            try:
                async with session.begin_nested():
                    await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(PG_HNSW_EF_SEARCH)}"))
            except Exception as exc:  # pragma: no cover - defensive guard for non-HNSW PG setups
                logger.debug("Could not set hnsw.ef_search: %s", exc)

        # Stage 1: Lightweight bounded candidate retrieval (never pulls all rows or descriptions)
        candidates_by_id: dict[int, tuple[_OfferCandidate, float]] = {}

        def _merge_rows(raw_rows: list[Any]) -> None:
            for row in raw_rows:
                cand, sim = _row_to_candidate(row)
                existing = candidates_by_id.get(cand.id)
                if existing is None or sim > existing[1]:
                    candidates_by_id[cand.id] = (cand, sim)

        # Query direct user skills first so broad implied skills (SQL/JS/HTML) don't crowd out
        # exact niche matches or scan >50% of the table; expand if direct pool is sparse (<60 rows)
        direct_terms = (
            _build_lexical_lookup_terms(request.skills, direct_user_keys)
            if direct_user_keys
            else []
        )
        if direct_terms:
            stmt_lex = build_pg_lexical_candidate_stmt(
                skill_terms=direct_terms,
                query_vec=query_vec if has_nonzero_query else None,
                limit=pg_pool_limit,
                seniority_values=seniority_db_values,
                sort_by=request.sort_by,
                exclude_offer_ids=excluded_ids or None,
                remote_only=remote_only,
            )
            _merge_rows(list((await session.execute(stmt_lex)).all()))

            if len(candidates_by_id) < 60 and expanded_user_keys > direct_user_keys:
                expanded_terms = _build_lexical_lookup_terms(request.skills, expanded_user_keys)
                stmt_lex_exp = build_pg_lexical_candidate_stmt(
                    skill_terms=expanded_terms,
                    query_vec=query_vec if has_nonzero_query else None,
                    limit=pg_pool_limit,
                    seniority_values=seniority_db_values,
                    sort_by=request.sort_by,
                    exclude_offer_ids=excluded_ids or None,
                    remote_only=remote_only,
                )
                _merge_rows(list((await session.execute(stmt_lex_exp)).all()))

        if has_nonzero_query:
            stmt_vec = build_pg_vector_candidate_stmt(
                query_vec=query_vec,
                limit=pg_pool_limit,
                seniority_values=seniority_db_values,
                exclude_offer_ids=excluded_ids or None,
                remote_only=remote_only,
            )
            _merge_rows(list((await session.execute(stmt_vec)).all()))

        if not direct_terms and not has_nonzero_query:
            stmt_fb = build_pg_fallback_candidate_stmt(
                limit=pg_pool_limit,
                seniority_values=seniority_db_values,
                sort_by=request.sort_by,
                exclude_offer_ids=excluded_ids or None,
                remote_only=remote_only,
            )
            _merge_rows(list((await session.execute(stmt_fb)).all()))

        rows_with_semantic = list(candidates_by_id.values())
    else:
        offers = list((await session.scalars(select(JobOfferModel))).all())
        if selected_seniorities:
            offers = [
                offer_row
                for offer_row in offers
                if _infer_offer_seniority(offer_row.title, offer_row.seniority) in selected_seniorities
            ]
        if remote_only:
            offers = [offer_row for offer_row in offers if _is_remote_work_mode(offer_row.work_mode)]
        if excluded_id_set:
            offers = [offer_row for offer_row in offers if offer_row.id not in excluded_id_set]
        if excluded_companies:
            offers = [
                offer_row
                for offer_row in offers
                if not _is_company_excluded(offer_row.company, excluded_companies)
            ]
        total_offers = len(offers)
        if total_offers == 0 or effective_limit <= 0:
            return OfferMatchResponse(
                total_offers=total_offers,
                offset=request.offset,
                limit=request.limit,
                max_results=MAX_MATCH_RESULTS,
                has_more=False,
                matches=[],
            )
        for offer_row in offers:
            emb = offer_row.embedding or []
            sim = cosine_similarity(query_vec, emb) if (query_vec and emb) else 0.0
            rows_with_semantic.append((offer_row, sim))

    if dialect_name == "postgresql":
        if selected_seniorities:
            rows_with_semantic = [
                (offer_row, sim)
                for offer_row, sim in rows_with_semantic
                if _infer_offer_seniority(offer_row.title, offer_row.seniority) in selected_seniorities
            ]
        if remote_only:
            rows_with_semantic = [
                (offer_row, sim)
                for offer_row, sim in rows_with_semantic
                if _is_remote_work_mode(offer_row.work_mode)
            ]
        if excluded_id_set:
            rows_with_semantic = [
                (offer_row, sim)
                for offer_row, sim in rows_with_semantic
                if offer_row.id not in excluded_id_set
            ]
        if excluded_companies:
            rows_with_semantic = [
                (offer_row, sim)
                for offer_row, sim in rows_with_semantic
                if not _is_company_excluded(offer_row.company, excluded_companies)
            ]

    if not rows_with_semantic:
        return OfferMatchResponse(
            total_offers=total_offers,
            offset=request.offset,
            limit=request.limit,
            max_results=MAX_MATCH_RESULTS,
            has_more=False,
            matches=[],
        )

    # Stage 2: Python reranking over the bounded candidate pool
    allow_desc_fallback = dialect_name != "postgresql"
    scored_entries: list[dict[str, object]] = []
    for offer_row, semantic_sim in rows_with_semantic:
        tech_keywords = _extract_offer_tech_keywords(
            offer_row,
            allow_description_fallback=allow_desc_fallback,
        )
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
                if skill_score >= 1.0 and len(matched_list) >= 2 and seniority_adj >= 0.0:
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

    # Sort according to requested sort_by mode
    if request.sort_by == "newest":
        ranked_pairs.sort(
            key=lambda pair: (
                1 if (not direct_user_keys or len(pair[1].matched_skills) > 0) else 0,
                _offer_recency_key(pair[1].offer),
                pair[1].match_pct,
                pair[1].hybrid_score,
                pair[0],
            ),
            reverse=True,
        )
    elif request.sort_by == "oldest":
        ranked_pairs.sort(
            key=lambda pair: (
                0 if (not direct_user_keys or len(pair[1].matched_skills) > 0) else 1,
                _offer_recency_key(pair[1].offer),
                -pair[1].match_pct,
                -pair[1].hybrid_score,
                -pair[0],
            ),
        )
    elif request.sort_by == "match":
        ranked_pairs.sort(
            key=lambda pair: (
                pair[1].match_pct,
                pair[1].hybrid_score,
                pair[0],
                len(pair[1].matched_skills),
                pair[1].skill_score,
                pair[1].semantic_score,
                _offer_recency_key(pair[1].offer),
            ),
            reverse=True,
        )
    else:
        # Default "match_newest": highest match_pct first, newest published first on ties
        ranked_pairs.sort(
            key=lambda pair: (
                pair[1].match_pct,
                _offer_recency_key(pair[1].offer),
                pair[1].hybrid_score,
                pair[0],
                len(pair[1].matched_skills),
                pair[1].skill_score,
                pair[1].semantic_score,
            ),
            reverse=True,
        )

    capped_total = min(MAX_MATCH_RESULTS, len(ranked_pairs))
    top_items = [pair[1] for pair in ranked_pairs[:capped_total]]
    if dialect_name == "postgresql" and cache_key is not None:
        _set_cached_pg_match(cache_key, total_offers, top_items)

    page_items = [
        item.model_copy(deep=True)
        for item in top_items[request.offset : request.offset + effective_limit]
    ]
    has_more = (request.offset + len(page_items)) < capped_total

    # Stage 2b (PostgreSQL): Hydrate full descriptions + apply/source metadata ONLY for <=10 page items
    if dialect_name == "postgresql" and page_items:
        page_ids = [item.offer.id for item in page_items]
        desc_stmt = select(
            JobOfferModel.id,
            JobOfferModel.description,
            JobOfferModel.apply_url,
            JobOfferModel.source,
            JobOfferModel.posted_at,
        ).where(JobOfferModel.id.in_(page_ids))
        desc_rows = (await session.execute(desc_stmt)).all()
        meta_by_id = {
            int(row[0]): (
                str(row[1] or ""),
                row[2] if len(row) > 2 else None,
                row[3] if len(row) > 3 else None,
                row[4] if len(row) > 4 else None,
            )
            for row in desc_rows
        }
        for item in page_items:
            if item.offer.id in meta_by_id:
                desc, apply_url, source, posted_at = meta_by_id[item.offer.id]
                item.offer.description = desc
                item.offer.apply_url = apply_url
                item.offer.source = source
                if posted_at is not None:
                    item.offer.posted_at = posted_at

    return OfferMatchResponse(
        total_offers=total_offers,
        offset=request.offset,
        limit=request.limit,
        max_results=MAX_MATCH_RESULTS,
        has_more=has_more,
        matches=page_items,
    )
