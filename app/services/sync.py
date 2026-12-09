"""Polite, bounded offer sync from czyjesteldorado.pl (Next.js flight data + JSON-LD fallback)."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import JobOfferModel
from app.db.seed import SEED_SLUGS
from app.services.embeddings import EmbeddingProvider, LocalHashEmbeddingProvider
from app.services.skills import (
    canonical_skill_name,
    detect_language,
    extract_skills_from_text,
    is_noise_keyword,
)

DEFAULT_SITEMAP_URL = "https://czyjesteldorado.pl/sitemap.xml"
USER_AGENT = "cvforge-sync/0.1 (+https://github.com/patrykcodeofficial/cvforge)"

_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>")
_URL_BLOCK_RE = re.compile(r"<url>([\s\S]*?)</url>")
_LASTMOD_RE = re.compile(r"<lastmod>\s*([^<\s]+)\s*</lastmod>")
_JOBS_SITEMAP_PATH_RE = re.compile(r"/sitemap/jobs/\d+\.xml$")
_OFFER_ID_RE = re.compile(r"/praca/(\d+)-([^/]+)$")

_FLIGHT_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
_JOB_MARKER = '"job":{"id":'
_TEXT_REF_RE = re.compile(r"^\$([0-9a-f]+)$")
_JSON_LD_RE = re.compile(r'<script[^>]+type="application/ld\+json"[^>]*>([\s\S]*?)</script>')

_DESCRIPTION_SECTIONS: tuple[tuple[str, str | None], ...] = (
    ("summary", None),
    ("about", "About"),
    ("responsibilities", "Responsibilities"),
    ("requirements", "Requirements"),
    ("benefits", "Benefits"),
    ("other", "Other"),
)


@dataclass(frozen=True)
class SitemapEntry:
    id: int
    url: str
    slug: str
    lastmod: str | None = None


@dataclass(frozen=True)
class ParsedSyncedOffer:
    source_id: int
    slug: str
    url: str
    title: str
    company: str
    city: str
    work_mode: str
    salary: str
    seniority: str
    language: str
    keywords: list[str]
    description: str
    apply_url: str | None = None
    source: str | None = None
    posted_at: datetime | None = None
    is_expired: bool = False


class SyncResult(BaseModel):
    scanned_sitemap_entries: int
    skipped_existing: int
    fetched: int
    upserted: int
    expired_skipped: int
    errors: int
    total_offers_in_db: int


def parse_sitemap_index(xml: str) -> list[str]:
    """Return job sitemap URLs (/sitemap/jobs/N.xml) from the sitemap index."""
    return [
        loc
        for loc in _LOC_RE.findall(xml or "")
        if _JOBS_SITEMAP_PATH_RE.search(loc)
    ]


def parse_jobs_sitemap(xml: str) -> list[SitemapEntry]:
    """Parse offer entries from a job sitemap XML. Skips non-offer URLs."""
    entries: list[SitemapEntry] = []
    for block in _URL_BLOCK_RE.findall(xml or ""):
        loc_m = _LOC_RE.search(block)
        if not loc_m:
            continue
        url = loc_m.group(1).strip()
        path = urlsplit(url).path
        id_m = _OFFER_ID_RE.search(path)
        if not id_m:
            continue
        offer_id = int(id_m.group(1))
        raw_slug = f"{offer_id}-{id_m.group(2)}"[:120]
        lastmod_m = _LASTMOD_RE.search(block)
        lastmod = lastmod_m.group(1).strip() if lastmod_m else None
        entries.append(SitemapEntry(id=offer_id, url=url, slug=raw_slug, lastmod=lastmod))
    return entries


def extract_flight_payload(html: str) -> str:
    """Decode and join Next.js flight chunks (`self.__next_f.push([1,"..."])`)."""
    parts: list[str] = []
    for match in _FLIGHT_CHUNK_RE.finditer(html or ""):
        try:
            parts.append(json.loads(match.group(1)))
        except json.JSONDecodeError:
            continue
    return "".join(parts)


def _slice_balanced_object(text: str, start: int) -> str | None:
    if start < 0 or start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _flight_text_row(payload: str, row_id: str) -> str | None:
    """Extract `<row_id>:T<hex_utf8_bytes>,<text>` from Next.js flight payload."""
    header = re.search(rf"(?:^|\n){re.escape(row_id)}:T([0-9a-f]+),", payload)
    if not header:
        return None
    byte_length = int(header.group(1), 16)
    start = header.end()
    end = start
    bytes_read = 0
    n = len(payload)
    while bytes_read < byte_length and end < n:
        bytes_read += len(payload[end].encode("utf-8"))
        end += 1
    return payload[start:end]


def _resolve_flight_string(payload: str, value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if not value.startswith("$"):
        return value
    if value.startswith("$$"):
        return value[1:]
    ref_m = _TEXT_REF_RE.match(value)
    if not ref_m:
        return None
    return _flight_text_row(payload, ref_m.group(1))


def extract_page_job(html: str) -> dict[str, Any] | None:
    """Extract embedded Next.js `"job":{...}` dict with resolved description sections."""
    payload = extract_flight_payload(html)
    marker_idx = payload.find(_JOB_MARKER)
    if marker_idx == -1:
        return None
    brace_idx = payload.find("{", marker_idx)
    obj_text = _slice_balanced_object(payload, brace_idx)
    if not obj_text:
        return None
    try:
        raw = json.loads(obj_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), int):
        return None

    desc = raw.get("description")
    if isinstance(desc, dict):
        resolved_desc: dict[str, str | None] = {}
        for key, _ in _DESCRIPTION_SECTIONS:
            resolved_desc[key] = _resolve_flight_string(payload, desc.get(key))
        raw["description"] = resolved_desc
    return raw


def extract_json_ld_job_posting(html: str) -> dict[str, Any] | None:
    """Fallback parser for `<script type="application/ld+json">` JobPosting."""
    for match in _JSON_LD_RE.finditer(html or ""):
        try:
            raw = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict) and raw.get("@type") == "JobPosting" and raw.get("title"):
            return raw
    return None


def _format_work_mode(work_modes: list[str]) -> str:
    lowered = {m.lower() for m in work_modes if isinstance(m, str)}
    if "remote" in lowered:
        return "Zdalnie"
    if "hybrid" in lowered:
        return "Hybryda"
    if lowered & {"office", "onsite", "on_site", "stationary"}:
        return "Stacjonarnie"
    return "Zdalnie" if not lowered else work_modes[0]


def _format_salary_amount(amount: float | int) -> str:
    return f"{int(round(amount)):,}".replace(",", " ")


def _format_salaries(salaries: list[dict[str, Any]]) -> str:
    for item in salaries:
        if not isinstance(item, dict):
            continue
        s_min = item.get("min")
        s_max = item.get("max")
        if s_min is None and s_max is None:
            continue
        currency = str(item.get("currency") or "PLN").upper()
        period = str(item.get("period") or "").lower()
        suffix = "/h" if period == "hour" else ("/d" if period == "day" else "")
        if s_min is not None and s_max is not None:
            return f"{_format_salary_amount(s_min)} – {_format_salary_amount(s_max)} {currency}{suffix}"
        bound = s_min if s_min is not None else s_max
        return f"od {_format_salary_amount(bound)} {currency}{suffix}"
    return "Widełki niepodane"


def _join_description(desc: dict[str, str | None] | None) -> str:
    if not isinstance(desc, dict):
        return ""
    parts: list[str] = []
    for key, heading in _DESCRIPTION_SECTIONS:
        text = (desc.get(key) or "").strip()
        if not text:
            continue
        parts.append(f"## {heading}\n{text}" if heading else text)
    return "\n\n".join(parts)


def _normalize_keywords(raw_keywords: list[str], fallback_text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for kw in raw_keywords:
        if not isinstance(kw, str) or not kw.strip() or is_noise_keyword(kw):
            continue
        canon = canonical_skill_name(kw)
        key = canon.lower()
        if key and key not in seen:
            seen.add(key)
            out.append(canon)
    if not out and fallback_text:
        out = extract_skills_from_text(fallback_text)
    return out[:16]


def extract_apply_url_from_job(job: dict[str, Any], base_url: str = "https://czyjesteldorado.pl") -> str | None:
    """Resolve the direct portal redirect URL from a Next.js `job` payload."""
    raw_url = job.get("url")
    if isinstance(raw_url, str) and raw_url.strip():
        cleaned = raw_url.strip()
        if any(ord(ch) < 32 for ch in cleaned):
            return None
        if cleaned.startswith("/redirect/"):
            return f"{base_url.rstrip('/')}{cleaned}"[:300]
        if cleaned.startswith(("https://", "http://")):
            return cleaned[:300]
    uid = job.get("uid")
    if isinstance(uid, str) and uid.strip() and re.match(r"^[A-Za-z0-9_-]{6,64}$", uid.strip()):
        return f"{base_url.rstrip('/')}/redirect/{uid.strip()}"[:300]
    return None


async def resolve_offer_apply_url(
    offer_url: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[str | None, str | None]:
    """Fetch a single czyjesteldorado.pl offer page safely and extract (apply_url, source)."""
    parsed_url = urlsplit(offer_url or "")
    host = (parsed_url.hostname or "").lower()
    if parsed_url.scheme not in ("http", "https") or host != "czyjesteldorado.pl":
        return None, None

    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=httpx.Timeout(8.0, connect=4.0),
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"},
    )
    try:
        html = await _fetch_text(http, offer_url, allowed_host="czyjesteldorado.pl")
        job = extract_page_job(html)
        if not job:
            return None, None
        apply_url = extract_apply_url_from_job(job)
        raw_source = job.get("source")
        source = str(raw_source).strip()[:120] if isinstance(raw_source, str) and raw_source.strip() else None
        return apply_url, source
    except Exception:
        return None, None
    finally:
        if owns_client:
            await http.aclose()


async def hydrate_missing_offer_dates(
    offers: list[Any],
    db_manager: Any,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 2.5,
    max_items: int = 10,
) -> int:
    """Lazily fetch and cache real `posted_at` (plus apply_url/source) for displayed eldorado offers.

    Runs concurrently within a strict bounded time budget so slow upstream pages never block UI,
    keeps any partial results that complete in time, and persists them permanently to DB.
    """
    targets = [
        offer
        for offer in offers
        if getattr(offer, "posted_at", None) is None
        and isinstance(getattr(offer, "url", None), str)
        and str(offer.url).startswith("https://czyjesteldorado.pl/praca/")
    ][:max_items]
    if not targets:
        return 0

    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=httpx.Timeout(min(timeout_seconds, 2.4), connect=1.5),
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=6),
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"},
    )
    sem = asyncio.Semaphore(6)

    async def _fetch_meta(offer: Any) -> tuple[Any, datetime | None, str | None, str | None]:
        async with sem:
            try:
                html = await _fetch_text(http, str(offer.url), allowed_host="czyjesteldorado.pl")
            except Exception:
                return (offer, None, None, None)
            job = extract_page_job(html)
            if job is not None:
                posted = _parse_posted_at_value(job.get("postedAt"))
                apply_url = extract_apply_url_from_job(job)
                raw_source = job.get("source")
                source = (
                    str(raw_source).strip()[:120]
                    if isinstance(raw_source, str) and raw_source.strip()
                    else None
                )
                return (offer, posted, apply_url, source)
            ld = extract_json_ld_job_posting(html)
            if ld is not None:
                return (offer, _parse_posted_at_value(ld.get("datePosted")), None, None)
            return (offer, None, None, None)

    resolved: list[tuple[Any, datetime | None, str | None, str | None]] = []
    try:
        tasks = [asyncio.create_task(_fetch_meta(offer)) for offer in targets]
        done, pending = await asyncio.wait(tasks, timeout=timeout_seconds)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            try:
                item = task.result()
            except Exception:
                continue
            if item[1] is not None or item[2] or item[3]:
                resolved.append(item)
    finally:
        if owns_client:
            await http.aclose()

    if not resolved:
        return 0

    # Update in-memory response objects immediately
    updates_by_id: dict[int, tuple[datetime | None, str | None, str | None]] = {}
    for offer, posted, apply_url, source in resolved:
        if posted is not None:
            offer.posted_at = posted
        if apply_url and not getattr(offer, "apply_url", None):
            offer.apply_url = apply_url
        if source and not getattr(offer, "source", None):
            offer.source = source
        updates_by_id[int(offer.id)] = (posted, apply_url, source)

    # Persist permanently to DB in one short-lived session (never fail the match response on DB error)
    try:
        async with db_manager.session_factory() as update_session:
            rows = (
                await update_session.scalars(
                    select(JobOfferModel).where(JobOfferModel.id.in_(list(updates_by_id.keys())))
                )
            ).all()
            changed = 0
            for row in rows:
                posted, apply_url, source = updates_by_id[int(row.id)]
                if posted is not None and row.posted_at is None:
                    row.posted_at = posted
                    changed += 1
                if apply_url and not row.apply_url:
                    row.apply_url = apply_url[:300]
                if source and not row.source:
                    row.source = source[:120]
            if changed > 0 or rows:
                await update_session.commit()
    except Exception:
        pass

    return len(updates_by_id)


def _parse_posted_at_value(raw: Any) -> datetime | None:
    """Safely parse Unix timestamp (s or ms) or ISO-8601 string into UTC datetime."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        ts = float(raw)
        if ts > 1e12:
            ts /= 1000.0
        if 1_000_000_000 <= ts <= 4_102_444_800:
            try:
                return datetime.fromtimestamp(ts, tz=UTC)
            except (OverflowError, OSError, ValueError):
                return None
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        if cleaned.isdigit():
            return _parse_posted_at_value(int(cleaned))
        try:
            dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def parse_offer_page(html: str, entry: SitemapEntry) -> ParsedSyncedOffer:
    """Parse an eldorado offer HTML page (Next.js flight data first, JSON-LD fallback)."""
    job = extract_page_job(html)
    if job is not None:
        if int(job["id"]) != entry.id:
            raise ValueError(f"Offer page id {job['id']} != sitemap id {entry.id}")
        company_obj = job.get("company")
        company_name = (
            str(company_obj.get("name", "")).strip()
            if isinstance(company_obj, dict)
            else ""
        ) or "Unknown Company"
        title = str(job.get("title") or "").strip() or entry.slug
        cities = [c for c in (job.get("cities") or []) if isinstance(c, str) and c.strip()]
        city = cities[0] if cities else "Polska"
        work_mode = _format_work_mode(list(job.get("workModes") or []))
        salary = _format_salaries(list(job.get("salary") or []))
        seniority = str(job.get("seniority") or "mid").lower()
        description = _join_description(job.get("description"))
        if not description:
            description = f"{title} — {company_name} ({city}, {work_mode})."
        keywords = _normalize_keywords(list(job.get("keywords") or []), f"{title}\n{description}")
        language = detect_language(f"{title}\n{description}")
        apply_url = extract_apply_url_from_job(job)
        raw_source = job.get("source")
        source = (
            str(raw_source).strip()[:120]
            if isinstance(raw_source, str) and raw_source.strip()
            else None
        )
        posted_at = _parse_posted_at_value(job.get("postedAt"))

        return ParsedSyncedOffer(
            source_id=entry.id,
            slug=entry.slug[:120],
            url=entry.url[:300],
            title=title[:200],
            company=company_name[:140],
            city=city[:100],
            work_mode=work_mode[:60],
            salary=salary[:100],
            seniority=seniority[:40],
            language=language,
            keywords=keywords,
            description=description,
            apply_url=apply_url,
            source=source,
            posted_at=posted_at,
            is_expired=bool(job.get("isExpired", False)),
        )

    ld = extract_json_ld_job_posting(html)
    if ld is not None:
        org = ld.get("hiringOrganization")
        company_name = (
            str(org.get("name", "")).strip() if isinstance(org, dict) else ""
        ) or "Unknown Company"
        title = str(ld.get("title") or "").strip() or entry.slug
        city = "Polska"
        locations = ld.get("jobLocation")
        if isinstance(locations, list):
            for loc in locations:
                if isinstance(loc, dict):
                    addr = loc.get("address")
                    if isinstance(addr, dict) and addr.get("addressLocality"):
                        city = str(addr["addressLocality"]).strip()
                        break
        base_salary = ld.get("baseSalary")
        salary_list: list[dict[str, Any]] = []
        if isinstance(base_salary, dict) and isinstance(base_salary.get("value"), dict):
            val = base_salary["value"]
            salary_list.append(
                {
                    "currency": base_salary.get("currency"),
                    "min": val.get("minValue"),
                    "max": val.get("maxValue"),
                }
            )
        salary = _format_salaries(salary_list)
        description = str(ld.get("description") or "").strip() or f"{title} — {company_name}."
        keywords = _normalize_keywords([], f"{title}\n{description}")
        language = detect_language(f"{title}\n{description}")

        return ParsedSyncedOffer(
            source_id=entry.id,
            slug=entry.slug[:120],
            url=entry.url[:300],
            title=title[:200],
            company=company_name[:140],
            city=city[:100],
            work_mode="Zdalnie",
            salary=salary[:100],
            seniority="mid",
            language=language,
            keywords=keywords,
            description=description,
            posted_at=_parse_posted_at_value(ld.get("datePosted")),
            is_expired=False,
        )

    raise ValueError(f"No Next.js or JSON-LD offer data found on {entry.url}")


async def _fetch_text(
    client: httpx.AsyncClient,
    url: str,
    *,
    allowed_host: str | None = None,
    max_redirects: int = 5,
) -> str:
    current_url = url
    for _ in range(max_redirects + 1):
        parsed_url = urlsplit(current_url)
        if parsed_url.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme}")
        host = (parsed_url.hostname or "").lower()
        if allowed_host and (not host or host != allowed_host.lower()):
            raise ValueError(f"Blocked cross-host sync URL: {host or current_url}")
        resp = await client.get(current_url, follow_redirects=False)
        if resp.is_redirect and resp.headers.get("location"):
            current_url = urljoin(current_url, resp.headers["location"])
            continue
        resp.raise_for_status()
        return resp.text
    raise ValueError(f"Too many redirects while fetching: {url}")


async def sync_eldorado_offers(
    session: AsyncSession,
    embedder: EmbeddingProvider | None = None,
    sitemap_url: str = DEFAULT_SITEMAP_URL,
    max_pages: int = 80,
    delay_seconds: float = 0.15,
    client: httpx.AsyncClient | None = None,
    concurrency: int = 4,
    batch_size: int = 12,
) -> SyncResult:
    """Fetch newest unseen IT offers from czyjesteldorado.pl and upsert with embeddings.

    Fetches & parses offer pages concurrently in polite bounded batches (`asyncio.Semaphore`),
    then writes embeddings and DB upserts sequentially on `session` so SQLAlchemy AsyncSession
    is never shared concurrently across tasks.
    """
    provider = embedder or LocalHashEmbeddingProvider()
    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=httpx.Timeout(12.0, connect=6.0),
        limits=httpx.Limits(max_connections=max(8, concurrency * 2), max_keepalive_connections=max(4, concurrency)),
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xml;q=0.9,*/*;q=0.8"},
    )

    scanned_entries = 0
    skipped_existing = 0
    fetched = 0
    upserted = 0
    expired_skipped = 0
    errors = 0

    allowed_host = (urlsplit(sitemap_url).hostname or "").lower() or None

    try:
        index_xml = await _fetch_text(http, sitemap_url, allowed_host=allowed_host)
        job_sitemaps = parse_sitemap_index(index_xml)
        if not job_sitemaps:
            raise ValueError(f"No job sitemaps found in {sitemap_url}")

        # Gather unique sitemap entries; stop scanning extra sitemaps once we have plenty of candidates
        existing_urls = set(
            u for u in (await session.scalars(select(JobOfferModel.url))).all() if u
        )
        existing_slugs = set((await session.scalars(select(JobOfferModel.slug))).all())
        # Release the read transaction before slow sitemap/offer HTTP fetches (Neon idle-in-tx safety)
        await session.rollback()

        by_id: dict[int, SitemapEntry] = {}
        for sm_url in job_sitemaps:
            sm_xml = await _fetch_text(http, sm_url, allowed_host=allowed_host)
            for entry in parse_jobs_sitemap(sm_xml):
                by_id[entry.id] = entry

        all_entries = list(by_id.values())
        scanned_entries = len(all_entries)

        # Sort newest first (highest lastmod, then highest numeric offer id)
        all_entries.sort(key=lambda e: (e.lastmod or "", e.id), reverse=True)

        candidates: list[SitemapEntry] = []
        for entry in all_entries:
            if entry.url in existing_urls or entry.slug in existing_slugs:
                skipped_existing += 1
                continue
            candidates.append(entry)
            if len(candidates) >= max_pages:
                break

        sem = asyncio.Semaphore(max(1, concurrency))
        effective_batch_size = max(1, batch_size)

        async def _fetch_and_parse(
            entry: SitemapEntry,
        ) -> tuple[bool, ParsedSyncedOffer | None, bool]:
            """Fetch HTML and parse offer under semaphore (no DB access inside concurrent task)."""
            async with sem:
                if delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
                try:
                    page_html = await _fetch_text(http, entry.url, allowed_host=allowed_host)
                except Exception:
                    return (False, None, True)
                try:
                    parsed = parse_offer_page(page_html, entry)
                except Exception:
                    return (True, None, True)
                return (True, parsed, False)

        for batch_start in range(0, len(candidates), effective_batch_size):
            batch = candidates[batch_start : batch_start + effective_batch_size]
            batch_results = await asyncio.gather(*(_fetch_and_parse(e) for e in batch))

            batch_upserted = 0
            # Sequential DB & embedding writes for AsyncSession safety
            for was_fetched, parsed, had_error in batch_results:
                if was_fetched:
                    fetched += 1
                if had_error or parsed is None:
                    errors += 1
                    continue
                if parsed.is_expired:
                    expired_skipped += 1
                    continue

                try:
                    embed_text = (
                        f"{parsed.title} {parsed.company} {parsed.seniority} "
                        f"{' '.join(parsed.keywords)} {parsed.description[:1200]}"
                    )
                    vector = await provider.embed(embed_text)

                    # Isolate each DB upsert in a savepoint so one DB error never poisons the session
                    async with session.begin_nested():
                        existing_row = await session.scalar(
                            select(JobOfferModel).where(JobOfferModel.slug == parsed.slug)
                        )
                        if existing_row is not None:
                            existing_row.title = parsed.title
                            existing_row.company = parsed.company
                            existing_row.city = parsed.city
                            existing_row.work_mode = parsed.work_mode
                            existing_row.salary = parsed.salary
                            existing_row.seniority = parsed.seniority
                            existing_row.language = parsed.language
                            existing_row.keywords = parsed.keywords
                            existing_row.description = parsed.description
                            existing_row.url = parsed.url
                            if parsed.apply_url:
                                existing_row.apply_url = parsed.apply_url
                            if parsed.source:
                                existing_row.source = parsed.source
                            if parsed.posted_at is not None:
                                existing_row.posted_at = parsed.posted_at
                            existing_row.embedding = vector
                        else:
                            session.add(
                                JobOfferModel(
                                    slug=parsed.slug,
                                    title=parsed.title,
                                    company=parsed.company,
                                    city=parsed.city,
                                    work_mode=parsed.work_mode,
                                    salary=parsed.salary,
                                    seniority=parsed.seniority,
                                    language=parsed.language,
                                    keywords=parsed.keywords,
                                    description=parsed.description,
                                    url=parsed.url,
                                    apply_url=parsed.apply_url,
                                    source=parsed.source,
                                    posted_at=parsed.posted_at,
                                    embedding=vector,
                                )
                            )
                        await session.flush()
                    existing_slugs.add(parsed.slug)
                    existing_urls.add(parsed.url)
                    upserted += 1
                    batch_upserted += 1
                except Exception:
                    errors += 1
                    continue

            # Commit per batch so partial progress survives HTTP/proxy timeouts; roll back failed savepoints
            if batch_upserted > 0:
                await session.commit()
            elif session.in_transaction():
                await session.rollback()

        # Safely prune vanished czyjesteldorado.pl offers only when a full healthy sitemap was scanned
        pruned_expired = 0
        sitemap_urls = {entry.url[:300] for entry in all_entries}
        eldorado_existing = {
            u for u in existing_urls if u.startswith("https://czyjesteldorado.pl/")
        }
        if scanned_entries >= 1000 and len(sitemap_urls) >= int(len(eldorado_existing) * 0.5):
            stale_urls = sorted(eldorado_existing - sitemap_urls)
            for chunk_start in range(0, len(stale_urls), 500):
                chunk = stale_urls[chunk_start : chunk_start + 500]
                del_stale = await session.execute(
                    delete(JobOfferModel).where(JobOfferModel.url.in_(chunk))
                )
                pruned_expired += int(del_stale.rowcount or 0)

        # Once real offers exist, purge any initial demo seed offers so only real offers remain
        real_offers_present = upserted > 0 or any(
            slug not in SEED_SLUGS for slug in existing_slugs
        )
        purged_seeds = 0
        if real_offers_present and SEED_SLUGS:
            del_result = await session.execute(
                delete(JobOfferModel).where(JobOfferModel.slug.in_(SEED_SLUGS))
            )
            purged_seeds = int(del_result.rowcount or 0)

        if upserted > 0 or purged_seeds > 0 or pruned_expired > 0:
            await session.commit()

        total_in_db = int(
            (await session.scalar(select(func.count()).select_from(JobOfferModel))) or 0
        )
        return SyncResult(
            scanned_sitemap_entries=scanned_entries,
            skipped_existing=skipped_existing,
            fetched=fetched,
            upserted=upserted,
            expired_skipped=expired_skipped,
            errors=errors,
            total_offers_in_db=total_in_db,
        )
    finally:
        if owns_client:
            await http.aclose()
