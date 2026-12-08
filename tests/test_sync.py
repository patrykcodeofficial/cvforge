"""Offline unit & integration tests for Neon URL normalization, eldorado sync, and deploy hardening."""

from __future__ import annotations

import json

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.api.rate_limit import SlidingWindowRateLimiter, get_rate_limiter
from app.config import get_settings
from app.db.models import JobOfferModel
from app.db.session import DatabaseManager, normalize_database_url
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.pdf_export import PDF_RENDER_SEMAPHORE, render_pdf_bytes_async
from app.services.sync import (
    SitemapEntry,
    SyncResult,
    parse_jobs_sitemap,
    parse_offer_page,
    parse_sitemap_index,
    sync_eldorado_offers,
)

# ---------- 1. Neon / PostgreSQL URL normalization ----------


def test_normalize_neon_postgres_url_strips_channel_binding_and_sets_ssl() -> None:
    raw = (
        "postgresql://neondb_owner:secret123@ep-cool-forest-1234.eu-central-1.aws.neon.tech/"
        "neondb?sslmode=require&channel_binding=require"
    )
    url, connect_args = normalize_database_url(raw)
    assert url == (
        "postgresql+asyncpg://neondb_owner:secret123@"
        "ep-cool-forest-1234.eu-central-1.aws.neon.tech/neondb"
    )
    assert connect_args == {"ssl": "require"}


def test_normalize_legacy_postgres_scheme_preserves_other_query_params() -> None:
    raw = "postgres://u:p@db.example.com:5432/app?sslmode=verify-full&application_name=cvforge"
    url, connect_args = normalize_database_url(raw)
    assert url == "postgresql+asyncpg://u:p@db.example.com:5432/app?application_name=cvforge"
    assert connect_args == {"ssl": "require"}


def test_normalize_postgres_ssl_disable_and_sqlite_passthrough() -> None:
    url, connect_args = normalize_database_url("postgresql://u:p@localhost:5432/db?sslmode=disable")
    assert url == "postgresql+asyncpg://u:p@localhost:5432/db"
    assert connect_args == {"ssl": False}

    sq_url, sq_args = normalize_database_url("sqlite+aiosqlite:///./data/cvforge.db")
    assert sq_url == "sqlite+aiosqlite:///./data/cvforge.db"
    assert sq_args == {"check_same_thread": False}


# ---------- 2. Offline czyjesteldorado.pl sitemap & offer page sync ----------

SAMPLE_INDEX_XML = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://czyjesteldorado.pl/sitemap/static.xml</loc></sitemap>
  <sitemap><loc>https://czyjesteldorado.pl/sitemap/jobs/1.xml</loc></sitemap>
</sitemapindex>
"""

SAMPLE_JOBS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://czyjesteldorado.pl/praca/900101-python-ai-engineer-novalab</loc>
    <lastmod>2026-12-08T10:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://czyjesteldorado.pl/praca/900102-frontend-react-jsonld-corp</loc>
    <lastmod>2026-12-08T09:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://czyjesteldorado.pl/praca/900103-expired-offer</loc>
    <lastmod>2026-12-08T08:00:00Z</lastmod>
  </url>
  <url>
    <loc>https://czyjesteldorado.pl/o-nas</loc>
  </url>
</urlset>
"""


def _build_flight_html(offer_id: int, is_expired: bool = False) -> str:
    req_text = "Znajomość Python, FastAPI, PostgreSQL oraz LangGraph w projektach produkcyjnych."
    req_hex_len = format(len(req_text.encode("utf-8")), "x")
    job_obj = {
        "id": offer_id,
        "title": "Python AI Engineer (FastAPI & LangGraph)",
        "company": {"name": "NovaLab AI"},
        "seniority": "mid",
        "workModes": ["remote"],
        "workloadTypes": ["full_time"],
        "contractTypes": ["b2b"],
        "cities": ["Kraków"],
        "roles": ["AI Engineer"],
        "categories": ["AI"],
        "keywords": ["Python", "FastAPI", "postgres", "LangGraph", "Docker"],
        "salary": [
            {
                "contractType": "b2b",
                "period": "month",
                "currency": "PLN",
                "min": 16000,
                "max": 22000,
                "isEstimated": False,
            }
        ],
        "postedAt": 1796720000,
        "isExpired": is_expired,
        "source": "justjoin.it",
        "description": {
            "summary": "Budujemy agenty AI dla zespołów inżynierskich.",
            "requirements": "$1a",
            "benefits": "$$100% remote",
        },
    }
    chunk1 = f"1a:T{req_hex_len},{req_text}\n"
    chunk2 = f'2:["$","div",null,{{"job":{json.dumps(job_obj, ensure_ascii=False)}}}]\n'
    return (
        "<!DOCTYPE html><html><body>"
        f"<script>self.__next_f.push([1,{json.dumps(chunk1)}])</script>"
        f"<script>self.__next_f.push([1,{json.dumps(chunk2)}])</script>"
        "</body></html>"
    )


def _build_json_ld_html() -> str:
    ld = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Frontend Developer (React / TypeScript)",
        "description": "Requirements: React, TypeScript, Tailwind CSS, and Playwright testing.",
        "hiringOrganization": {"@type": "Organization", "name": "JsonLd Corp"},
        "jobLocation": [{"address": {"addressLocality": "Gdańsk"}}],
        "baseSalary": {
            "currency": "PLN",
            "value": {"unitText": "MONTH", "minValue": 11000, "maxValue": 15000},
        },
    }
    return (
        "<!DOCTYPE html><html><head>"
        f'<script type="application/ld+json">{json.dumps(ld)}</script>'
        "</head><body></body></html>"
    )


def test_parse_sitemap_and_offer_pages_offline() -> None:
    sitemaps = parse_sitemap_index(SAMPLE_INDEX_XML)
    assert sitemaps == ["https://czyjesteldorado.pl/sitemap/jobs/1.xml"]

    entries = parse_jobs_sitemap(SAMPLE_JOBS_XML)
    assert [e.id for e in entries] == [900101, 900102, 900103]

    # Primary Next.js flight parser with Polish UTF-8 byte-length text row + $$ escape
    parsed_flight = parse_offer_page(_build_flight_html(900101), entries[0])
    assert parsed_flight.company == "NovaLab AI"
    assert parsed_flight.city == "Kraków"
    assert parsed_flight.work_mode == "Zdalnie"
    assert parsed_flight.salary == "16 000 – 22 000 PLN"
    assert parsed_flight.language == "pl"
    assert "PostgreSQL" in parsed_flight.keywords
    assert "Znajomość Python, FastAPI, PostgreSQL" in parsed_flight.description
    assert "$100% remote" in parsed_flight.description

    # Fallback JSON-LD parser
    parsed_ld = parse_offer_page(_build_json_ld_html(), entries[1])
    assert parsed_ld.company == "JsonLd Corp"
    assert parsed_ld.city == "Gdańsk"
    assert parsed_ld.salary == "11 000 – 15 000 PLN"
    assert parsed_ld.language == "en"
    assert {"React", "TypeScript", "Tailwind CSS", "Playwright"} <= set(parsed_ld.keywords)

    # Mismatched page id must raise
    with pytest.raises(ValueError, match="Offer page id"):
        parse_offer_page(
            _build_flight_html(999999),
            SitemapEntry(id=900101, url="https://czyjesteldorado.pl/praca/900101-x", slug="900101-x"),
        )


async def test_sync_eldorado_offers_upserts_and_skips_seen_offline(db_manager: DatabaseManager) -> None:
    routes = {
        "https://czyjesteldorado.pl/sitemap.xml": SAMPLE_INDEX_XML,
        "https://czyjesteldorado.pl/sitemap/jobs/1.xml": SAMPLE_JOBS_XML,
        "https://czyjesteldorado.pl/praca/900101-python-ai-engineer-novalab": _build_flight_html(900101),
        "https://czyjesteldorado.pl/praca/900102-frontend-react-jsonld-corp": _build_json_ld_html(),
        "https://czyjesteldorado.pl/praca/900103-expired-offer": _build_flight_html(900103, is_expired=True),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url in routes:
            return httpx.Response(200, text=routes[url])
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(handler)
    async with (
        httpx.AsyncClient(transport=transport) as mock_http,
        db_manager.session_factory() as session,
    ):
        result1 = await sync_eldorado_offers(
            session=session,
            embedder=LocalHashEmbeddingProvider(),
            max_pages=10,
            delay_seconds=0.0,
            client=mock_http,
        )
        assert result1.scanned_sitemap_entries == 3
        assert result1.fetched == 3
        assert result1.upserted == 2
        assert result1.expired_skipped == 1
        assert result1.errors == 0
        # Initial 16 demo seed offers are purged once real offers are synced -> only 2 real offers remain
        assert result1.total_offers_in_db == 2

        # Verify stored vector embedding exists on synced offer
        synced = await session.scalar(
            select(JobOfferModel).where(JobOfferModel.slug == "900101-python-ai-engineer-novalab")
        )
        assert synced is not None
        assert synced.embedding is not None
        assert len(synced.embedding) == 64

        # Second sync skips already stored active URLs
        result2 = await sync_eldorado_offers(
            session=session,
            embedder=LocalHashEmbeddingProvider(),
            max_pages=10,
            delay_seconds=0.0,
            client=mock_http,
        )
        assert result2.skipped_existing == 2
        assert result2.upserted == 0
        assert result2.total_offers_in_db == 2


async def test_sync_eldorado_offers_concurrent_batches_and_error_isolation(
    db_manager: DatabaseManager,
) -> None:
    """Concurrent batched HTTP fetching + sequential AsyncSession upserts stay safe & deterministic."""
    total_offers = 15
    url_blocks: list[str] = []
    routes: dict[str, str | int] = {
        "https://czyjesteldorado.pl/sitemap.xml": SAMPLE_INDEX_XML,
    }
    for idx in range(total_offers):
        offer_id = 910000 + idx
        url = f"https://czyjesteldorado.pl/praca/{offer_id}-role-{idx}"
        url_blocks.append(
            f"<url><loc>{url}</loc><lastmod>2026-12-08T10:{idx:02d}:00Z</lastmod></url>"
        )
        if idx == 3:
            routes[url] = _build_flight_html(offer_id, is_expired=True)
        elif idx == 7:
            routes[url] = 500
        else:
            routes[url] = _build_flight_html(offer_id)

    routes["https://czyjesteldorado.pl/sitemap/jobs/1.xml"] = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        + "".join(url_blocks)
        + "</urlset>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        target = routes.get(str(request.url))
        if isinstance(target, int):
            return httpx.Response(target, text="upstream error")
        if isinstance(target, str):
            return httpx.Response(200, text=target)
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(handler)
    async with (
        httpx.AsyncClient(transport=transport) as mock_http,
        db_manager.session_factory() as session,
    ):
        res = await sync_eldorado_offers(
            session=session,
            embedder=LocalHashEmbeddingProvider(),
            max_pages=20,
            delay_seconds=0.0,
            client=mock_http,
            concurrency=4,
            batch_size=5,
        )
        assert res.scanned_sitemap_entries == 15
        assert res.fetched == 14
        assert res.upserted == 13
        assert res.expired_skipped == 1
        assert res.errors == 1
        assert res.total_offers_in_db == 13


# ---------- 3. Protected POST /api/sync/run endpoint ----------


async def test_sync_endpoint_token_security(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Disabled (503) when SYNC_TOKEN is unset
    resp_disabled = await client.post("/api/sync/run")
    assert resp_disabled.status_code == 503

    # 2. Configure SYNC_TOKEN -> missing or wrong header returns 401
    monkeypatch.setenv("SYNC_TOKEN", "super-secret-sync-token")
    get_settings.cache_clear()

    resp_missing = await client.post("/api/sync/run")
    assert resp_missing.status_code == 401

    resp_wrong = await client.post("/api/sync/run", headers={"X-Sync-Token": "wrong-token"})
    assert resp_wrong.status_code == 401

    # 3. Valid X-Sync-Token executes sync (mocked offline) and returns 200
    async def fake_sync(**_kwargs: object) -> SyncResult:
        return SyncResult(
            scanned_sitemap_entries=5,
            skipped_existing=3,
            fetched=2,
            upserted=2,
            expired_skipped=0,
            errors=0,
            total_offers_in_db=18,
        )

    monkeypatch.setattr("app.api.routes.sync_eldorado_offers", fake_sync)

    resp_ok = await client.post(
        "/api/sync/run?max_pages=200",
        headers={"X-Sync-Token": "super-secret-sync-token"},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.json()["upserted"] == 2
    assert resp_ok.json()["total_offers_in_db"] == 18

    resp_too_many = await client.post(
        "/api/sync/run?max_pages=301",
        headers={"X-Sync-Token": "super-secret-sync-token"},
    )
    assert resp_too_many.status_code == 422


# ---------- 4. Rate limiter & WeasyPrint concurrency guard ----------


def test_sliding_window_rate_limiter_unit() -> None:
    limiter = SlidingWindowRateLimiter(window_seconds=60.0)
    assert limiter.check("1.2.3.4", limit=2, now=100.0) == (True, 0)
    assert limiter.check("1.2.3.4", limit=2, now=110.0) == (True, 0)
    allowed, retry = limiter.check("1.2.3.4", limit=2, now=120.0)
    assert allowed is False
    assert retry == 40
    # After 60s window passes from first request, allowed again
    assert limiter.check("1.2.3.4", limit=2, now=161.0) == (True, 0)


async def test_api_rate_limit_enforced_per_ip(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    get_settings.cache_clear()
    get_rate_limiter().clear()

    demo = (await client.get("/api/profile/demo")).json()
    payload = {
        "profile": demo,
        "offer_text": "Junior Frontend Developer — Wymagania: React, TypeScript.",
        "language": "pl",
    }

    r1 = await client.post("/api/cv/generate", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})
    r2 = await client.post("/api/cv/generate", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})
    r3 = await client.post("/api/cv/generate", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "retry-after" in r3.headers

    # Different client IP still allowed
    r_other = await client.post("/api/cv/generate", json=payload, headers={"X-Forwarded-For": "203.0.113.99"})
    assert r_other.status_code == 200


async def test_pdf_semaphore_concurrency_guard() -> None:
    assert PDF_RENDER_SEMAPHORE._value == 1
    # Should gracefully return bytes (if WeasyPrint installed) or None (bare Windows)
    result = await render_pdf_bytes_async("<html><body><h1>Test</h1></body></html>")
    assert result is None or isinstance(result, bytes)
