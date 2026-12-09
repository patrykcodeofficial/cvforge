"""Tests for direct offer portal redirects (/api/offers/{id}/apply) and live CV editing (PUT /api/cv/{run_id})."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pytest
from alembic.config import Config

from alembic import command
from app.api import routes
from app.db.models import JobOfferModel
from app.db.session import DatabaseManager
from app.schemas.offer import JobOfferOut
from app.services.sync import (
    extract_apply_url_from_job,
    hydrate_missing_offer_dates,
    resolve_offer_apply_url,
)


def test_extract_apply_url_from_job_variants() -> None:
    assert (
        extract_apply_url_from_job({"url": "/redirect/AbC123xyz99"})
        == "https://czyjesteldorado.pl/redirect/AbC123xyz99"
    )
    assert (
        extract_apply_url_from_job({"url": "https://justjoin.it/offers/python-dev"})
        == "https://justjoin.it/offers/python-dev"
    )
    assert (
        extract_apply_url_from_job({"uid": "1CgsCDgVmTudjAaCfy8Mvj"})
        == "https://czyjesteldorado.pl/redirect/1CgsCDgVmTudjAaCfy8Mvj"
    )
    assert extract_apply_url_from_job({"url": "javascript:alert(1)"}) is None
    assert extract_apply_url_from_job({"uid": "bad/uid"}) is None


@pytest.mark.asyncio
async def test_resolve_offer_apply_url_blocks_non_eldorado_hosts() -> None:
    apply_url, source = await resolve_offer_apply_url("https://evil.example.com/praca/123-dev")
    assert apply_url is None
    assert source is None

    apply_url2, source2 = await resolve_offer_apply_url("http://127.0.0.1:8000/secret")
    assert apply_url2 is None
    assert source2 is None


@pytest.mark.asyncio
async def test_resolve_offer_apply_url_parses_next_flight_payload() -> None:
    flight_chunk = json.dumps(
        '1:["$","div",null,{"job":{"id":476956,"uid":"1CgsCDgVmTudjAaCfy8Mvj",'
        '"url":"/redirect/1CgsCDgVmTudjAaCfy8Mvj","source":"justjoin.it"}}]\n'
    )
    html = f"<script>self.__next_f.push([1,{flight_chunk}])</script>"

    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=html))
    async with httpx.AsyncClient(transport=transport) as mock_http:
        apply_url, source = await resolve_offer_apply_url(
            "https://czyjesteldorado.pl/praca/476956-python-dev",
            client=mock_http,
        )

    assert apply_url == "https://czyjesteldorado.pl/redirect/1CgsCDgVmTudjAaCfy8Mvj"
    assert source == "justjoin.it"


@pytest.mark.asyncio
async def test_offer_apply_redirect_resolves_and_caches_in_db(
    client: httpx.AsyncClient,
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with db_manager.session_factory() as session:
        offer = JobOfferModel(
            slug="999001-python-ai",
            title="Python AI Engineer",
            company="Acme AI",
            city="Warszawa",
            work_mode="Zdalnie",
            salary="15 000 – 20 000 PLN",
            seniority="Mid",
            language="en",
            keywords=["Python", "FastAPI"],
            description="Build AI systems.",
            url="https://czyjesteldorado.pl/praca/999001-python-ai",
            apply_url=None,
            source=None,
            embedding=[0.0] * 384,
        )
        session.add(offer)
        await session.commit()
        await session.refresh(offer)
        offer_id = offer.id

    calls: list[str] = []

    async def _fake_resolve(url: str) -> tuple[str | None, str | None]:
        calls.append(url)
        return "https://czyjesteldorado.pl/redirect/ZxY987654321", "justjoin.it"

    monkeypatch.setattr(routes, "resolve_offer_apply_url", _fake_resolve)

    # First click resolves and caches in DB
    resp1 = await client.get(f"/api/offers/{offer_id}/apply", follow_redirects=False)
    assert resp1.status_code == 302
    assert resp1.headers["location"] == "https://czyjesteldorado.pl/redirect/ZxY987654321"
    assert len(calls) == 1

    # Second click serves from DB cache without re-fetching
    resp2 = await client.get(f"/api/offers/{offer_id}/apply", follow_redirects=False)
    assert resp2.status_code == 302
    assert resp2.headers["location"] == "https://czyjesteldorado.pl/redirect/ZxY987654321"
    assert len(calls) == 1

    async with db_manager.session_factory() as check_session:
        saved = await check_session.get(JobOfferModel, offer_id)
        assert saved is not None
        assert saved.apply_url == "https://czyjesteldorado.pl/redirect/ZxY987654321"
        assert saved.source == "justjoin.it"


@pytest.mark.asyncio
async def test_offer_apply_redirect_fallback_and_404(
    client: httpx.AsyncClient,
    db_manager: DatabaseManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with db_manager.session_factory() as session:
        offer = JobOfferModel(
            slug="999002-fallback-offer",
            title="Backend Developer",
            company="Fallback Co",
            city="Kraków",
            work_mode="Hybryda",
            salary="Widełki niepodane",
            seniority="Mid",
            language="pl",
            keywords=["Python"],
            description="Backend role.",
            url="https://czyjesteldorado.pl/praca/999002-fallback-offer",
            apply_url=None,
            source=None,
            embedding=[0.0] * 384,
        )
        session.add(offer)
        await session.commit()
        await session.refresh(offer)
        offer_id = offer.id

    async def _fake_resolve_none(_url: str) -> tuple[str | None, str | None]:
        return None, None

    monkeypatch.setattr(routes, "resolve_offer_apply_url", _fake_resolve_none)

    resp = await client.get(f"/api/offers/{offer_id}/apply", follow_redirects=False)
    assert resp.status_code == 302
    assert resp.headers["location"] == "https://czyjesteldorado.pl/praca/999002-fallback-offer"

    missing = await client.get("/api/offers/99999999/apply", follow_redirects=False)
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_put_cv_persists_user_edits_and_blocks_xss(client: httpx.AsyncClient) -> None:
    demo_res = await client.get("/api/profile/demo")
    assert demo_res.status_code == 200
    profile = demo_res.json()

    gen_res = await client.post(
        "/api/cv/generate",
        json={
            "profile": profile,
            "offer_text": "Junior Python Developer — FastAPI, PostgreSQL, Docker, Git.",
            "language": "pl",
        },
    )
    assert gen_res.status_code == 200
    generated = gen_res.json()
    run_id = generated["run_id"]
    edited_cv = generated["cv"]

    # Apply realistic inline user edits + an adversarial javascript: link attempt
    edited_cv["basics"]["name"] = "Patryk Mikołajczak (Edytowane)"
    edited_cv["basics"]["links"] = [{"label": "Bad", "url": "javascript:alert(1)"}]
    edited_cv["headline"] = "Python & FastAPI Engineer — Wersja Edytowana"
    edited_cv["summary"] = "Zaktualizowane podsumowanie dopasowane ręcznie pod ofertę."
    edited_cv["consent"] = "Wyrażam zgodę na przetwarzanie moich danych osobowych."
    if edited_cv["experience"]:
        edited_cv["experience"][0]["dates_display"] = "06.2025 – 10.2025"
        edited_cv["experience"][0]["highlights"].append("Ręcznie dopisany punkt z konkretnym wynikiem.")

    put_res = await client.put(f"/api/cv/{run_id}", json={"cv": edited_cv})
    assert put_res.status_code == 200
    put_body = put_res.json()
    assert put_body["run_id"] == run_id
    assert isinstance(put_body["fits_one_page"], bool)
    assert "Patryk Mikołajczak (Edytowane)" in put_body["html"]
    assert "Ręcznie dopisany punkt z konkretnym wynikiem." in put_body["html"]
    assert "06.2025 – 10.2025" in put_body["html"]
    assert "href=\"javascript:" not in put_body["html"].lower()

    # Persisted HTML served by /api/cv/{run_id}/html reflects edits and stays XSS-safe
    html_res = await client.get(f"/api/cv/{run_id}/html")
    assert html_res.status_code == 200
    assert "Patryk Mikołajczak (Edytowane)" in html_res.text
    assert "Python &amp; FastAPI Engineer — Wersja Edytowana" in html_res.text
    assert "Wyrażam zgodę na przetwarzanie moich danych osobowych." in html_res.text
    assert "href=\"javascript:" not in html_res.text.lower()

    # Unknown run_id returns 404
    missing_put = await client.put("/api/cv/nonexistent-run-id", json={"cv": edited_cv})
    assert missing_put.status_code == 404

    # Oversized summary rejected with 422
    bad_cv = dict(edited_cv)
    bad_cv["summary"] = "x" * 3500
    bad_put = await client.put(f"/api/cv/{run_id}", json={"cv": bad_cv})
    assert bad_put.status_code == 422


def test_alembic_upgrade_head_creates_apply_url_and_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "alembic_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")

    repo_root = Path(__file__).resolve().parent.parent
    alembic_cfg = Config(str(repo_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(repo_root / "alembic"))
    command.upgrade(alembic_cfg, "head")

    conn = sqlite3.connect(db_file)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(job_offers)").fetchall()}
    finally:
        conn.close()

    assert "apply_url" in cols
    assert "source" in cols
    assert "posted_at" in cols


@pytest.mark.asyncio
async def test_hydrate_missing_offer_dates_caches_posted_at_and_apply_url(
    db_manager: DatabaseManager,
) -> None:
    async with db_manager.session_factory() as session:
        row = JobOfferModel(
            slug="497999-python-ai-dev",
            title="Python AI Dev",
            company="Acme AI",
            city="Warszawa",
            work_mode="Zdalnie",
            salary="14 000 – 18 000 PLN",
            seniority="mid",
            language="pl",
            keywords=["Python", "FastAPI"],
            description="Build AI services.",
            url="https://czyjesteldorado.pl/praca/497999-python-ai-dev",
            posted_at=None,
            embedding=[0.0] * 64,
        )
        session.add(row)
        await session.commit()
        await session.refresh(row)
        offer_id = row.id

    flight_chunk = json.dumps(
        '1:["$","div",null,{"job":{"id":497999,"uid":"AbCdEf123456","postedAt":1796633065,'
        '"url":"/redirect/AbCdEf123456","source":"justjoin.it"}}]\n'
    )
    html = f"<script>self.__next_f.push([1,{flight_chunk}])</script>"
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=html))

    dto = JobOfferOut(
        id=offer_id,
        slug="497999-python-ai-dev",
        title="Python AI Dev",
        company="Acme AI",
        city="Warszawa",
        work_mode="Zdalnie",
        salary="14 000 – 18 000 PLN",
        seniority="mid",
        language="pl",
        keywords=["Python", "FastAPI"],
        description="Build AI services.",
        url="https://czyjesteldorado.pl/praca/497999-python-ai-dev",
        posted_at=None,
    )
    async with httpx.AsyncClient(transport=transport) as mock_http:
        updated = await hydrate_missing_offer_dates([dto], db_manager, client=mock_http)

    assert updated == 1
    assert dto.posted_at is not None
    assert dto.posted_at.year == 2026
    assert dto.apply_url == "https://czyjesteldorado.pl/redirect/AbCdEf123456"
    assert dto.source == "justjoin.it"

    async with db_manager.session_factory() as check_session:
        saved = await check_session.get(JobOfferModel, offer_id)
        assert saved is not None
        assert saved.posted_at is not None
        assert saved.apply_url == "https://czyjesteldorado.pl/redirect/AbCdEf123456"
        assert saved.source == "justjoin.it"


@pytest.mark.asyncio
async def test_pdf_download_filename_uses_company_name_instead_of_a4(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_pdf(_html: str) -> bytes:
        return b"%PDF-1.4\n%%EOF\n"

    monkeypatch.setattr(routes, "render_pdf_bytes_async", _fake_pdf)
    demo = (await client.get("/api/profile/demo")).json()
    matches = (
        await client.post(
            "/api/offers/match",
            json={"skills": demo["skills"], "role": demo["role"], "limit": 1},
        )
    ).json()
    offer = matches["matches"][0]["offer"]

    gen = (
        await client.post(
            "/api/cv/generate",
            json={"profile": demo, "offer_id": offer["id"], "language": "auto"},
        )
    ).json()
    assert gen["cv"]["application_message"]

    pdf_res = await client.get(f"/api/cv/{gen['run_id']}/pdf")
    assert pdf_res.status_code == 200
    cd = pdf_res.headers.get("content-disposition", "")
    assert "_A4.pdf" not in cd
    assert "CV_patryk-mikolajczak_" in cd
    assert ".pdf" in cd
