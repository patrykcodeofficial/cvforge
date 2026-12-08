"""Regression tests covering all security, validator, pgvector, PDF, and PII audit fixes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql

from app.api.rate_limit import extract_client_ip
from app.db.models import CandidateProfileModel, CvRunModel
from app.db.session import DatabaseManager, cleanup_expired_pii
from app.schemas.cv import SkillGroup, TailoredCvDraft
from app.schemas.offer import OfferMatchRequest
from app.schemas.profile import CandidateProfile, LinkEntry
from app.services.ats_renderer import check_one_page_fit_async, render_cv_html
from app.services.matching import match_job_offers
from app.services.pdf_parser import parse_cv_text, parse_pdf_bytes
from app.services.skills import (
    canonical_skill_name,
    contains_term,
    expand_implied_skills,
    extract_skills_from_text,
    skill_key,
)
from app.services.validator import apply_tailored_cv, validate_tailored_cv


def test_contains_term_matches_before_sentence_period_without_dot_collisions() -> None:
    assert contains_term("Experience with Python.", "Python") is True
    assert contains_term("Skills: Python, FastAPI. Also Docker.", "FastAPI") is True
    assert contains_term("Built APIs with C#.", "C#") is True
    assert contains_term("Built backend in .NET.", ".NET") is True
    assert contains_term("Using Next.js and Node.js.", "Next.js") is True

    # Must still reject partial/dot-chained identifiers
    assert contains_term("Using Next.js daily.", "js") is False
    assert contains_term("Using Next.js daily.", "next") is False
    assert contains_term("JavaScript developer.", "Java") is False
    assert contains_term("Deployed on ASP.NET.", "net") is False


def test_validator_catches_trailing_period_hallucination_and_alias_collisions() -> None:
    profile_py = CandidateProfile(name="Anna Nowak", skills=["Python"])
    draft_k8s = TailoredCvDraft(
        language="en",
        headline="Python Developer",
        summary="Built production apps in Python and Kubernetes.",
        skills=[SkillGroup(name="Tech", skills=["Python"])],
    )
    errors_k8s = validate_tailored_cv(profile_py, draft_k8s)
    assert any("kubernetes" in err.lower() for err in errors_k8s)

    # SQLite must NOT allow MySQL in CV skills or prose
    profile_sqlite = CandidateProfile(name="Anna Nowak", skills=["SQLite"])
    draft_mysql = TailoredCvDraft(
        language="en",
        headline="Backend Developer",
        summary="Managed MySQL databases.",
        skills=[SkillGroup(name="DB", skills=["MySQL"])],
    )
    errors_mysql = validate_tailored_cv(profile_sqlite, draft_mysql)
    assert any("mysql" in err.lower() for err in errors_mysql)
    assert skill_key("SQLite") != skill_key("MySQL")
    assert skill_key("Git") != skill_key("GitLab")
    assert skill_key("Linux") != skill_key("Bash")

    # Implied SQL still works for job-offer matching
    assert "sql" in expand_implied_skills(["SQLite"])
    assert "sql" in expand_implied_skills(["MySQL"])


def test_prose_skill_extraction_avoids_english_false_positives_and_normalizes_restful_api() -> None:
    prose = "For the rest of the team in Spring 2026, we express gratitude for great work."
    assert extract_skills_from_text(prose) == []

    # Standalone tag normalization still maps REST / RESTful API / Spring / Express
    assert canonical_skill_name("RESTful API") == "REST API"
    assert canonical_skill_name("REST") == "REST API"
    assert canonical_skill_name("Spring") == "Spring Boot"
    assert canonical_skill_name("Express") == "Express"


def test_ats_renderer_blocks_javascript_xss_links_and_does_not_fabricate_contacts() -> None:
    profile = CandidateProfile(
        name="Anna Nowak",
        skills=["Python"],
        links=[
            LinkEntry(label="Evil", url="javascript:alert(1)"),
            LinkEntry(label="Ctrl", url="java\tscript:alert(2)"),
            LinkEntry(label="GitHub", url="https://github.com/anna-real"),
        ],
    )
    draft = TailoredCvDraft(
        language="pl",
        headline="Python Developer",
        summary="Praktyczne doświadczenie w Python.",
        skills=[SkillGroup(name="Tech", skills=["Python"])],
    )
    cv = apply_tailored_cv(profile, draft)
    html = render_cv_html(cv)

    assert "javascript:" not in html.lower() or 'href="javascript:' not in html.lower()
    assert 'href="javascript:' not in html.lower()
    assert 'href="java' not in html.lower()
    assert 'href="https://github.com/anna-real"' in html

    # Empty contact info must NOT invent fake email or GitHub/LinkedIn links
    bare_profile = CandidateProfile(name="Jan Kowalski", skills=["Python"])
    bare_cv = apply_tailored_cv(bare_profile, draft)
    assert bare_cv.basics.email == ""
    assert bare_cv.basics.links == []
    bare_html = render_cv_html(bare_cv)
    assert "@email.com" not in bare_html
    assert "github.com/jan-kowalski" not in bare_html

    parsed = parse_cv_text("Jan Kowalski\nPython Developer\nPython FastAPI\n")
    assert parsed.email == ""


def test_corrupt_pdf_raises_value_error_instead_of_unhandled_pypdf_error() -> None:
    with pytest.raises(ValueError, match="corrupted|unsupported|valid PDF"):
        parse_pdf_bytes(b"%PDF-1.4\nnot a valid pdf stream at all", file_name="broken.pdf")


@pytest.mark.asyncio
async def test_api_corrupt_pdf_returns_400_and_cv_html_sets_csp_header(
    client: AsyncClient,
) -> None:
    bad_resp = await client.post(
        "/api/profile/parse-pdf",
        files={"file": ("broken.pdf", b"%PDF-1.4\nbroken stream", "application/pdf")},
    )
    assert bad_resp.status_code == 400

    demo = (await client.get("/api/profile/demo")).json()
    gen = await client.post(
        "/api/cv/generate",
        json={
            "profile": demo,
            "offer_text": "Python FastAPI Developer — Acme. Requirements: Python, FastAPI.",
            "language": "en",
        },
    )
    assert gen.status_code == 200
    run_id = gen.json()["run_id"]

    html_resp = await client.get(f"/api/cv/{run_id}/html")
    assert html_resp.status_code == 200
    csp = html_resp.headers.get("content-security-policy", "")
    assert "default-src 'none'" in csp
    assert html_resp.headers.get("x-content-type-options") == "nosniff"


def test_extract_client_ip_prefers_envoy_and_rightmost_xff() -> None:
    req_envoy = SimpleNamespace(
        headers={
            "x-envoy-external-address": "198.51.100.42",
            "x-forwarded-for": "1.1.1.1, 203.0.113.9",
        },
        client=SimpleNamespace(host="10.0.0.1"),
    )
    assert extract_client_ip(req_envoy) == "198.51.100.42"  # type: ignore[arg-type]

    req_xff = SimpleNamespace(
        headers={"x-forwarded-for": "spoofed-ip, 203.0.113.77"},
        client=SimpleNamespace(host="10.0.0.1"),
    )
    assert extract_client_ip(req_xff) == "203.0.113.77"  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_cleanup_expired_pii_purges_old_runs_and_keeps_recent(
    db_manager: DatabaseManager,
) -> None:
    old_ts = datetime.now(UTC) - timedelta(days=45)
    new_ts = datetime.now(UTC) - timedelta(days=2)

    async with db_manager.session_factory() as session:
        old_prof = CandidateProfileModel(id="prof-old", name="Old User", created_at=old_ts)
        new_prof = CandidateProfileModel(id="prof-new", name="New User", created_at=new_ts)
        old_run = CvRunModel(id="run-old", profile_id="prof-old", created_at=old_ts)
        new_run = CvRunModel(id="run-new", profile_id="prof-new", created_at=new_ts)
        session.add_all([old_prof, new_prof, old_run, new_run])
        await session.commit()

        removed = await cleanup_expired_pii(session, retention_days=30)
        assert removed == 2

        remaining_runs = await session.scalar(select(func.count()).select_from(CvRunModel))
        remaining_profs = await session.scalar(
            select(func.count()).select_from(CandidateProfileModel)
        )
        assert remaining_runs == 1
        assert remaining_profs == 1


@pytest.mark.asyncio
async def test_pg_sets_hnsw_ef_search_and_title_enriches_llm_rag() -> None:
    class _NestedPgSession:
        def __init__(self) -> None:
            self.bind = SimpleNamespace(dialect=postgresql.asyncpg.dialect())
            self.statements: list[str] = []

        @asynccontextmanager
        async def begin_nested(self):
            yield

        async def scalar(self, stmt: Any) -> int:
            self.statements.append(str(stmt.compile(dialect=self.bind.dialect)))
            return 16052

        async def execute(self, stmt: Any) -> Any:
            sql = str(stmt.compile(dialect=self.bind.dialect))
            self.statements.append(sql)
            if "SET LOCAL hnsw.ef_search" in sql:
                return SimpleNamespace(all=lambda: [])
            if "job_offers.description" in sql:
                return SimpleNamespace(all=lambda: [(10, "Python LLM RAG role")])
            row = (
                10,
                "mid-python-llm-rag",
                "Mid Python Developer z LLM / RAG",
                "Ideamotive",
                "Warszawa",
                "Zdalnie",
                "110 - 150 PLN/h",
                "mid",
                "pl",
                ["REST API", "Python", "SQL"],
                "https://example.com/10",
                0.2,
            )
            return SimpleNamespace(all=lambda: [row])

    sess = _NestedPgSession()
    resp = await match_job_offers(
        session=sess,  # type: ignore[arg-type]
        request=OfferMatchRequest(
            role="Python Developer",
            skills=["Python", "REST API", "PostgreSQL"],
            limit=10,
        ),
    )
    assert any("SET LOCAL hnsw.ef_search = 300" in s for s in sess.statements)
    assert len(resp.matches) == 1
    # Title explicitly names LLM & RAG even though offer already had 3 tags -> must not fake 100%
    assert "RAG" in resp.matches[0].missing_skills
    assert resp.matches[0].match_pct < 100


@pytest.mark.asyncio
async def test_check_one_page_fit_async_runs_cleanly() -> None:
    profile = CandidateProfile(name="Anna Nowak", skills=["Python", "FastAPI"])
    draft = TailoredCvDraft(
        language="en",
        headline="Python Developer",
        summary="Experienced Python and FastAPI engineer.",
        skills=[SkillGroup(name="Tech", skills=["Python", "FastAPI"])],
    )
    cv = apply_tailored_cv(profile, draft)
    html = render_cv_html(cv)
    res = await check_one_page_fit_async(cv, html)
    assert res.fits_one_page is True
    assert 0.0 < res.page_fill < 1.0
