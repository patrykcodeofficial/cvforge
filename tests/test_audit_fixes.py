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
from app.schemas.cv import EducationTranslation, SkillGroup, TailoredCvDraft
from app.schemas.offer import OfferMatchRequest
from app.schemas.profile import CandidateProfile, EducationEntry, ExperienceEntry, LinkEntry
from app.services.ats_renderer import check_one_page_fit_async, render_cv_html
from app.services.llm import GeminiLlmProvider
from app.services.matching import match_job_offers
from app.services.pdf_parser import (
    parse_cv_text,
    parse_freeform_experience_text,
    parse_pdf_bytes,
)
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


def test_freeform_experience_without_header_and_multi_segment_github_url() -> None:
    parsed = parse_freeform_experience_text(
        "Pracowałem w Acme jako React developer, budowałem dashboardy i API w FastAPI.\n"
        "Projekty:\n"
        "JobNow · agregator ofert IT (github.com/patryk-kowalski/jobnow)\n"
        "- Backend FastAPI + PostgreSQL",
        fallback_role="Junior Frontend Developer",
    )
    assert len(parsed.experience) == 1
    assert any("Acme" in h for h in parsed.experience[0].highlights)
    assert len(parsed.projects) == 1
    assert parsed.projects[0].url == "https://github.com/patryk-kowalski/jobnow"


def test_validator_blocks_group_name_consent_ts_js_phone_digits_and_exempts_verbatim_bullets() -> None:
    profile = CandidateProfile(
        name="Anna Nowak",
        phone="+48 512 987 654",
        skills=["Python"],
        experience=[
            ExperienceEntry(
                id="exp-1",
                role="Junior Python Developer",
                company="Acme",
                highlights=["Skutecznie wdrażała usługi backendowe w Python."],
            )
        ],
        education=[
            EducationEntry(
                institution="Politechnika Warszawska",
                institution_en="Warsaw University of Technology",
                degree="inżynier",
                degree_en="B.Eng.",
                field="Informatyka",
                field_en="Computer Science",
            )
        ],
    )

    # 1. Verbatim candidate bullet containing "Skutecznie" must NOT be rejected
    clean_draft = TailoredCvDraft(
        language="en",
        headline="Python Developer",
        summary="Backend engineer focused on Python services.",
        skills=[SkillGroup(name="Core", skills=["Python"])],
        experience=[{"id": "exp-1", "highlights": ["Skutecznie wdrażała usługi backendowe w Python."]}],
        education=[EducationTranslation(institution="WUT", degree="B.Eng.", field=None)],
    )
    assert validate_tailored_cv(profile, clean_draft) == []

    # EN education.field=None must fall back to field_en ("Computer Science"), not Polish "Informatyka"
    mat = apply_tailored_cv(profile, clean_draft)
    assert mat.education[0].field == "Computer Science"

    # 2. SkillGroup.name injection, consent injection, JS/TS prose, and phone-digit metric disguise must fail
    evil_draft = TailoredCvDraft(
        language="en",
        headline="Python Developer",
        summary="Delivered 512 microservices in JS and TS.",
        skills=[SkillGroup(name="Kubernetes & 10 years", skills=["Python", "Docker"])],
        experience=[],  # omitted exp-1
        consent="15 years Rust experience.",
    )
    errs = validate_tailored_cv(profile, evil_draft)
    joined = " | ".join(errs).lower()
    assert "kubernetes" in joined
    assert "512" in joined
    assert "javascript" in joined
    assert "typescript" in joined
    assert "rust" in joined
    assert "exp-1" in joined

    # 3. apply_tailored_cv must strip unowned "Docker" and restore omitted canonical experience
    safe_mat = apply_tailored_cv(profile, evil_draft)
    assert all("Docker" not in g.skills for g in safe_mat.skills)
    assert len(safe_mat.experience) == 1
    assert safe_mat.experience[0].id == "exp-1"


def test_extract_client_ip_trust_proxy_none_ignores_spoofed_headers() -> None:
    req = SimpleNamespace(
        headers={
            "x-envoy-external-address": "198.51.100.99",
            "x-forwarded-for": "1.1.1.1, 203.0.113.55",
        },
        client=SimpleNamespace(host="10.0.0.5"),
    )
    assert extract_client_ip(req, trust_proxy_mode="none") == "10.0.0.5"  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_api_security_headers_and_nested_schema_limits(client: AsyncClient) -> None:
    idx = await client.get("/")
    assert idx.status_code == 200
    assert idx.headers.get("x-content-type-options") == "nosniff"
    assert idx.headers.get("x-frame-options") == "SAMEORIGIN"

    bad_match = await client.post(
        "/api/offers/match",
        json={"skills": ["x" * 120], "role": "Dev", "limit": 10},
    )
    assert bad_match.status_code == 422


@pytest.mark.asyncio
async def test_gemini_provider_fails_over_fast_on_timeout() -> None:
    provider = GeminiLlmProvider(
        api_key="test-key",
        model="gemini-4-hydrogen",
        fallback_models=("gemini-3.8-flash",),
        timeout_seconds=2.0,
    )
    called: list[str] = []

    async def fake_call(model_name: str, _prompt: str) -> TailoredCvDraft | None:
        called.append(model_name)
        raise TimeoutError("simulated slow model")

    provider._call_single_model = fake_call  # type: ignore[method-assign]

    from app.schemas.offer import ParsedOffer
    from app.services.llm import LlmUnavailableError, MatchedEvidence

    with pytest.raises(LlmUnavailableError):
        await provider.draft_cv(
            profile=CandidateProfile(name="Anna", skills=["Python"]),
            offer=ParsedOffer(title="Python Dev", language="en", required_skills=["Python"]),
            evidence=MatchedEvidence(
                matched_skills=["Python"],
                secondary_skills=[],
                missing_skills=[],
                ranked_experience_highlights={},
                ranked_project_ids=[],
                ranked_project_highlights={},
            ),
            feedback=[],
            attempt=1,
        )
    assert called == ["gemini-4-hydrogen", "gemini-3.8-flash"]


def test_polish_verb_jest_and_diacritics_do_not_false_positive_in_skills_or_validator() -> None:
    pl_text = "Projekt jest napisany w Python i FastAPI. Jest to rozwiązanie dla gości (Gość)."
    extracted = extract_skills_from_text(pl_text)
    assert "Python" in extracted
    assert "FastAPI" in extracted
    assert "Jest" not in extracted
    assert "Go" not in extracted

    # Real capitalized Jest and Go mentions MUST still match
    tech_text = "Testy jednostkowe w Jest oraz mikroserwisy w Go."
    extracted_tech = extract_skills_from_text(tech_text)
    assert "Jest" in extracted_tech
    assert "Go" in extracted_tech

    # Validator must accept Polish "jest" without flagging Jest, and enforce target language + empty skills
    profile = CandidateProfile(name="Anna Nowak", skills=["Python", "FastAPI"])
    pl_draft = TailoredCvDraft(
        language="pl",
        headline="Python Developer",
        summary="Projekt jest oparty o Python i FastAPI.",
        skills=[SkillGroup(name="Core", skills=["Python", "FastAPI"])],
    )
    assert validate_tailored_cv(profile, pl_draft, expected_language="pl") == []
    lang_errs = validate_tailored_cv(profile, pl_draft, expected_language="en")
    assert any("language" in e.lower() for e in lang_errs)

    # apply_tailored_cv strips unowned skills even when profile.skills is empty
    empty_profile = CandidateProfile(name="Anna Nowak", skills=[])
    stripped_cv = apply_tailored_cv(empty_profile, pl_draft)
    assert stripped_cv.skills == []


def test_pdf_parser_enforces_all_schema_max_lengths_for_clean_roundtrip() -> None:
    many_links = "\n".join(f"https://github.com/user{i}/repo-{i}" for i in range(15))
    long_bullets = "\n".join(f"- {'Python FastAPI ' * 40} #{i}" for i in range(20))
    long_summary = "Podsumowanie:\n" + ("Doświadczenie w Python i FastAPI. " * 140)
    raw_cv = (
        f"Anna Nowak\nPython Developer\n{many_links}\n"
        f"{long_summary}\n"
        f"Doświadczenie:\n"
        f"Senior Dev · Acme (01.2022 - 01.2025)\n"
        f"{long_bullets}\n"
        f"Projekty:\n"
        f"{'SuperProjekt' * 20} · {'Opis projektu ' * 30}\n"
        f"{long_bullets}\n"
        f"Edukacja:\n"
        f"{'Politechnika ' * 25} · {'Inżynier ' * 20}, {'Informatyka ' * 20}\n"
        f"Języki:\n"
        f"Angielski ({'Bardzo zaawansowany C2 ' * 5})\n"
    )
    parsed = parse_cv_text(raw_cv, file_name="x" * 250 + ".pdf")
    # Must round-trip through full Pydantic validation without 422
    revalidated = CandidateProfile.model_validate(parsed.model_dump())
    assert len(revalidated.links) <= 10
    assert len(revalidated.summary) <= 3000
    assert len(revalidated.experience[0].highlights) <= 15
    assert all(len(h) <= 400 for h in revalidated.experience[0].highlights)
    assert len(revalidated.projects[0].highlights) <= 15
    assert all(len(h) <= 400 for h in revalidated.projects[0].highlights)


@pytest.mark.asyncio
async def test_sync_fetch_blocks_cross_host_redirect_before_following() -> None:
    import httpx

    from app.services.sync import _fetch_text

    visited: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        if request.url.host == "czyjesteldorado.pl":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        return httpx.Response(200, text="should never be reached")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
        with pytest.raises(ValueError, match="Blocked cross-host"):
            await _fetch_text(
                mock_client,
                "https://czyjesteldorado.pl/sitemap.xml",
                allowed_host="czyjesteldorado.pl",
            )
    assert visited == ["https://czyjesteldorado.pl/sitemap.xml"]


