"""Regression tests for implied skills, noise filtering, monotonic ranking, and seniority alignment."""

from __future__ import annotations

import pytest

from app.db.models import JobOfferModel
from app.db.session import DatabaseManager
from app.schemas.cv import (
    SkillGroup,
    TailoredCvDraft,
    TailoredExperienceItem,
    TailoredProjectItem,
)
from app.schemas.offer import OfferMatchRequest
from app.schemas.profile import CandidateProfile, ExperienceEntry, ProjectEntry
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.matching import match_job_offers
from app.services.skills import expand_implied_skills
from app.services.validator import validate_tailored_cv


def test_implied_skills_expansion_does_not_relax_cv_validator() -> None:
    """Implied skills boost job matching ONLY; CV validator must still reject unowned implied skills."""
    expanded = expand_implied_skills(["PostgreSQL", "TypeScript", "FastAPI", "Next.js"])
    assert "sql" in expanded
    assert "javascript" in expanded
    assert "python" in expanded
    assert "rest api" in expanded
    assert "react" in expanded

    # Explicit fixture has PostgreSQL, TypeScript, FastAPI, MCP — NOT SQL or JavaScript
    profile = CandidateProfile(
        name="Jan Testowy",
        role="Junior Full-Stack & AI Developer",
        skills=["React", "TypeScript", "Python", "FastAPI", "PostgreSQL", "MCP"],
        experience=[
            ExperienceEntry(
                id="exp-test",
                role="Frontend Developer",
                company="Test Studio",
                start="2025-06",
                end="2025-09",
                highlights=["Budowałem komponenty UI w React i TypeScript."],
            )
        ],
        projects=[
            ProjectEntry(
                id="proj-test",
                name="TestApp",
                description="Backend w Python i FastAPI",
                highlights=["Zbudowałem backend w Python, FastAPI i PostgreSQL z serwerem MCP."],
            )
        ],
    )
    draft_with_implied_skills = TailoredCvDraft(
        language="pl",
        headline="Junior Full-Stack & AI Developer",
        summary="Tworzę aplikacje w React i Python.",
        skills=[
            SkillGroup(name="Core", skills=["React", "SQL", "JavaScript"]),
        ],
        experience=[
            TailoredExperienceItem(
                id="exp-test",
                highlights=["Budowałem komponenty UI w React i TypeScript."],
            )
        ],
        projects=[
            TailoredProjectItem(
                id="proj-test",
                highlights=["Zbudowałem backend w Python, FastAPI i PostgreSQL z serwerem MCP."],
            )
        ],
    )
    violations = validate_tailored_cv(profile, draft_with_implied_skills)
    assert any('"SQL" is not in the candidate profile' in v for v in violations)
    assert any('"JavaScript" is not in the candidate profile' in v for v in violations)


@pytest.mark.asyncio
async def test_implied_skills_and_noise_filtering_in_offer_matching(tmp_path) -> None:
    """PostgreSQL->SQL, TypeScript->JavaScript, FastAPI->Python+REST API, Next.js->React; ignore HR noise."""
    db_file = tmp_path / "implied_match.db"
    manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    embedder = LocalHashEmbeddingProvider()
    await manager.init_schema()

    try:
        async with manager.session_factory() as session:
            offer = JobOfferModel(
                slug="real-board-fullstack-noisy",
                title="Junior Full-Stack Developer",
                company="RealBoard Sp. z o.o.",
                city="Warszawa",
                work_mode="Zdalnie",
                salary="10 000 – 13 000 PLN",
                seniority="junior",
                language="pl",
                keywords=[
                    "React",
                    "JavaScript",
                    "Python",
                    "REST API",
                    "SQL",
                    "Agile",
                    "Scrum",
                    "Jira",
                    "English",
                    "B2B",
                    "Remote",
                    "Communication",
                ],
                description="Full-stack web app using React, JavaScript, Python, REST API, SQL.",
                url="https://example.pl/praca/1",
                embedding=embedder.embed_sync("Junior Full-Stack Developer React JavaScript Python REST API SQL"),
            )
            session.add(offer)
            await session.commit()

            resp = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Junior Full-Stack Developer",
                    skills=["Next.js", "TypeScript", "FastAPI", "PostgreSQL"],
                    limit=5,
                ),
                embedder=embedder,
            )

        assert len(resp.matches) == 1
        top = resp.matches[0]
        assert set(top.matched_skills) == {"React", "JavaScript", "Python", "REST API", "SQL"}
        assert top.missing_skills == []
        assert top.skill_score == 1.0
        assert top.match_pct == 100
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_monotonic_match_pct_and_zero_match_never_outranks_matched_offer(tmp_path) -> None:
    """A 0-skill-match Senior Fullstack (.NET/Angular) offer must NEVER outrank >=1-match offers."""
    db_file = tmp_path / "monotonic_match.db"
    manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    embedder = LocalHashEmbeddingProvider()
    await manager.init_schema()

    try:
        async with manager.session_factory() as session:
            offers = [
                JobOfferModel(
                    slug="senior-fullstack-dotnet-angular",
                    title="Senior Fullstack Developer (.NET & Angular)",
                    company="LegacyCorp",
                    city="Warszawa",
                    work_mode="Hybryda",
                    salary="22 000 – 28 000 PLN",
                    seniority="senior",
                    language="en",
                    keywords=[".NET", "C#", "Angular", "Azure", "Agile", "Scrum"],
                    description="Senior Fullstack Developer building enterprise .NET and Angular applications.",
                    url="https://example.pl/praca/10",
                    embedding=embedder.embed_sync(
                        "Senior Fullstack Developer .NET Angular C# Azure enterprise web"
                    ),
                ),
                JobOfferModel(
                    slug="devops-mid-python-git",
                    title="DevOps Engineer",
                    company="CloudOps",
                    city="Kraków",
                    work_mode="Zdalnie",
                    salary="14 000 – 18 000 PLN",
                    seniority="mid",
                    language="en",
                    keywords=["Docker", "Kubernetes", "AWS", "Terraform", "Python", "Git", "Linux", "CI/CD"],
                    description="DevOps Engineer automating pipelines with Python, Git, Docker, Kubernetes.",
                    url="https://example.pl/praca/11",
                    embedding=embedder.embed_sync("DevOps Engineer Docker Kubernetes AWS Terraform Python Git"),
                ),
                JobOfferModel(
                    slug="junior-fullstack-react-python",
                    title="Junior Full-Stack Developer (React / Python)",
                    company="ProductLab",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="9 500 – 13 000 PLN",
                    seniority="junior",
                    language="pl",
                    keywords=["React", "JavaScript", "Python", "SQL", "Docker", "Kubernetes", "English", "B2B"],
                    description="Junior Full-Stack Developer building React and Python apps with SQL.",
                    url="https://example.pl/praca/12",
                    embedding=embedder.embed_sync("Junior Full-Stack Developer React JavaScript Python SQL"),
                ),
                JobOfferModel(
                    slug="generic-developer-zero-match",
                    title="Junior Developer (SAP / ABAP)",
                    company="ErpCo",
                    city="Gdańsk",
                    work_mode="Hybryda",
                    salary="8 000 – 10 000 PLN",
                    seniority="junior",
                    language="pl",
                    keywords=["SAP", "ABAP", "Fiori", "HANA"],
                    description="Junior Developer working on SAP ABAP modules.",
                    url="https://example.pl/praca/13",
                    embedding=embedder.embed_sync("Junior Developer SAP ABAP Fiori HANA"),
                ),
            ]
            session.add_all(offers)
            await session.commit()

            resp = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Junior Full-Stack & AI Developer",
                    skills=[
                        "React",
                        "TypeScript",
                        "Tailwind CSS",
                        "Python",
                        "FastAPI",
                        "PostgreSQL",
                        "REST API",
                        "MCP",
                        "Git",
                    ],
                    limit=10,
                ),
                embedder=embedder,
            )

        assert len(resp.matches) == 4
        # Strictly non-increasing match_pct top-to-bottom
        pcts = [m.match_pct for m in resp.matches]
        assert pcts == sorted(pcts, reverse=True), f"Non-monotonic match_pct list: {pcts}"

        by_slug = {m.offer.slug: m for m in resp.matches}
        slugs_ordered = [m.offer.slug for m in resp.matches]

        assert slugs_ordered[0] == "junior-fullstack-react-python"
        assert slugs_ordered.index("devops-mid-python-git") < slugs_ordered.index(
            "senior-fullstack-dotnet-angular"
        )
        assert slugs_ordered.index("devops-mid-python-git") < slugs_ordered.index(
            "generic-developer-zero-match"
        )
        # Zero-match offers stay capped low and have no false matched skills
        assert by_slug["senior-fullstack-dotnet-angular"].matched_skills == []
        assert by_slug["senior-fullstack-dotnet-angular"].match_pct <= 12
        assert by_slug["generic-developer-zero-match"].matched_skills == []
        assert by_slug["generic-developer-zero-match"].match_pct <= 12
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_seniority_alignment_ranks_junior_and_mid_above_senior_for_junior_candidate(tmp_path) -> None:
    """Junior candidate must rank Junior > Mid > Senior when skill overlap is identical."""
    db_file = tmp_path / "seniority_match.db"
    manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    embedder = LocalHashEmbeddingProvider()
    await manager.init_schema()

    try:
        async with manager.session_factory() as session:
            common_kw = ["Python", "PostgreSQL", "Docker", "Kubernetes", "AWS", "Kafka"]
            common_emb = embedder.embed_sync("Python PostgreSQL Docker Kubernetes AWS Kafka Backend")
            offers = [
                JobOfferModel(
                    slug="offer-senior",
                    title="Senior Python Backend Engineer",
                    company="Alpha",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="22 000 – 28 000 PLN",
                    seniority="senior",
                    language="en",
                    keywords=common_kw,
                    description="Backend services in Python and PostgreSQL.",
                    url="https://example.pl/praca/21",
                    embedding=common_emb,
                ),
                JobOfferModel(
                    slug="offer-mid",
                    title="Mid Python Backend Engineer",
                    company="Beta",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="14 000 – 18 000 PLN",
                    seniority="mid",
                    language="en",
                    keywords=common_kw,
                    description="Backend services in Python and PostgreSQL.",
                    url="https://example.pl/praca/22",
                    embedding=common_emb,
                ),
                JobOfferModel(
                    slug="offer-junior",
                    title="Junior Python Backend Engineer",
                    company="Gamma",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="9 000 – 12 000 PLN",
                    seniority="junior",
                    language="en",
                    keywords=common_kw,
                    description="Backend services in Python and PostgreSQL.",
                    url="https://example.pl/praca/23",
                    embedding=common_emb,
                ),
            ]
            session.add_all(offers)
            await session.commit()

            resp = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Junior Backend Developer",
                    skills=["Python", "PostgreSQL", "FastAPI"],
                    limit=5,
                ),
                embedder=embedder,
            )

        ordered = [m.offer.slug for m in resp.matches]
        assert ordered == ["offer-junior", "offer-mid", "offer-senior"]
        assert resp.matches[0].match_pct > resp.matches[1].match_pct > resp.matches[2].match_pct
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_sparse_keywords_enriched_from_title_and_dense_tags_scored_fairly(tmp_path) -> None:
    """Sparse noise-only keywords enrich from title; 10-tag offers give fair credit for 4+ core matches."""
    db_file = tmp_path / "sparse_dense.db"
    manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    embedder = LocalHashEmbeddingProvider()
    await manager.init_schema()

    try:
        async with manager.session_factory() as session:
            offers = [
                JobOfferModel(
                    slug="sparse-noisy-title-python-fastapi",
                    title="Junior Python & FastAPI Developer",
                    company="SparseCo",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="10 000 – 12 000 PLN",
                    seniority="junior",
                    language="en",
                    keywords=["Agile", "English", "Remote"],
                    description="Build APIs with Python and FastAPI.",
                    url="https://example.pl/praca/31",
                    embedding=embedder.embed_sync("Junior Python FastAPI Developer"),
                ),
                JobOfferModel(
                    slug="dense-10-tag-offer",
                    title="Full-Stack Developer",
                    company="DenseCo",
                    city="Kraków",
                    work_mode="Zdalnie",
                    salary="12 000 – 16 000 PLN",
                    seniority="mid",
                    language="en",
                    keywords=[
                        "React",
                        "TypeScript",
                        "Python",
                        "FastAPI",
                        "Docker",
                        "Kubernetes",
                        "Terraform",
                        "Kafka",
                        "Redis",
                        "AWS",
                        "Scrum",
                        "Jira",
                    ],
                    description="Modern full-stack platform.",
                    url="https://example.pl/praca/32",
                    embedding=embedder.embed_sync("Full-Stack React TypeScript Python FastAPI"),
                ),
            ]
            session.add_all(offers)
            await session.commit()

            resp = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Junior Full-Stack Developer",
                    skills=["React", "TypeScript", "Python", "FastAPI"],
                    limit=5,
                ),
                embedder=embedder,
            )

        by_slug = {m.offer.slug: m for m in resp.matches}
        sparse = by_slug["sparse-noisy-title-python-fastapi"]
        assert set(sparse.matched_skills) == {"Python", "FastAPI"}
        assert sparse.missing_skills == []
        assert sparse.match_pct == 100

        dense = by_slug["dense-10-tag-offer"]
        assert len(dense.matched_skills) == 4
        # 4/10 tech tags (excluding Scrum & Jira noise) -> 0.55*(4/5) + 0.45*(4/10) = 0.62
        assert dense.skill_score == pytest.approx(0.62, abs=0.01)
        assert "Scrum" not in dense.missing_skills
        assert "Jira" not in dense.missing_skills
    finally:
        await manager.dispose()


@pytest.mark.asyncio
async def test_seniorities_filter_handles_intern_and_mislabeled_senior_titles(tmp_path) -> None:
    """Junior+Mid filter keeps intern/junior/mid and rejects Senior titles even if seniority field says 'mid'."""
    db_file = tmp_path / "seniorities_filter.db"
    manager = DatabaseManager(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    embedder = LocalHashEmbeddingProvider()
    await manager.init_schema()

    try:
        async with manager.session_factory() as session:
            offers = [
                JobOfferModel(
                    slug="intern-python",
                    title="Python Intern",
                    company="StartCo",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="6 000 PLN",
                    seniority="intern",
                    language="pl",
                    keywords=["Python", "FastAPI"],
                    description="Python FastAPI internship.",
                    url="https://example.pl/praca/101",
                    embedding=embedder.embed_sync("Python FastAPI Intern"),
                ),
                JobOfferModel(
                    slug="mid-python",
                    title="Python Developer",
                    company="MidCo",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="14 000 PLN",
                    seniority="mid",
                    language="pl",
                    keywords=["Python", "FastAPI"],
                    description="Mid Python FastAPI role.",
                    url="https://example.pl/praca/102",
                    embedding=embedder.embed_sync("Python FastAPI Developer"),
                ),
                JobOfferModel(
                    slug="mislabeled-senior-python",
                    title="Senior Python Developer",
                    company="SeniorCo",
                    city="Warszawa",
                    work_mode="Zdalnie",
                    salary="22 000 PLN",
                    seniority="mid",  # JSON-LD default bug simulation
                    language="en",
                    keywords=["Python", "FastAPI"],
                    description="Senior Python FastAPI role.",
                    url="https://example.pl/praca/103",
                    embedding=embedder.embed_sync("Senior Python FastAPI Developer"),
                ),
            ]
            session.add_all(offers)
            await session.commit()

            jm = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Fullstack Developer",
                    skills=["Python", "FastAPI"],
                    seniorities=["junior", "mid"],
                    limit=10,
                ),
                embedder=embedder,
            )
            assert {m.offer.slug for m in jm.matches} == {"intern-python", "mid-python"}

            junior_only = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Fullstack Developer",
                    skills=["Python", "FastAPI"],
                    seniorities=["junior"],
                    limit=10,
                ),
                embedder=embedder,
            )
            assert [m.offer.slug for m in junior_only.matches] == ["intern-python"]

            all_three = await match_job_offers(
                session=session,
                request=OfferMatchRequest(
                    role="Fullstack Developer",
                    skills=["Python", "FastAPI"],
                    seniorities=["junior", "mid", "senior"],
                    limit=10,
                ),
                embedder=embedder,
            )
            assert len(all_three.matches) == 3
    finally:
        await manager.dispose()
