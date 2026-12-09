"""Unit tests proving strict deterministic zero-hallucination CV validation."""

from __future__ import annotations

from app.db.seed import get_demo_profile
from app.schemas.cv import (
    SkillGroup,
    TailoredCvDraft,
    TailoredExperienceItem,
    TailoredProjectItem,
)
from app.services.validator import apply_tailored_cv, validate_tailored_cv


def _valid_draft() -> TailoredCvDraft:
    return TailoredCvDraft(
        language="pl",
        headline="Junior Full-Stack & AI Developer · React, TypeScript, Python",
        summary=(
            "Junior Full-Stack & AI Developer z praktycznym doświadczeniem w React, TypeScript "
            "i Python oraz projektowym w FastAPI i PostgreSQL."
        ),
        skills=[
            SkillGroup(name="Backend i Frontend", skills=["React", "TypeScript", "Python", "FastAPI"]),
            SkillGroup(name="Bazy danych i narzędzia", skills=["Tailwind CSS", "PostgreSQL", "REST API", "MCP", "Git"]),
        ],
        experience=[
            TailoredExperienceItem(
                id="exp-studio-cyfrowe",
                highlights=[
                    "Budowa modularnych komponentów UI w React, TypeScript i Tailwind CSS dla panelu klienta SaaS.",
                    "Integracja widoków z backendem przez REST API i optymalizacja renderowania list (-28% czasu ładowania).",
                ],
            )
        ],
        projects=[
            TailoredProjectItem(
                id="proj-jobnow",
                highlights=[
                    "Backend w Python, FastAPI i PostgreSQL z serwerem MCP do strukturalnego dopasowywania profilu do ogłoszeń.",
                ],
            )
        ],
    )


def test_valid_draft_passes_with_zero_violations() -> None:
    profile = get_demo_profile()
    draft = _valid_draft()
    assert validate_tailored_cv(profile, draft) == []

    materialized = apply_tailored_cv(profile, draft)
    assert materialized.basics.name == "Patryk Kowalski"
    assert materialized.experience[0].company == "Studio Cyfrowe"
    assert materialized.projects[0].name == "JobNow"


def test_skill_aliases_normalize_and_preserve_profile_spelling() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "skills": [
                SkillGroup(name="Core", skills=["React.js", "ts", "postgres", "Python"]),
            ]
        }
    )
    assert validate_tailored_cv(profile, draft) == []
    materialized = apply_tailored_cv(profile, draft)
    assert materialized.skills[0].skills == ["React", "TypeScript", "PostgreSQL", "Python"]


def test_rejects_invented_skill() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "skills": [
                SkillGroup(name="Core", skills=["React", "Kubernetes"]),
            ]
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any("Kubernetes" in err and "not in the candidate profile" in err for err in errors)


def test_rejects_duplicate_skill() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "skills": [
                SkillGroup(name="Core", skills=["React", "React.js"]),
            ]
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any("listed twice" in err for err in errors)


def test_rejects_unknown_experience_and_project_ids() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "experience": [
                TailoredExperienceItem(id="exp-studio-cyfrowe", highlights=["Praca w React."]),
                TailoredExperienceItem(id="exp-invented-google", highlights=["Praca w Python."]),
            ],
            "projects": [
                TailoredProjectItem(id="proj-fake", highlights=["Projekt w FastAPI."]),
            ],
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any('experience: unknown id "exp-invented-google"' in err for err in errors)
    assert any('projects: unknown id "proj-fake"' in err for err in errors)


def test_rejects_missing_profile_experience_entry() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(update={"experience": []})
    errors = validate_tailored_cv(profile, draft)
    assert any('experience: "exp-studio-cyfrowe" is missing' in err for err in errors)


def test_rejects_excess_highlights_beyond_profile_count() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "experience": [
                TailoredExperienceItem(
                    id="exp-studio-cyfrowe",
                    highlights=[
                        "Budowa komponentów w React.",
                        "Integracja REST API.",
                        "Trzeci zmyślony punkt poza profilem.",
                    ],
                )
            ]
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any("3 highlights, allowed 1-2" in err for err in errors)


def test_rejects_invented_numbers_and_unowned_technologies_in_prose() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "summary": (
                "Developer z 7 latami doświadczenia w Kubernetes oraz React "
                "zwiększający wydajność o 95%."
            )
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any('number "7"' in err for err in errors)
    assert any('number "95"' in err for err in errors)
    assert any('technology "kubernetes"' in err for err in errors)


def test_rejects_generic_ai_buzzwords() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "summary": "Passionate results-driven developer working with React and Python.",
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any("passionate" in err for err in errors)
    assert any("results-driven" in err for err in errors)


def test_rejects_meta_tailoring_skill_group_labels() -> None:
    profile = get_demo_profile()
    draft_pl = _valid_draft().model_copy(
        update={
            "skills": [
                SkillGroup(name="Dopasowane do oferty", skills=["Python", "FastAPI"]),
                SkillGroup(name="Pozostałe", skills=["React"]),
            ]
        }
    )
    errors_pl = validate_tailored_cv(profile, draft_pl)
    assert any("Dopasowane do oferty" in err for err in errors_pl)

    draft_en = _valid_draft().model_copy(
        update={
            "language": "en",
            "skills": [
                SkillGroup(name="Core / Matched", skills=["Python", "FastAPI"]),
            ],
        }
    )
    errors_en = validate_tailored_cv(profile, draft_en)
    assert any("Core / Matched" in err for err in errors_en)


def test_validator_catches_polish_inflected_tech_and_meta_prose_and_cefr_digits() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "summary": (
                "Swoje doświadczenie dopasowane do oferty wykorzystuję od 2 lat "
                "przy wdrażaniu usług w Dockerze i mikroserwisów w Javie."
            )
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any('technology "docker"' in err for err in errors)
    assert any('technology "java"' in err for err in errors)
    assert any('number "2"' in err for err in errors)
    assert any("dopasowane do oferty" in err for err in errors)


def test_apply_tailored_cv_clamps_oversized_fields_without_crashing() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "headline": "A" * 350,
            "consent": "C" * 800,
            "skills": [SkillGroup(name=f"G{i}", skills=["Python"]) for i in range(15)],
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any("headline:" in e for e in errors)
    assert any("consent:" in e for e in errors)
    assert any("groups, allowed at most 12" in e for e in errors)

    # Defensive materialization never raises ValidationError
    cv = apply_tailored_cv(profile, draft)
    assert len(cv.headline) == 240
    assert cv.consent is not None and len(cv.consent) == 600
    assert len(cv.skills) <= 12
