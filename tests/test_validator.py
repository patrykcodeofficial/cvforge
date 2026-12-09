"""Unit tests proving strict deterministic zero-hallucination CV validation."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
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
        headline="Fullstack Developer · React, TypeScript, Python, MCP",
        summary=(
            "Tworzę aplikacje webowe w React, TypeScript i Python ze szczególnym "
            "naciskiem na serwery MCP, FastAPI oraz integracje AI."
        ),
        skills=[
            SkillGroup(name="Backend i AI", skills=["Python", "FastAPI", "SQLite", "REST API", "MCP", "AI/LLM"]),
            SkillGroup(name="Frontend i narzędzia", skills=["React", "TypeScript", "JavaScript", "Git", "GitHub Actions"]),
        ],
        experience=[
            TailoredExperienceItem(
                id="qasttor",
                highlights=[
                    "Budowałem serwery MCP łączące aplikację z modelami AI.",
                    "Tworzyłem integracje AI w aplikacji webowej.",
                    "Rozwijałem frontend w React z backendem na platformie no-code Xano.",
                ],
            )
        ],
        projects=[
            TailoredProjectItem(
                id="jobnow",
                highlights=[
                    "Lokalna baza ok. 15 tys. ofert synchronizowana automatycznie w tle (SQLite).",
                    "Dwie wersje: TypeScript (Node.js) i Python (FastAPI); testy i CI w GitHub Actions.",
                ],
            )
        ],
    )


def test_valid_draft_passes_with_zero_violations() -> None:
    profile = get_demo_profile()
    draft = _valid_draft()
    assert validate_tailored_cv(profile, draft) == []

    materialized = apply_tailored_cv(profile, draft)
    assert materialized.basics.name == "Patryk Mikołajczak"
    assert materialized.experience[0].company == "Qasttor"
    assert materialized.projects[0].name == "JobNow"


def test_skill_aliases_normalize_and_preserve_profile_spelling() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "skills": [
                SkillGroup(name="Core", skills=["React.js", "ts", "js", "genai", "Python"]),
            ]
        }
    )
    assert validate_tailored_cv(profile, draft) == []
    materialized = apply_tailored_cv(profile, draft)
    assert materialized.skills[0].skills == ["React", "TypeScript", "JavaScript", "AI/LLM", "Python"]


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
                TailoredExperienceItem(id="qasttor", highlights=["Praca w React."]),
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
    assert any('experience: "qasttor" is missing' in err for err in errors)


def test_rejects_excess_highlights_beyond_profile_count() -> None:
    profile = get_demo_profile()
    draft = _valid_draft().model_copy(
        update={
            "experience": [
                TailoredExperienceItem(
                    id="qasttor",
                    highlights=[
                        "Budowałem serwery MCP.",
                        "Tworzyłem integracje AI.",
                        "Rozwijałem frontend w React.",
                        "Czwarty zmyślony punkt poza profilem.",
                    ],
                )
            ]
        }
    )
    errors = validate_tailored_cv(profile, draft)
    assert any("4 highlights, allowed 1-3" in err for err in errors)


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


def test_demo_profile_loads_jobnow_config_json_and_deduplicates_skills(tmp_path: Path) -> None:
    cfg_file = tmp_path / "profile.json"
    cfg_file.write_text(
        json.dumps(
            {
                "basics": {
                    "name": "Patryk Mikołajczak",
                    "headline": "Fullstack Developer (React, TypeScript, Python, AI)",
                    "email": "patrykcodegh@example.com",
                    "links": [{"label": "GitHub", "url": "https://github.com/patrykcodeofficial"}],
                },
                "summary": "Buduję aplikacje webowe i serwery MCP.",
                "skills": [
                    "TypeScript",
                    "HTML",
                    "CSS",
                    "REST API",
                    "RESTful API",
                    "GenAI",
                    "LLM",
                    "MCP",
                ],
                "experience": [
                    {
                        "id": "qasttor",
                        "role": "Fullstack Developer",
                        "company": "Qasttor",
                        "location": "zdalnie",
                        "start": "2025-06",
                        "end": "2025-09",
                        "highlights": ["Budowałem serwery MCP."],
                    }
                ],
                "projects": [
                    {
                        "id": "jobnow",
                        "name": "JobNow",
                        "description": "Serwer MCP do ofert IT.",
                        "url": "https://github.com/patrykcodeofficial/job-now",
                        "highlights": ["Lokalna baza SQLite."],
                    }
                ],
                "education": [
                    {
                        "institution": "Akademia Vizja, Warszawa",
                        "degree": "Studia I stopnia",
                        "field": "Informatyka",
                        "start": "2023-10",
                        "end": "2026-06",
                    }
                ],
                "languages": [
                    {"name": "polski", "level": "ojczysty"},
                    {"name": "angielski", "level": "B2"},
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = get_demo_profile(Settings(demo_profile_path=str(cfg_file)))
    assert loaded.name == "Patryk Mikołajczak"
    assert loaded.file_name == "Patryk_Mikolajczak_CV.pdf"
    assert loaded.skills == ["TypeScript", "HTML/CSS", "REST API", "AI/LLM", "MCP"]
    assert loaded.experience[0].dates_display == "06.2025 – 09.2025"
    assert loaded.education[0].dates_display == "10.2023 – 06.2026"
    assert loaded.projects[0].description == "Serwer MCP do ofert IT"
    assert loaded.languages[0].name_en == "Polish"
    assert loaded.languages[0].level_en == "native"

    # Missing file falls back cleanly to built-in default profile
    fallback = get_demo_profile(Settings(demo_profile_path=str(tmp_path / "missing.json")))
    assert fallback.name == "Patryk Mikołajczak"
    assert fallback.experience[0].id == "qasttor"
