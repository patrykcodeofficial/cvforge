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
                    "Rozwijałem aplikację webową w React oraz integracje z backendem low-code.",
                ],
            )
        ],
        projects=[
            TailoredProjectItem(
                id="jobnow",
                highlights=[
                    "Lokalna baza ok. 15 tys. ofert synchronizowana automatycznie w tle (SQLite).",
                    "Dopasowanie ofert do umiejętności z profilu i ranking najlepiej pasujących.",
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
    assert fallback.phone is None
    assert fallback.experience[0].id == "qasttor"
    assert fallback.experience[0].role == "Full-Stack Low-Code Developer (React + Xano)"
    assert fallback.experience[0].location_en == "Remote"
    assert fallback.education[0].degree_en == "Bachelor's studies (canceled, 5 semesters)"
    assert "Xano" not in fallback.summary
    assert "Xano" not in fallback.skills
    assert len(fallback.projects[0].highlights) == 3
    assert len(fallback.projects[0].highlights_en) == 3


def test_english_cv_translates_polish_experience_location_to_remote() -> None:
    profile = get_demo_profile()
    draft_null_loc = TailoredCvDraft(
        language="en",
        headline="Fullstack Developer · React, TypeScript, Python",
        summary="I build web applications in React, TypeScript, and Python with MCP integrations.",
        skills=[SkillGroup(name="Backend & Frontend", skills=["React", "TypeScript", "Python", "FastAPI", "MCP"])],
        experience=[
            TailoredExperienceItem(
                id="qasttor",
                location=None,
                highlights=["Built MCP servers connecting the application with AI models."],
            )
        ],
        projects=[
            TailoredProjectItem(
                id="jobnow",
                highlights=["Built a local SQLite database of ~15k job offers synced automatically in the background."],
            )
        ],
    )
    assert validate_tailored_cv(profile, draft_null_loc, expected_language="en") == []
    cv_null = apply_tailored_cv(profile, draft_null_loc)
    assert cv_null.basics.phone is None
    assert cv_null.experience[0].location == "Remote"
    assert cv_null.education[0].degree == "Bachelor's studies (canceled, 5 semesters)"

    # Even if an LLM echoes Polish "zdalnie" on an English draft, materialization translates it to "Remote"
    draft_pl_loc = draft_null_loc.model_copy(
        update={
            "experience": [
                TailoredExperienceItem(
                    id="qasttor",
                    location="zdalnie",
                    highlights=["Built MCP servers connecting the application with AI models."],
                )
            ]
        }
    )
    cv_pl_loc = apply_tailored_cv(profile, draft_pl_loc)
    assert cv_pl_loc.experience[0].location == "Remote"


def test_application_message_validated_strictly_and_materialized() -> None:
    profile = get_demo_profile()
    clean_draft = _valid_draft().model_copy(
        update={
            "application_message": (
                "Dzień dobry, przesyłam CV na stanowisko Fullstack Developer. "
                "Na co dzień pracuję z React, TypeScript, Python i FastAPI oraz rozwijam narzędzia oparte o MCP."
            )
        }
    )
    assert validate_tailored_cv(profile, clean_draft) == []
    cv = apply_tailored_cv(profile, clean_draft)
    assert cv.application_message is not None
    assert "MCP" in cv.application_message

    hallucinated_msg = _valid_draft().model_copy(
        update={
            "application_message": (
                "Jestem pasjonatem programowania z 4 latami doświadczenia w Dockerze i Kubernetes."
            )
        }
    )
    errors = validate_tailored_cv(profile, hallucinated_msg)
    assert any("application_message:" in e and "docker" in e for e in errors)
    assert any("application_message:" in e and "kubernetes" in e for e in errors)
    assert any("application_message:" in e and '"4"' in e for e in errors)
    assert any("application_message:" in e and "pasjonat" in e for e in errors)


def test_validator_rejects_omitted_projects_and_materializer_preserves_highlights_and_projects() -> None:
    profile = get_demo_profile()
    sparse_draft = _valid_draft().model_copy(
        update={
            "experience": [TailoredExperienceItem(id="qasttor", highlights=[])],
            "projects": [],
        }
    )
    errors = validate_tailored_cv(profile, sparse_draft)
    assert any('experience "qasttor": 0 highlights' in e for e in errors)
    assert any('projects: "jobnow" is missing' in e for e in errors)

    # Even on final-attempt materialization, never wipe out verified experience bullets or projects
    mat = apply_tailored_cv(profile, sparse_draft, clamp_highlights=True)
    assert len(mat.experience[0].highlights) == 3
    assert len(mat.projects) == 1
    assert mat.projects[0].id == "jobnow"
    assert len(mat.projects[0].highlights) == 3
