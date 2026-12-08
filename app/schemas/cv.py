"""Pydantic schemas for tailored CV drafting, verification, and rendering."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.profile import (
    CandidateProfile,
    EducationEntry,
    ExperienceEntry,
    LanguageEntry,
    ProjectEntry,
)

CvLanguage = Literal["pl", "en"]
RequestedLanguage = Literal["auto", "pl", "en"]


class SkillGroup(BaseModel):
    name: str = Field(..., min_length=1)
    skills: list[str] = Field(..., min_length=1)


class TailoredExperienceItem(BaseModel):
    id: str = Field(..., min_length=1)
    highlights: list[str] = Field(default_factory=list)
    location: str | None = None


class TailoredProjectItem(BaseModel):
    id: str = Field(..., min_length=1)
    highlights: list[str] = Field(default_factory=list)
    description: str | None = None


class EducationTranslation(BaseModel):
    institution: str | None = None
    degree: str = Field(..., min_length=1)
    field: str | None = None


class LanguageTranslation(BaseModel):
    name: str = Field(..., min_length=1)
    level: str = Field(..., min_length=1)


class TailoredCvDraft(BaseModel):
    """Structured output produced by the LLM / deterministic drafter and validated strictly."""

    language: CvLanguage
    headline: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    skills: list[SkillGroup] = Field(default_factory=list)
    experience: list[TailoredExperienceItem] = Field(default_factory=list)
    projects: list[TailoredProjectItem] = Field(default_factory=list)
    education: list[EducationTranslation] | None = None
    languages: list[LanguageTranslation] | None = None
    consent: str | None = None


class CvBasics(BaseModel):
    name: str
    email: str = ""
    phone: str | None = None
    location: str | None = None
    links: list[dict[str, str]] = Field(default_factory=list)


class CvContent(BaseModel):
    """Fully materialized CV content after applying a validated draft to the canonical profile."""

    language: CvLanguage
    basics: CvBasics
    headline: str
    summary: str
    skills: list[SkillGroup]
    experience: list[ExperienceEntry]
    projects: list[ProjectEntry]
    education: list[EducationEntry]
    languages: list[LanguageEntry]
    consent: str | None = None


class CvGenerateRequest(BaseModel):
    profile: CandidateProfile
    offer_id: int | None = None
    offer_text: str = Field(default="", max_length=20000)
    language: RequestedLanguage = "auto"


class CvGenerateResponse(BaseModel):
    run_id: str
    language: CvLanguage
    verified: bool
    fits_one_page: bool
    page_fill: float
    attempts: int
    provider: str
    latency_ms: int
    validation_errors: list[str] = Field(default_factory=list)
    cv: CvContent
    html: str
