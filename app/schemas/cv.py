"""Pydantic schemas for tailored CV drafting, verification, and rendering."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.profile import (
    CandidateProfile,
    EducationEntry,
    ExperienceEntry,
    LanguageEntry,
    LinkEntry,
    ProjectEntry,
)

CvLanguage = Literal["pl", "en"]
RequestedLanguage = Literal["auto", "pl", "en"]
CvSkillStr = Annotated[str, StringConstraints(max_length=64)]


class SkillGroup(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    skills: list[CvSkillStr] = Field(..., min_length=1, max_length=60)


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
    application_message: str | None = None


class CvBasics(BaseModel):
    name: str = Field(..., max_length=160)
    email: str = Field(default="", max_length=160)
    phone: str | None = Field(default=None, max_length=40)
    location: str | None = Field(default=None, max_length=120)
    links: list[LinkEntry] = Field(default_factory=list, max_length=10)


class CvContent(BaseModel):
    """Fully materialized CV content after applying a validated draft to the canonical profile."""

    language: CvLanguage
    basics: CvBasics
    headline: str = Field(..., max_length=240)
    summary: str = Field(..., max_length=3000)
    skills: list[SkillGroup] = Field(..., max_length=12)
    experience: list[ExperienceEntry] = Field(..., max_length=25)
    projects: list[ProjectEntry] = Field(..., max_length=20)
    education: list[EducationEntry] = Field(..., max_length=10)
    languages: list[LanguageEntry] = Field(..., max_length=10)
    consent: str | None = Field(default=None, max_length=600)
    application_message: str | None = Field(default=None, max_length=1200)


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


class CvUpdateRequest(BaseModel):
    """User-edited CV payload persisted before server-side A4 PDF export."""

    cv: CvContent


class CvUpdateResponse(BaseModel):
    run_id: str
    fits_one_page: bool
    page_fill: float
    cv: CvContent
    html: str
