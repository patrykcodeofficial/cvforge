"""Pydantic schemas for candidate profiles."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LinkEntry(BaseModel):
    label: str = ""
    url: str


class ExperienceEntry(BaseModel):
    id: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    company: str = ""
    location: str | None = None
    start: str = ""  # YYYY-MM or display date like 06.2025
    end: str | None = None  # YYYY-MM or None for present
    dates_display: str | None = None
    highlights: list[str] = Field(default_factory=list)
    highlights_en: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = ""
    description_en: str | None = None
    url: str | None = None
    dates: str | None = None
    highlights: list[str] = Field(default_factory=list)
    highlights_en: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    institution: str = Field(..., min_length=1)
    institution_en: str | None = None
    degree: str = ""
    degree_en: str | None = None
    field: str | None = None
    field_en: str | None = None
    start: str = ""
    end: str | None = None
    dates_display: str | None = None


class LanguageEntry(BaseModel):
    name: str = Field(..., min_length=1)
    level: str = Field(..., min_length=1)
    name_en: str | None = None
    level_en: str | None = None


class CandidateProfile(BaseModel):
    """Canonical candidate profile — the single source of truth for CV generation."""

    file_name: str | None = None
    name: str = Field(..., min_length=1)
    email: str = ""
    phone: str | None = None
    location: str | None = None
    location_en: str | None = None
    role: str = ""
    summary: str = ""
    links: list[LinkEntry] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    languages: list[LanguageEntry] = Field(default_factory=list)
    raw_experience_text: str | None = None
