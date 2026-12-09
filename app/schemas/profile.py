"""Pydantic schemas for candidate profiles."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

SkillStr = Annotated[str, StringConstraints(max_length=64)]
HighlightStr = Annotated[str, StringConstraints(max_length=400)]


class LinkEntry(BaseModel):
    label: str = Field(default="", max_length=60)
    url: str = Field(..., max_length=300)


class ExperienceEntry(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(..., min_length=1, max_length=160)
    company: str = Field(default="", max_length=140)
    location: str | None = Field(default=None, max_length=120)
    location_en: str | None = Field(default=None, max_length=120)
    start: str = Field(default="", max_length=32)  # YYYY-MM or display date like 06.2025
    end: str | None = Field(default=None, max_length=32)  # YYYY-MM or None for present
    dates_display: str | None = Field(default=None, max_length=60)
    highlights: list[HighlightStr] = Field(default_factory=list, max_length=15)
    highlights_en: list[HighlightStr] = Field(default_factory=list, max_length=15)


class ProjectEntry(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=160)
    description: str = Field(default="", max_length=300)
    description_en: str | None = Field(default=None, max_length=300)
    url: str | None = Field(default=None, max_length=300)
    dates: str | None = Field(default=None, max_length=60)
    highlights: list[HighlightStr] = Field(default_factory=list, max_length=15)
    highlights_en: list[HighlightStr] = Field(default_factory=list, max_length=15)


class EducationEntry(BaseModel):
    institution: str = Field(..., min_length=1, max_length=200)
    institution_en: str | None = Field(default=None, max_length=200)
    degree: str = Field(default="", max_length=120)
    degree_en: str | None = Field(default=None, max_length=120)
    field: str | None = Field(default=None, max_length=160)
    field_en: str | None = Field(default=None, max_length=160)
    start: str = Field(default="", max_length=32)
    end: str | None = Field(default=None, max_length=32)
    dates_display: str | None = Field(default=None, max_length=60)


class LanguageEntry(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    level: str = Field(..., min_length=1, max_length=64)
    name_en: str | None = Field(default=None, max_length=64)
    level_en: str | None = Field(default=None, max_length=64)


class CandidateProfile(BaseModel):
    """Canonical candidate profile — the single source of truth for CV generation."""

    file_name: str | None = Field(default=None, max_length=200)
    name: str = Field(..., min_length=1, max_length=160)
    email: str = Field(default="", max_length=160)
    phone: str | None = Field(default=None, max_length=40)
    location: str | None = Field(default=None, max_length=120)
    location_en: str | None = Field(default=None, max_length=120)
    role: str = Field(default="", max_length=160)
    summary: str = Field(default="", max_length=3000)
    links: list[LinkEntry] = Field(default_factory=list, max_length=10)
    skills: list[SkillStr] = Field(default_factory=list, max_length=80)
    experience: list[ExperienceEntry] = Field(default_factory=list, max_length=25)
    projects: list[ProjectEntry] = Field(default_factory=list, max_length=20)
    education: list[EducationEntry] = Field(default_factory=list, max_length=10)
    languages: list[LanguageEntry] = Field(default_factory=list, max_length=10)
    raw_experience_text: str | None = Field(default=None, max_length=20000)
