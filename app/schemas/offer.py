"""Pydantic schemas for job offers and hybrid offer matching."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OfferLanguage = Literal["pl", "en"]


class JobOfferOut(BaseModel):
    id: int
    slug: str
    title: str
    company: str
    city: str
    work_mode: str
    salary: str
    seniority: str
    language: OfferLanguage
    keywords: list[str]
    description: str
    url: str | None = None


class OfferMatchRequest(BaseModel):
    skills: list[str] = Field(default_factory=list)
    role: str = ""
    summary: str = ""
    limit: int = Field(default=6, ge=1, le=20)


class OfferMatchItem(BaseModel):
    offer: JobOfferOut
    match_pct: int = Field(..., ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    skill_score: float
    semantic_score: float
    hybrid_score: float


class OfferMatchResponse(BaseModel):
    total_offers: int
    matches: list[OfferMatchItem]


class ParsedOffer(BaseModel):
    """Structured job offer produced by the `parse_offer` LangGraph node."""

    offer_id: int | None = None
    title: str = ""
    company: str = ""
    language: OfferLanguage = "pl"
    detected_language: OfferLanguage = "pl"
    required_skills: list[str] = Field(default_factory=list)
    raw_text: str = ""
    is_poland_employer: bool = True
    consent_clause: str | None = None
