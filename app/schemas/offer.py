"""Pydantic schemas for job offers and hybrid offer matching."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

MatchSkillStr = Annotated[str, StringConstraints(max_length=64)]

OfferLanguage = Literal["pl", "en"]
SeniorityLevel = Literal["junior", "mid", "senior"]
OfferSortBy = Literal["match_newest", "match", "newest", "oldest"]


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
    apply_url: str | None = None
    source: str | None = None
    posted_at: datetime | None = None


class OfferMatchRequest(BaseModel):
    skills: list[MatchSkillStr] = Field(default_factory=list, max_length=80)
    role: str = Field(default="", max_length=200)
    summary: str = Field(default="", max_length=4000)
    seniorities: list[SeniorityLevel] | None = Field(default=None, max_length=3)
    remote_only: bool = Field(default=False)
    sort_by: OfferSortBy = Field(default="match_newest")
    exclude_offer_ids: list[int] = Field(default_factory=list, max_length=500)
    exclude_companies: list[MatchSkillStr] = Field(default_factory=list, max_length=250)
    limit: int = Field(default=10, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=49)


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
    offset: int = 0
    limit: int = 10
    max_results: int = 50
    has_more: bool = False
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
