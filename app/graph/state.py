"""TypedDict state passed across nodes of the cvforge LangGraph StateGraph."""

from __future__ import annotations

from typing import Any, TypedDict

from app.schemas.cv import CvContent, RequestedLanguage, TailoredCvDraft
from app.schemas.offer import ParsedOffer
from app.schemas.profile import CandidateProfile
from app.services.llm import MatchedEvidence


class CvGraphState(TypedDict, total=False):
    """Mutable workflow state carried through parse -> match -> draft -> verify_and_fit."""

    profile: CandidateProfile
    offer_text: str
    offer_id: int | None
    offer_title_hint: str
    offer_company_hint: str
    offer_keywords_hint: list[str]
    offer_language_hint: str | None
    requested_language: RequestedLanguage

    parsed_offer: ParsedOffer
    matched_evidence: MatchedEvidence
    draft_cv: TailoredCvDraft
    materialized_cv: CvContent

    validation_errors: list[str]
    fits_one_page: bool
    page_fill: float
    attempt: int
    max_attempts: int
    rendered_html: str
    provider: str
    step_events: list[dict[str, Any]]
