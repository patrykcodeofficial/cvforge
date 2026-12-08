"""LangGraph workflow nodes: parse_offer, match_evidence, draft_cv, verify_and_fit."""

from __future__ import annotations

import re
from typing import Any

from app.graph.state import CvGraphState
from app.schemas.cv import CvLanguage
from app.schemas.offer import ParsedOffer
from app.services.ats_renderer import check_one_page_fit_async, render_cv_html
from app.services.embeddings import EmbeddingProvider, cosine_similarity
from app.services.llm import LlmProvider, LocalTemplateLlmProvider, MatchedEvidence
from app.services.skills import (
    contains_term,
    detect_language,
    extract_skills_from_text,
    skill_key,
)
from app.services.validator import apply_tailored_cv, validate_tailored_cv


def _extract_title_and_company(raw_text: str, title_hint: str, company_hint: str) -> tuple[str, str]:
    title = title_hint.strip()
    company = company_hint.strip()
    if title:
        return title, company

    trimmed = (raw_text or "").strip()
    if not trimmed:
        return "", company

    is_url_only = bool(re.match(r"^https?://\S+$", trimmed, flags=re.IGNORECASE))
    if is_url_only:
        inferred = "Python AI Engineer" if re.search(r"python|ai|mcp|llm|data", trimmed, re.I) else "Frontend Developer"
        return inferred, company

    first_line = trimmed.splitlines()[0].strip()
    if 3 < len(first_line) <= 110:
        parts = re.split(r"\s*[—–|-]\s*", first_line, maxsplit=1)
        title = parts[0].strip()
        if not company and len(parts) > 1:
            company = re.sub(r"\s*\([^)]*\)\s*$", "", parts[1]).strip()
    return title, company


def make_parse_offer_node():
    """Node 1: Parse job offer text/metadata into structured `ParsedOffer` and resolve PL/EN."""

    async def parse_offer(state: CvGraphState) -> dict[str, Any]:
        raw_text = (state.get("offer_text") or "").strip()
        profile = state["profile"]
        requested_lang = state.get("requested_language", "auto")
        hint_keywords = list(state.get("offer_keywords_hint") or [])
        hint_lang = state.get("offer_language_hint")

        analysis_text = raw_text
        if re.match(r"^https?://\S+$", raw_text, flags=re.IGNORECASE):
            analysis_text = re.sub(r"[/?&=_-]+", " ", raw_text)

        title, company = _extract_title_and_company(
            raw_text,
            state.get("offer_title_hint", ""),
            state.get("offer_company_hint", ""),
        )

        # Combine hinted DB keywords with extracted skills from raw text
        required_skills: list[str] = []
        seen_keys: set[str] = set()
        for kw in hint_keywords + extract_skills_from_text(analysis_text, extra_candidates=profile.skills):
            k = skill_key(kw)
            if k and k not in seen_keys:
                seen_keys.add(k)
                required_skills.append(kw)

        detected: CvLanguage = (
            "en"
            if (hint_lang == "en" or (hint_lang is None and detect_language(raw_text) == "en"))
            else "pl"
        )
        resolved_lang: CvLanguage = detected if requested_lang == "auto" else requested_lang

        parsed = ParsedOffer(
            offer_id=state.get("offer_id"),
            title=title,
            company=company,
            language=resolved_lang,
            detected_language=detected,
            required_skills=required_skills,
            raw_text=raw_text,
        )

        events = list(state.get("step_events") or [])
        events.append(
            {
                "node": "parse_offer",
                "status": "done",
                "language": resolved_lang,
                "skills_found": len(required_skills),
            }
        )
        return {"parsed_offer": parsed, "step_events": events}

    return parse_offer


def make_match_evidence_node(embedder: EmbeddingProvider):
    """Node 2: Rank candidate skills, experience highlights, and projects against the parsed offer."""

    async def match_evidence(state: CvGraphState) -> dict[str, Any]:
        profile = state["profile"]
        offer = state["parsed_offer"]
        is_en = offer.language == "en"

        # 1. Partition candidate skills into offer-matched vs secondary
        user_by_key: dict[str, str] = {}
        for sk in profile.skills:
            k = skill_key(sk)
            if k and k not in user_by_key:
                user_by_key[k] = sk

        matched_skills: list[str] = []
        missing_skills: list[str] = []
        matched_keys: set[str] = set()

        for req in offer.required_skills:
            rk = skill_key(req)
            if rk in user_by_key:
                if rk not in matched_keys:
                    matched_skills.append(user_by_key[rk])
                    matched_keys.add(rk)
            else:
                missing_skills.append(req)

        secondary_skills = [s for s in profile.skills if skill_key(s) not in matched_keys]

        # 2. Compute offer semantic vector for hybrid bullet/project ranking
        offer_query = f"{offer.title} {' '.join(offer.required_skills)} {offer.raw_text[:800]}"
        offer_vec = await embedder.embed(offer_query)

        async def score_text(text: str) -> float:
            lexical = sum(2.0 for sk in matched_skills if contains_term(text, sk))
            metric_bonus = 0.4 if re.search(r"\d+%|\d+x|-\d+", text) else 0.0
            vec = await embedder.embed(text)
            sem = cosine_similarity(offer_vec, vec)
            return lexical + metric_bonus + sem * 2.0

        # 3. Rank highlights inside each experience entry
        ranked_exp: dict[str, list[str]] = {}
        for exp in profile.experience:
            bullets = list(exp.highlights_en if (is_en and exp.highlights_en) else exp.highlights)
            scored_bullets: list[tuple[float, int, str]] = []
            for idx, b in enumerate(bullets):
                sc = await score_text(b)
                scored_bullets.append((sc, -idx, b))
            scored_bullets.sort(reverse=True)
            ranked_exp[exp.id] = [b for _, _, b in scored_bullets]

        # 4. Rank projects & their highlights
        ranked_proj_highlights: dict[str, list[str]] = {}
        proj_scores: list[tuple[float, int, str]] = []
        for idx, proj in enumerate(profile.projects):
            bullets = list(proj.highlights_en if (is_en and proj.highlights_en) else proj.highlights)
            scored_b: list[tuple[float, int, str]] = []
            for b_idx, b in enumerate(bullets):
                sc = await score_text(b)
                scored_b.append((sc, -b_idx, b))
            scored_b.sort(reverse=True)
            ranked_proj_highlights[proj.id] = [b for _, _, b in scored_b]

            desc = proj.description_en if (is_en and proj.description_en) else proj.description
            proj_blob = f"{proj.name} {desc} {' '.join(bullets)}"
            proj_scores.append((await score_text(proj_blob), -idx, proj.id))

        proj_scores.sort(reverse=True)
        ranked_project_ids = [pid for _, _, pid in proj_scores]

        evidence = MatchedEvidence(
            matched_skills=matched_skills,
            secondary_skills=secondary_skills,
            missing_skills=missing_skills,
            ranked_experience_highlights=ranked_exp,
            ranked_project_ids=ranked_project_ids,
            ranked_project_highlights=ranked_proj_highlights,
        )

        events = list(state.get("step_events") or [])
        events.append(
            {
                "node": "match_evidence",
                "status": "done",
                "matched_skills": len(matched_skills),
                "projects_ranked": len(ranked_project_ids),
            }
        )
        return {"matched_evidence": evidence, "step_events": events}

    return match_evidence


def make_draft_cv_node(llm: LlmProvider):
    """Node 3: Generate structured `TailoredCvDraft`, incorporating retry feedback if present."""

    async def draft_cv(state: CvGraphState) -> dict[str, Any]:
        attempt = int(state.get("attempt", 0)) + 1
        feedback = list(state.get("validation_errors") or [])

        draft = await llm.draft_cv(
            profile=state["profile"],
            offer=state["parsed_offer"],
            evidence=state["matched_evidence"],
            feedback=feedback,
            attempt=attempt,
        )

        events = list(state.get("step_events") or [])
        events.append(
            {
                "node": "draft_cv",
                "status": "done",
                "attempt": attempt,
                "provider": llm.provider_name,
            }
        )
        return {
            "draft_cv": draft,
            "attempt": attempt,
            "provider": llm.provider_name,
            "step_events": events,
        }

    return draft_cv


def make_verify_and_fit_node():
    """Node 4: Run strict zero-hallucination validation, render ATS HTML, and check 1-page A4 fit."""

    async def verify_and_fit(state: CvGraphState) -> dict[str, Any]:
        profile = state["profile"]
        draft = state["draft_cv"]
        attempt = int(state.get("attempt", 1))
        max_attempts = int(state.get("max_attempts", 3))
        active_provider = str(state.get("provider", "local"))

        expected_lang = state["parsed_offer"].language
        violations = validate_tailored_cv(profile, draft, expected_language=expected_lang)
        materialized = apply_tailored_cv(profile, draft)
        rendered_html = render_cv_html(materialized)
        fit = await check_one_page_fit_async(materialized, rendered_html)

        # Final-attempt fail-safe: if an external LLM still fails verification, fall back to deterministic local drafter
        if (violations or not fit.fits_one_page) and attempt >= max_attempts and active_provider != "local":
            local_fallback = LocalTemplateLlmProvider()
            safe_draft = await local_fallback.draft_cv(
                profile=profile,
                offer=state["parsed_offer"],
                evidence=state["matched_evidence"],
                feedback=violations + ([fit.hint] if fit.hint else []),
                attempt=max_attempts,
            )
            safe_violations = validate_tailored_cv(
                profile, safe_draft, expected_language=expected_lang
            )
            safe_materialized = apply_tailored_cv(profile, safe_draft)
            safe_html = render_cv_html(safe_materialized)
            safe_fit = await check_one_page_fit_async(safe_materialized, safe_html)
            prefer_safe = len(safe_violations) < len(violations) or (
                len(safe_violations) == len(violations)
                and (safe_fit.fits_one_page or not fit.fits_one_page)
            )
            if prefer_safe:
                draft = safe_draft
                violations = safe_violations
                materialized = safe_materialized
                rendered_html = safe_html
                fit = safe_fit
                active_provider = "local"

        all_errors = list(violations)
        if not fit.fits_one_page and fit.hint:
            all_errors.append(fit.hint)

        events = list(state.get("step_events") or [])
        events.append(
            {
                "node": "verify_and_fit",
                "status": "done",
                "attempt": attempt,
                "violations": len(violations),
                "fits_one_page": fit.fits_one_page,
                "page_fill": fit.page_fill,
            }
        )
        return {
            "draft_cv": draft,
            "provider": active_provider,
            "materialized_cv": materialized,
            "rendered_html": rendered_html,
            "validation_errors": all_errors,
            "fits_one_page": fit.fits_one_page,
            "page_fill": fit.page_fill,
            "step_events": events,
        }

    return verify_and_fit
