"""LLM drafting providers: deterministic local drafter + optional Google Gemini structured output."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings, get_settings
from app.schemas.cv import (
    CvLanguage,
    EducationTranslation,
    LanguageTranslation,
    SkillGroup,
    TailoredCvDraft,
    TailoredExperienceItem,
    TailoredProjectItem,
)
from app.schemas.offer import ParsedOffer
from app.schemas.profile import CandidateProfile
from app.services.skills import SKILL_CATALOG, contains_term, skill_key

logger = logging.getLogger(__name__)

DraftStreamCallback = Callable[[dict[str, Any]], Awaitable[None]]
_DRAFT_STREAM_CALLBACK: ContextVar[DraftStreamCallback | None] = ContextVar(
    "cvforge_draft_stream_callback",
    default=None,
)


@contextlib.contextmanager
def draft_stream_context(callback: DraftStreamCallback | None) -> Iterator[None]:
    """Activate a per-request async callback receiving partial Gemini CV drafts."""
    token = _DRAFT_STREAM_CALLBACK.set(callback)
    try:
        yield
    finally:
        _DRAFT_STREAM_CALLBACK.reset(token)


@dataclass
class MatchedEvidence:
    """Ranked candidate evidence produced by the `match_evidence` LangGraph node."""

    matched_skills: list[str]
    secondary_skills: list[str]
    missing_skills: list[str]
    ranked_experience_highlights: dict[str, list[str]]
    ranked_project_ids: list[str]
    ranked_project_highlights: dict[str, list[str]]


class LlmProvider(Protocol):
    """Protocol implemented by local deterministic and Gemini LLM CV drafters."""

    @property
    def provider_name(self) -> str: ...

    async def draft_cv(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> TailoredCvDraft: ...


def _sanitize_offer_context(title: str, allowed_skill_keys: set[str], allowed_numbers: set[str]) -> str:
    """Remove any technology names or numbers from offer title that the candidate does NOT own."""
    cleaned = re.sub(r"\s*\([^)]*\)\s*", " ", title or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return ""
    # Reject offer title phrase if it mentions any catalog skill or number absent from the profile
    for num in re.findall(r"[0-9]+", cleaned):
        if num not in allowed_numbers:
            return ""
    for entry in SKILL_CATALOG:
        key = skill_key(entry.canonical)
        if key in allowed_skill_keys:
            continue
        for alias in entry.aliases:
            if alias in ("go", "ai", "ts", "js"):
                if re.search(
                    r"(?:^|[^a-zA-Z0-9_+#])" + re.escape(entry.canonical) + r"(?:$|[^a-zA-Z0-9_+#])",
                    cleaned,
                ):
                    return ""
            elif contains_term(cleaned, alias):
                return ""
    if len(cleaned) > 48:
        return ""
    return cleaned


class LocalTemplateLlmProvider:
    """Zero-cost, offline, deterministic CV drafter that respects zero-hallucination rules & retry feedback."""

    @property
    def provider_name(self) -> str:
        return "local"

    async def draft_cv(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> TailoredCvDraft:
        lang: CvLanguage = offer.language
        is_en = lang == "en"

        # Detect whether retry feedback requests a tighter 1-page layout
        feedback_text = " ".join(feedback).lower()
        needs_compact = attempt > 1 or ("page" in feedback_text or "1 page" in feedback_text or "fill" in feedback_text)
        extra_compact = attempt >= 3

        # Allowed profile sets for safe phrasing
        profile_dump_str = json.dumps(profile.model_dump(), ensure_ascii=False)
        allowed_numbers = set(re.findall(r"[0-9]+", profile_dump_str))
        allowed_skill_keys = {skill_key(s) for s in profile.skills if s.strip()}

        candidate_role = profile.role.strip() or ("Software Developer" if is_en else "Specjalista IT")
        top_matched = evidence.matched_skills[:3]
        headline = (
            f"{candidate_role} · {', '.join(top_matched)}"
            if top_matched
            else candidate_role
        )

        # Build concise summary strictly from profile facts & skills
        stack_phrase = (
            ", ".join(top_matched)
            if top_matched
            else (", ".join(profile.skills[:3]) if profile.skills else ("software engineering" if is_en else "tworzeniu oprogramowania"))
        )
        safe_role = _sanitize_offer_context(offer.title, allowed_skill_keys, allowed_numbers)

        if is_en:
            role_ctx = f"the {safe_role} role" if safe_role else "this role"
            if extra_compact:
                summary = f"{candidate_role} experienced in {stack_phrase}, structured for {role_ctx}."
            else:
                sec = (
                    f" Additional verified skills include {', '.join(evidence.secondary_skills[:3])}."
                    if evidence.secondary_skills
                    else " Focused on maintainable implementation and measurable product delivery."
                )
                summary = (
                    f"{candidate_role} with hands-on experience in {stack_phrase}, "
                    f"prioritized for {role_ctx}.{sec}"
                )
        else:
            role_ctx = f"wymagań stanowiska {safe_role}" if safe_role else "kluczowych wymagań tej oferty"
            if extra_compact:
                summary = f"{candidate_role} z doświadczeniem w {stack_phrase}, dopasowanym do {role_ctx}."
            else:
                sec = (
                    f" Pozostałe potwierdzone kompetencje: {', '.join(evidence.secondary_skills[:3])}."
                    if evidence.secondary_skills
                    else " Nacisk na czytelny kod, stabilne wdrożenia i mierzalne rezultaty."
                )
                summary = (
                    f"{candidate_role} z praktycznym doświadczeniem w {stack_phrase}, "
                    f"uporządkowanym pod kątem {role_ctx}.{sec}"
                )

        # Skill groups (strictly profile skills, matched first, plain ATS lines)
        skill_groups: list[SkillGroup] = []
        if evidence.matched_skills:
            skill_groups.append(
                SkillGroup(
                    name="Core / Matched" if is_en else "Dopasowane do oferty",
                    skills=list(evidence.matched_skills),
                )
            )
            if evidence.secondary_skills:
                skill_groups.append(
                    SkillGroup(
                        name="Additional" if is_en else "Pozostałe",
                        skills=list(evidence.secondary_skills),
                    )
                )
        elif profile.skills:
            skill_groups.append(
                SkillGroup(
                    name="Technologies" if is_en else "Technologie",
                    skills=list(profile.skills),
                )
            )

        # Experience items (MUST include every job from profile)
        max_exp_bullets = 1 if extra_compact else (2 if needs_compact else 3)
        exp_items: list[TailoredExperienceItem] = []
        for exp in profile.experience:
            ranked = evidence.ranked_experience_highlights.get(exp.id)
            if ranked is None:
                ranked = list(exp.highlights_en if (is_en and exp.highlights_en) else exp.highlights)
            chosen_bullets = ranked[:max_exp_bullets] if ranked else []
            if ranked and not chosen_bullets:
                chosen_bullets = ranked[:1]
            exp_items.append(
                TailoredExperienceItem(
                    id=exp.id,
                    highlights=chosen_bullets,
                    location=None,
                )
            )

        # Project items (select top relevant projects; trim aggressively on compact retry)
        max_projects = 1 if extra_compact else (2 if needs_compact else 3)
        max_proj_bullets = 1 if needs_compact else 2
        proj_by_id = {p.id: p for p in profile.projects}
        proj_items: list[TailoredProjectItem] = []
        for pid in evidence.ranked_project_ids[:max_projects]:
            orig = proj_by_id.get(pid)
            if orig is None:
                continue
            ranked_p = evidence.ranked_project_highlights.get(pid)
            if ranked_p is None:
                ranked_p = list(orig.highlights_en if (is_en and orig.highlights_en) else orig.highlights)
            chosen_p_bullets = ranked_p[:max_proj_bullets] if ranked_p else []
            desc = (
                orig.description_en
                if is_en and orig.description_en
                else (orig.description or None)
            )
            proj_items.append(
                TailoredProjectItem(
                    id=pid,
                    highlights=chosen_p_bullets,
                    description=desc,
                )
            )

        # Education & language translations (preserving exact entry counts)
        education_tr: list[EducationTranslation] | None = None
        if is_en and profile.education:
            education_tr = [
                EducationTranslation(
                    institution=ed.institution_en or ed.institution,
                    degree=ed.degree_en or ed.degree or "Degree",
                    field=(ed.field_en or ed.field) if ed.field else None,
                )
                for ed in profile.education
            ]

        languages_tr: list[LanguageTranslation] | None = None
        if is_en and profile.languages:
            languages_tr = [
                LanguageTranslation(
                    name=lg.name_en or lg.name,
                    level=lg.level_en or lg.level,
                )
                for lg in profile.languages
            ]

        consent = offer.consent_clause if offer.consent_clause else None

        return TailoredCvDraft(
            language=lang,
            headline=headline,
            summary=summary,
            skills=skill_groups,
            experience=exp_items,
            projects=proj_items,
            education=education_tr,
            languages=languages_tr,
            consent=consent,
        )


class GeminiLlmProvider:
    """Google Gemini structured-output CV drafter with ordered multi-model fallback chain."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-4-hydrogen",
        fallback_models: Sequence[str] = ("gemini-3.8-flash", "gemini-3.6-flash"),
        timeout_seconds: float = 14.0,
    ) -> None:
        self._api_key = api_key
        chain: list[str] = []
        for candidate in (model, *fallback_models):
            clean = candidate.strip()
            if clean and clean not in chain:
                chain.append(clean)
        self._models: list[str] = chain or [model]
        self._timeout_seconds: float = max(2.0, float(timeout_seconds))
        self._stream_throttle_seconds: float = 0.06
        self._last_provider: str = f"gemini:{self._models[0]}"
        self._fallback = LocalTemplateLlmProvider()

    @property
    def models(self) -> list[str]:
        return list(self._models)

    @property
    def provider_name(self) -> str:
        return self._last_provider

    async def _call_single_model(self, model_name: str, prompt: str) -> TailoredCvDraft | None:
        from google import genai
        from google.genai import types

        timeout_ms = int(self._timeout_seconds * 1000)
        # Disable SDK-level 5x exponential retry so 429/503 fails over immediately to the next model
        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=TailoredCvDraft,
                    ),
                ),
                timeout=self._timeout_seconds,
            )
            if response.parsed is not None:
                return TailoredCvDraft.model_validate(response.parsed)
            if response.text:
                return TailoredCvDraft.model_validate_json(response.text)
            return None
        finally:
            aio_client = getattr(client, "aio", None)
            aclose = getattr(aio_client, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()

    async def _call_single_model_stream(
        self,
        model_name: str,
        prompt: str,
        callback: DraftStreamCallback,
        attempt: int,
    ) -> TailoredCvDraft | None:
        from google import genai
        from google.genai import types

        from app.services.partial_json import parse_partial_json_object

        timeout_ms = int(self._timeout_seconds * 1000)
        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_seconds
        buffer_parts: list[str] = []
        last_emit_time = 0.0
        last_emitted_len = 0
        last_emitted_parsed: dict[str, Any] | None = None
        stream_iter: Any = None

        def _remaining() -> float:
            rem = deadline - loop.time()
            if rem <= 0:
                raise TimeoutError(
                    f"Gemini streaming model {model_name} exceeded {self._timeout_seconds:.1f}s deadline"
                )
            return rem

        try:
            stream = await asyncio.wait_for(
                client.aio.models.generate_content_stream(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=TailoredCvDraft,
                    ),
                ),
                timeout=_remaining(),
            )
            stream_iter = stream.__aiter__()
            while True:
                try:
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=_remaining())
                except StopAsyncIteration:
                    break

                chunk_text = getattr(chunk, "text", None) or ""
                if not chunk_text:
                    continue
                buffer_parts.append(chunk_text)
                full_text = "".join(buffer_parts)

                now = loop.time()
                delta = len(full_text) - last_emitted_len
                should_emit = (
                    last_emit_time == 0.0
                    or (now - last_emit_time) >= self._stream_throttle_seconds
                    or delta >= 40
                )
                if should_emit:
                    parsed = parse_partial_json_object(full_text)
                    if parsed and parsed != last_emitted_parsed:
                        last_emit_time = now
                        last_emitted_len = len(full_text)
                        last_emitted_parsed = parsed
                        with contextlib.suppress(Exception):
                            await callback(
                                {
                                    "attempt": attempt,
                                    "model": model_name,
                                    "partial": parsed,
                                }
                            )

            final_text = "".join(buffer_parts).strip()
            if not final_text:
                return None

            if len(final_text) > last_emitted_len:
                parsed = parse_partial_json_object(final_text)
                if parsed and parsed != last_emitted_parsed:
                    with contextlib.suppress(Exception):
                        await callback(
                            {
                                "attempt": attempt,
                                "model": model_name,
                                "partial": parsed,
                            }
                        )

            if final_text.startswith("```"):
                final_text = re.sub(r"^```(?:json)?\s*", "", final_text, count=1, flags=re.IGNORECASE)
                final_text = re.sub(r"\s*```\s*$", "", final_text, count=1).strip()

            return TailoredCvDraft.model_validate_json(final_text)
        finally:
            if stream_iter is not None:
                iter_aclose = getattr(stream_iter, "aclose", None)
                if callable(iter_aclose):
                    with contextlib.suppress(Exception):
                        await iter_aclose()
            aio_client = getattr(client, "aio", None)
            aclose = getattr(aio_client, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()

    async def draft_cv(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> TailoredCvDraft:
        prompt = self._build_prompt(profile, offer, evidence, feedback, attempt)
        stream_callback = _DRAFT_STREAM_CALLBACK.get()
        for model_name in self._models:
            try:
                if stream_callback is not None:
                    draft = await self._call_single_model_stream(
                        model_name, prompt, stream_callback, attempt
                    )
                else:
                    draft = await self._call_single_model(model_name, prompt)
                if draft is not None:
                    self._last_provider = f"gemini:{model_name}"
                    return draft
                logger.warning("Gemini model %s returned empty payload; trying next fallback.", model_name)
            except Exception as exc:
                safe_msg = str(exc).replace(self._api_key, "***")[:240]
                logger.warning(
                    "Gemini model %s failed (%s: %s); falling back to next model.",
                    model_name,
                    type(exc).__name__,
                    safe_msg,
                )

        # Resilient final fallback if all Gemini models hit 429/RPD quota or error out
        self._last_provider = "local"
        return await self._fallback.draft_cv(profile, offer, evidence, feedback, attempt)

    def _build_prompt(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> str:
        feedback_block = ""
        if feedback:
            joined = "\n".join(f"- {err}" for err in feedback)
            feedback_block = (
                f"\nPREVIOUS ATTEMPT ({attempt - 1}) FAILED VALIDATION. YOU MUST FIX EVERY ISSUE BELOW:\n"
                f"{joined}\n"
            )

        # Build clean substantive profile JSON (excludes links/phone/email/raw_experience_text/URLs
        # so we never slice mid-JSON or expose unowned tech names like 'GitHub' from links)
        prompt_profile = {
            "name": profile.name,
            "role": profile.role,
            "summary": profile.summary[:1200],
            "skills": list(profile.skills),
            "experience": [
                {
                    "id": e.id,
                    "role": e.role,
                    "company": e.company,
                    "has_location": bool(e.location),
                    "location": e.location,
                    "dates": e.dates_display or f"{e.start} - {e.end or 'present'}",
                    "max_highlights": max(len(e.highlights), len(e.highlights_en)),
                    "highlights": (
                        list(e.highlights_en) if (offer.language == "en" and e.highlights_en) else list(e.highlights)
                    )[:6],
                }
                for e in profile.experience[:12]
            ],
            "projects": [
                {
                    "id": p.id,
                    "name": p.name,
                    "description": (
                        p.description_en if (offer.language == "en" and p.description_en) else p.description
                    )[:240],
                    "max_highlights": max(len(p.highlights), len(p.highlights_en)),
                    "highlights": (
                        list(p.highlights_en) if (offer.language == "en" and p.highlights_en) else list(p.highlights)
                    )[:4],
                }
                for p in profile.projects[:8]
            ],
            "education_count": len(profile.education),
            "education": [
                {
                    "institution": ed.institution_en if (offer.language == "en" and ed.institution_en) else ed.institution,
                    "degree": ed.degree_en if (offer.language == "en" and ed.degree_en) else ed.degree,
                    "has_field": bool(ed.field),
                    "field": (ed.field_en or ed.field) if (offer.language == "en" and ed.field) else ed.field,
                }
                for ed in profile.education[:6]
            ],
            "languages_count": len(profile.languages),
            "languages": [
                {
                    "name": lg.name_en if (offer.language == "en" and lg.name_en) else lg.name,
                    "level": lg.level_en if (offer.language == "en" and lg.level_en) else lg.level,
                }
                for lg in profile.languages[:6]
            ],
        }
        profile_json = json.dumps(prompt_profile, ensure_ascii=False)
        offer_json = json.dumps(
            {
                "title": offer.title,
                "company": offer.company,
                "target_language": offer.language,
                "matched_skills": evidence.matched_skills,
                "secondary_skills": evidence.secondary_skills,
                "forbidden_missing_skills": evidence.missing_skills[:20],
                "raw_text": offer.raw_text[:1500],
            },
            ensure_ascii=False,
        )

        return (
            "You are a strict, zero-hallucination ATS CV editor.\n"
            f"Target CV language: {offer.language} — set output `language` to \"{offer.language}\" and write ALL prose in this language.\n"
            "STRICT RULES (validated automatically — violating ANY rule fails the draft):\n"
            "1. SKILLS: Use ONLY skills that appear verbatim in candidate_profile.skills. List each skill at most ONCE across all skill groups. "
            "Skill group `name` MUST be a plain category label (e.g. 'Core', 'Additional', 'Dopasowane', 'Pozostałe') and MUST NOT name any technology absent from candidate_profile.skills.\n"
            "2. EXPERIENCE: Include EVERY experience `id` from candidate_profile.experience, with between 1 and `max_highlights` non-empty highlights (0 only if max_highlights == 0). "
            "Set `location` to null if `has_location` is false.\n"
            "3. PROJECTS: Only reference `id`s from candidate_profile.projects, each at most once, with between 1 and `max_highlights` non-empty highlights (0 only if max_highlights == 0).\n"
            "4. EDUCATION & LANGUAGES: Set `education` to null and `languages` to null UNLESS translating them; if non-null, output the EXACT same number of entries as `education_count` / `languages_count` (NEVER output [] when count > 0), and set `field` to null whenever `has_field` is false.\n"
            "5. ZERO HALLUCINATIONS: NEVER mention ANY technology from `forbidden_missing_skills` or any technology absent from candidate_profile (do NOT infer SQL, JavaScript, AI/LLM, GitHub, Docker, etc. unless explicitly present in candidate_profile). "
            "NEVER invent or calculate ANY numbers or durations (do NOT write '3 months' or '2 years' computed from dates; only reuse numbers already written verbatim in candidate_profile).\n"
            "6. NO GENERIC FILLER: Avoid 'passionate', 'results-driven', 'results-oriented', 'successfully', 'team player', 'self-motivated', 'hardworking', 'synergy', 'pasjonat', 'skutecznie', 'komunikatywny'.\n"
            "7. CONCISE 1-PAGE FIT: Keep `summary` to 2-3 concrete sentences (max 80 words) and set `consent` to null unless a consent clause is explicitly required.\n"
            f"{feedback_block}\n"
            f"candidate_profile:\n{profile_json}\n\n"
            f"job_offer:\n{offer_json}\n"
        )


def get_llm_provider(settings: Settings | None = None) -> LlmProvider:
    """Factory returning the configured LLM provider."""
    cfg = settings or get_settings()
    if cfg.effective_llm_provider == "gemini" and cfg.gemini_api_key:
        chain = cfg.gemini_model_chain
        return GeminiLlmProvider(
            api_key=cfg.gemini_api_key,
            model=chain[0],
            fallback_models=chain[1:],
            timeout_seconds=cfg.gemini_timeout_seconds,
        )
    return LocalTemplateLlmProvider()
