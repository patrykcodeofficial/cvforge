"""LLM drafting providers: deterministic local drafter (tests/dev) + OpenAI-compatible (NVIDIA NIM / Cerebras / Groq) + Gemini."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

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

_MODEL_COOLDOWN_SECONDS = 60.0
_SHARED_MODEL_COOLDOWN: dict[tuple[str, str], float] = {}
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)


def clear_llm_cooldowns() -> None:
    """Clear shared in-memory model rate-limit cooldowns (used in tests)."""
    _SHARED_MODEL_COOLDOWN.clear()


class LlmRateLimitError(RuntimeError):
    """Raised when all configured cloud LLM models hit rate limit / quota exhaustion (HTTP 429)."""

    def __init__(self, message: str, *, retry_after: int | None = None, provider: str = "llm") -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.provider = provider


class LlmUnavailableError(RuntimeError):
    """Raised when all configured cloud LLM models fail or time out (HTTP 503)."""

    def __init__(self, message: str, *, provider: str = "llm") -> None:
        super().__init__(message)
        self.provider = provider


def _is_rate_limit_exception(exc: Exception) -> bool:
    if isinstance(exc, LlmRateLimitError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(
        marker in msg
        for marker in ("429", "resource_exhausted", "resourceexhausted", "rate limit", "rate_limit", "quota")
    )


def _extract_json_object(raw_text: str) -> str:
    """Extract a balanced JSON object from raw LLM output (stripping <think> blocks and markdown fences)."""
    cleaned = _THINK_TAG_RE.sub("", raw_text or "").strip()
    # Handle prefilled-<think> models that emit only a closing </think> tag before JSON
    close_think_idx = cleaned.lower().rfind("</think>")
    if close_think_idx != -1:
        cleaned = cleaned[close_think_idx + len("</think>") :].strip()

    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    first_candidate: str | None = None
    search_from = 0
    while True:
        start = cleaned.find("{", search_from)
        if start == -1:
            break
        depth = 0
        in_string = False
        escaped = False
        end_idx = -1
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx == -1:
            if first_candidate is None:
                first_candidate = cleaned[start:]
            break
        candidate = cleaned[start : end_idx + 1]
        if first_candidate is None:
            first_candidate = candidate
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return candidate
        except json.JSONDecodeError:
            pass
        search_from = start + 1

    return first_candidate if first_candidate is not None else cleaned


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
    """Protocol implemented by local deterministic and cloud LLM CV drafters."""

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


def build_cv_prompt(
    profile: CandidateProfile,
    offer: ParsedOffer,
    evidence: MatchedEvidence,
    feedback: list[str],
    attempt: int,
    *,
    include_json_schema: bool = False,
) -> str:
    """Build a crisp, high-craft editorial CV drafting prompt shared across all cloud LLM providers."""
    feedback_block = ""
    if feedback:
        joined = "\n".join(f"- {err}" for err in feedback)
        feedback_block = (
            f"\nPREVIOUS ATTEMPT ({attempt - 1}) FAILED VALIDATION. FIX EVERY ITEM BELOW:\n"
            f"{joined}\n"
        )

    prompt_profile = {
        "name": profile.name,
        "role": profile.role,
        "summary": profile.summary[:550],
        "skills": list(profile.skills),
        "experience": [
            {
                "id": e.id,
                "role": e.role,
                "company": e.company,
                "location": (
                    e.location_en if (offer.language == "en" and e.location_en) else e.location
                ),
                "max_highlights": max(len(e.highlights), len(e.highlights_en)),
                "highlights": (
                    list(e.highlights_en) if (offer.language == "en" and e.highlights_en) else list(e.highlights)
                )[:6],
            }
            for e in profile.experience[:10]
        ],
        "projects": [
            {
                "id": p.id,
                "name": p.name,
                "description": (
                    p.description_en if (offer.language == "en" and p.description_en) else p.description
                )[:200],
                "max_highlights": max(len(p.highlights), len(p.highlights_en)),
                "highlights": (
                    list(p.highlights_en) if (offer.language == "en" and p.highlights_en) else list(p.highlights)
                )[:4],
            }
            for p in profile.projects[:6]
        ],
        "education": [
            {
                "institution": ed.institution_en if (offer.language == "en" and ed.institution_en) else ed.institution,
                "degree": ed.degree_en if (offer.language == "en" and ed.degree_en) else ed.degree,
                "field": (ed.field_en or ed.field) if (offer.language == "en" and ed.field) else ed.field,
            }
            for ed in profile.education[:4]
        ],
        "languages": [
            {
                "name": lg.name_en if (offer.language == "en" and lg.name_en) else lg.name,
                "level": lg.level_en if (offer.language == "en" and lg.level_en) else lg.level,
            }
            for lg in profile.languages[:5]
        ],
    }

    profile_json = json.dumps(prompt_profile, ensure_ascii=False, separators=(",", ":"))
    offer_json = json.dumps(
        {
            "title": offer.title,
            "company": offer.company,
            "target_language": offer.language,
            "matched_skills": evidence.matched_skills,
            "secondary_skills": evidence.secondary_skills,
            "forbidden_missing_skills": evidence.missing_skills[:12],
            "raw_text": offer.raw_text[:900],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )

    if offer.language == "pl":
        style_block = (
            "STYLE (PL):\n"
            "- Write `summary` and EVERY bullet in natural Polish 1st-person active voice "
            "('Tworzę...', 'Budowałem...', 'Zaprojektowałem...', 'Zintegrowałem...').\n"
            "- NEVER use impersonal nominal nouns ('Budowa...', 'Integracja...', 'Wersjonowanie...') or 3rd-person.\n"
            "- NEVER write meta-commentary about tailoring/applying ('dopasowane do oferty', 'pod wymagania stanowiska', 'aplikuję') "
            "or contradict candidate seniority.\n"
            "- Reframe verified highlights to emphasize engineering work relevant to `job_offer` while keeping 100% factual accuracy.\n"
        )
    else:
        style_block = (
            "STYLE (EN):\n"
            "- Write `summary` in crisp 1st-person active voice ('I build...'). Weave tools naturally; avoid filler.\n"
            "- Start EVERY bullet with a past-tense active verb ('Built...', 'Designed...', 'Integrated...').\n"
            "- NEVER write meta-commentary about tailoring ('tailored for this role'). Reframe verified highlights for `job_offer`.\n"
        )

    schema_block = ""
    if include_json_schema:
        schema_block = (
            "\nJSON SCHEMA (return ONLY one valid JSON object, no fences):\n"
            f'{{"language":"{offer.language}","headline":"role + top 2-3 matched skills",'
            '"summary":"2-3 sentences, max 80 words",'
            '"skills":[{"name":"plain technical category","skills":["verbatim profile skills"]}],'
            '"experience":[{"id":"exact profile exp id","highlights":["..."],"location":"string|null"}],'
            '"projects":[{"id":"exact profile proj id","highlights":["..."],"description":"string|null"}],'
            '"education":null,"languages":null,"consent":null,'
            '"application_message":"3-4 sentence recruiter intro message in target language (max 85 words)"}\n'
        )

    return (
        "You are an expert technical CV editor crafting concise, zero-hallucination 1-page ATS CVs.\n"
        f'Target language: "{offer.language}" (ALL prose in this language).\n\n'
        f"{style_block}\n"
        "STRICT RULES (programmatically validated — any violation rejects the draft):\n"
        "1. SKILLS: Use ONLY skills verbatim from `candidate_profile.skills`, each at most ONCE, grouped into 2-3 natural technical categories "
        "(PL: 'Backend', 'Frontend', 'AI i narzędzia', 'Technologie główne'; EN: 'Backend', 'Frontend', 'AI & Tools', 'Core Technologies'), most relevant first. "
        "FORBIDDEN category labels: 'Dopasowane do oferty', 'Dopasowane', 'Pasujące', 'Matched', 'Core / Matched', 'Tailored'. Never put unowned tech in category names.\n"
        "2. EXPERIENCE: Include EVERY `id` from `candidate_profile.experience` with ALL verified highlights (`max_highlights` non-empty bullets; never drop bullets or return `[]` unless `max_highlights == 0`). Keep `location` null if profile location is null.\n"
        "3. PROJECTS: Only `id`s from `candidate_profile.projects`, unique. When the profile has 1-2 projects, include ALL of them (for 3+, include the top 2-3 most relevant); include ALL `max_highlights` non-empty bullets per project (only trim bullets if a retry says the draft exceeded 1 page).\n"
        "4. EDUCATION & LANGUAGES: Keep null unless translating; if non-null, output the exact same entry count and keep `field` null if profile field is null.\n"
        "5. ZERO HALLUCINATIONS: NEVER mention any tech in `forbidden_missing_skills` or absent from `candidate_profile` (do not infer SQL, Docker, AWS, PostgreSQL, etc. unless present). "
        "NEVER invent or compute numbers/durations (reuse ONLY numbers verbatim in `candidate_profile`).\n"
        "6. NO CLICHÉS: No 'passionate', 'results-driven', 'successfully', 'team player', 'synergy', 'pasjonat', 'skutecznie', 'komunikatywny'.\n"
        "7. 1-PAGE FIT: Produce a rich, complete 1-page CV filling ~65-90% of A4 — NEVER return a bare CV missing projects or experience bullets. Keep `summary` <= 80 words; set `consent` to null unless required.\n"
        "8. APPLICATION MESSAGE: Write `application_message` as a natural, friendly, concrete 3-4 sentence intro message to the recruiter (max 85 words, 1st-person, ready to paste in a job form/email, highlighting relevant verified work from `candidate_profile`). Obey rules 5 and 6 strictly.\n"
        f"{schema_block}"
        f"{feedback_block}\n"
        f"candidate_profile:\n{profile_json}\n\n"
        f"job_offer:\n{offer_json}\n"
    )


class LocalTemplateLlmProvider:
    """Offline deterministic CV drafter used exclusively for `LLM_PROVIDER=local` (tests, CI evals, local dev)."""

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

        feedback_text = " ".join(feedback).lower()
        page_overflow = any(w in feedback_text for w in ("page", "1 page", "fill", "overflow"))
        needs_compact = page_overflow
        extra_compact = page_overflow and attempt >= 3

        candidate_role = profile.role.strip() or ("Software Developer" if is_en else "Specjalista IT")
        top_matched = evidence.matched_skills[:3]
        new_headline_skills = [s for s in top_matched if not contains_term(candidate_role, s)]
        headline = (
            f"{candidate_role} · {', '.join(new_headline_skills)}"
            if new_headline_skills
            else candidate_role
        )

        stack_phrase = (
            ", ".join(top_matched)
            if top_matched
            else (", ".join(profile.skills[:3]) if profile.skills else ("software engineering" if is_en else "tworzeniu oprogramowania"))
        )

        article = "an" if candidate_role[:1].lower() in ("a", "e", "i", "o", "u") else "a"
        if is_en:
            if extra_compact:
                summary = f"I work as {article} {candidate_role}, building reliable software with {stack_phrase}."
            else:
                sec = (
                    f" I also work with {', '.join(evidence.secondary_skills[:3])} across production and side projects."
                    if evidence.secondary_skills
                    else " I focus on clean architecture, maintainable code, and measurable product delivery."
                )
                summary = (
                    f"I work as {article} {candidate_role} with hands-on experience building applications in {stack_phrase}.{sec}"
                )
        else:
            if extra_compact:
                summary = f"Jako {candidate_role} tworzę aplikacje w {stack_phrase}, stawiając na czytelny kod i stabilną architekturę."
            else:
                sec = (
                    f" W codziennej pracy korzystam również z {', '.join(evidence.secondary_skills[:3])}."
                    if evidence.secondary_skills
                    else " Skupiam się na czytelnym kodzie, stabilnych wdrożeniach i mierzalnych efektach."
                )
                summary = (
                    f"Jako {candidate_role} projektuję i rozwijam aplikacje w {stack_phrase}.{sec}"
                )

        skill_groups: list[SkillGroup] = []
        if evidence.matched_skills:
            skill_groups.append(
                SkillGroup(
                    name="Core Technologies" if is_en else "Technologie główne",
                    skills=list(evidence.matched_skills),
                )
            )
            if evidence.secondary_skills:
                skill_groups.append(
                    SkillGroup(
                        name="Additional" if is_en else "Dodatkowe",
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

        allowed_skill_keys = {skill_key(s) for s in profile.skills if s.strip()}
        safe_offer_title = _sanitize_offer_context(offer.title, allowed_skill_keys, set())
        if is_en:
            role_part = f"the {safe_offer_title} position" if safe_offer_title else "this role"
            proj_part = (
                f" Recently I also built {profile.projects[0].name}."
                if profile.projects
                else ""
            )
            application_message = (
                f"Hello, I'm applying for {role_part}. "
                f"I work with {stack_phrase} and focus on shipping clean, maintainable solutions.{proj_part} "
                "I'd be glad to share more details during an interview — my CV is attached."
            )
        else:
            role_part = f"stanowisko {safe_offer_title}" if safe_offer_title else "oferowane stanowisko"
            proj_part = (
                f" Rozwijam też własne projekty, m.in. {profile.projects[0].name}."
                if profile.projects
                else ""
            )
            application_message = (
                f"Dzień dobry, przesyłam zgłoszenie na {role_part}. "
                f"Na co dzień tworzę rozwiązania w {stack_phrase}.{proj_part} "
                "Chętnie opowiem więcej o moim doświadczeniu podczas rozmowy — w załączniku przesyłam CV."
            )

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
            application_message=application_message,
        )


class OpenAICompatibleLlmProvider:
    """OpenAI-compatible REST drafter (NVIDIA NIM, Cerebras, Groq, custom) with ordered model fallback & strict errors."""

    def __init__(
        self,
        *,
        provider_label: str,
        base_url: str,
        api_key: str,
        model: str,
        fallback_models: Sequence[str] = (),
        timeout_seconds: float = 90.0,
        reasoning_effort: str = "high",
        max_tokens: int = 8192,
        use_max_completion_tokens: bool = False,
        reasoning_format: str | None = None,
    ) -> None:
        self._provider_label = provider_label
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        chain: list[str] = []
        for candidate in (model, *fallback_models):
            clean = candidate.strip()
            if clean and clean not in chain:
                chain.append(clean)
        self._models: list[str] = chain or [model]
        self._timeout_seconds: float = max(3.0, float(timeout_seconds))
        effort = (reasoning_effort or "high").strip().lower()
        self._reasoning_effort: str = effort if effort in ("low", "medium", "high", "none") else "high"
        self._max_tokens: int = max(512, int(max_tokens))
        self._use_max_completion_tokens: bool = bool(use_max_completion_tokens)
        self._reasoning_format: str | None = reasoning_format.strip().lower() if reasoning_format else None
        self._last_provider: str = f"{provider_label}:{self._models[0]}"
        self._last_effective_reasoning_effort: str = self._reasoning_effort
        self._last_reasoning_chars: int = 0
        self._last_usage: dict[str, Any] = {}
        self._cooldown_until: dict[str, float] = {}

    @property
    def models(self) -> list[str]:
        return list(self._models)

    @property
    def reasoning_effort(self) -> str:
        return self._reasoning_effort

    @property
    def last_effective_reasoning_effort(self) -> str:
        return self._last_effective_reasoning_effort

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def last_reasoning_chars(self) -> int:
        return self._last_reasoning_chars

    @property
    def last_usage(self) -> dict[str, Any]:
        return dict(self._last_usage)

    @property
    def provider_name(self) -> str:
        return self._last_provider

    async def _call_single_model(self, model_name: str, prompt: str) -> TailoredCvDraft | None:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        token_field = "max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"
        payload: dict[str, Any] = {
            "model": model_name,
            "temperature": 0.3,
            token_field: self._max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert technical CV editor. Always respond with a single valid JSON object "
                        "matching the requested schema, with no markdown fences and no extra prose."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if self._reasoning_effort != "none":
            payload["reasoning_effort"] = self._reasoning_effort
            if self._reasoning_format and "gpt-oss" not in model_name.lower():
                payload["reasoning_format"] = self._reasoning_format

        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout_seconds, connect=10.0)) as client:
            resp = await client.post(url, headers=headers, json=payload)
            tried_add_reasoning_format = False
            swapped_token_field = False
            for _ in range(5):
                if resp.status_code == 413:
                    # Groq enforces TPM as a per-request cap (prompt + max_completion_tokens <= TPM).
                    # Step down output cap gently so high reasoning keeps enough headroom.
                    cap_key = "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"
                    current_cap = int(payload.get(cap_key, 0))
                    next_cap = next((c for c in (5400, 4800, 4000, 3200, 2400) if current_cap > c), None)
                    if next_cap is not None:
                        payload = {**payload, cap_key: next_cap}
                        resp = await client.post(url, headers=headers, json=payload)
                        continue
                    break
                if resp.status_code != 400:
                    break
                err_lower = resp.text.lower()
                mutated = False
                if "reasoning_format" in err_lower:
                    if "reasoning_format" in payload:
                        payload = {k: v for k, v in payload.items() if k != "reasoning_format"}
                        mutated = True
                    elif self._reasoning_effort != "none" and not tried_add_reasoning_format:
                        payload = {**payload, "reasoning_format": "parsed"}
                        tried_add_reasoning_format = True
                        mutated = True
                if "response_format" in payload and (
                    "response_format" in err_lower or "json_validate_failed" in err_lower
                ) and not mutated:
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    if "json_validate_failed" in err_lower and payload.get("reasoning_effort") == "high":
                        payload = {**payload, "reasoning_effort": "medium"}
                    mutated = True
                if "reasoning_effort" in payload and (
                    "reasoning_effort" in err_lower
                    or "extra_forbidden" in err_lower
                    or "unknown field" in err_lower
                ):
                    payload = {k: v for k, v in payload.items() if k != "reasoning_effort"}
                    mutated = True
                if not swapped_token_field:
                    if "max_tokens" in payload and "max_completion_tokens" in err_lower:
                        payload = {
                            ("max_completion_tokens" if k == "max_tokens" else k): v
                            for k, v in payload.items()
                        }
                        swapped_token_field = True
                        mutated = True
                    elif "max_completion_tokens" in payload and "max_tokens" in err_lower:
                        payload = {
                            ("max_tokens" if k == "max_completion_tokens" else k): v
                            for k, v in payload.items()
                        }
                        swapped_token_field = True
                        mutated = True
                if not mutated:
                    break
                resp = await client.post(url, headers=headers, json=payload)

            if resp.status_code == 429:
                retry_hdr = resp.headers.get("retry-after")
                retry_after = int(retry_hdr) if retry_hdr and retry_hdr.isdigit() else None
                raise LlmRateLimitError(
                    f"{self._provider_label} model {model_name} hit HTTP 429 rate limit",
                    retry_after=retry_after,
                    provider=self._provider_label,
                )

            if resp.status_code >= 400:
                snippet = resp.text.strip().replace("\n", " ")[:220]
                raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
            data = resp.json()

        self._last_effective_reasoning_effort = str(payload.get("reasoning_effort") or "none")
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
            return None
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content")
        reasoning_text = message.get("reasoning_content") or message.get("reasoning") or ""
        if isinstance(reasoning_text, str) and reasoning_text:
            self._last_reasoning_chars = len(reasoning_text)
        elif isinstance(content, str):
            think_blocks = _THINK_TAG_RE.findall(content)
            self._last_reasoning_chars = sum(len(b) for b in think_blocks)
        else:
            self._last_reasoning_chars = 0
        self._last_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                f"{model_name} empty content "
                f"(finish_reason={finish_reason}, reasoning_chars={self._last_reasoning_chars}, "
                f"max_tokens={self._max_tokens})"
            )

        json_text = _extract_json_object(content)
        return TailoredCvDraft.model_validate_json(json_text)

    async def draft_cv(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> TailoredCvDraft:
        prompt = build_cv_prompt(
            profile,
            offer,
            evidence,
            feedback,
            attempt,
            include_json_schema=True,
        )
        now = time.monotonic()
        saw_rate_limit = False
        min_retry_after: int | None = None
        last_error = ""

        # Prefer models not currently in 429 cooldown (shared across requests); if all are in cooldown, try them anyway
        ordered = [
            m
            for m in self._models
            if max(
                self._cooldown_until.get(m, 0.0),
                _SHARED_MODEL_COOLDOWN.get((self._provider_label, m), 0.0),
            )
            <= now
        ]
        if not ordered:
            ordered = list(self._models)

        for model_name in ordered:
            try:
                draft = await self._call_single_model(model_name, prompt)
                if draft is not None:
                    self._last_provider = f"{self._provider_label}:{model_name}"
                    self._cooldown_until.pop(model_name, None)
                    _SHARED_MODEL_COOLDOWN.pop((self._provider_label, model_name), None)
                    return draft
                last_error = f"{model_name} returned empty payload"
                logger.warning("%s model %s returned empty payload; trying next fallback.", self._provider_label, model_name)
            except Exception as exc:
                safe_msg = str(exc).replace(self._api_key, "***")[:240]
                last_error = f"{type(exc).__name__}: {safe_msg}"
                if _is_rate_limit_exception(exc):
                    saw_rate_limit = True
                    ra = getattr(exc, "retry_after", None)
                    cooldown_sec = min(_MODEL_COOLDOWN_SECONDS, max(5.0, float(ra))) if isinstance(ra, int) else _MODEL_COOLDOWN_SECONDS
                    until = time.monotonic() + cooldown_sec
                    self._cooldown_until[model_name] = until
                    _SHARED_MODEL_COOLDOWN[(self._provider_label, model_name)] = until
                    if isinstance(ra, int) and (min_retry_after is None or ra < min_retry_after):
                        min_retry_after = ra
                logger.warning(
                    "%s model %s failed (%s); falling back to next model.",
                    self._provider_label,
                    model_name,
                    last_error,
                )

        if saw_rate_limit:
            raise LlmRateLimitError(
                f"Limit zapytań AI ({self._provider_label}) został chwilowo wyczerpany. Spróbuj ponownie za chwilę.",
                retry_after=min_retry_after or 30,
                provider=self._provider_label,
            )
        raise LlmUnavailableError(
            f"Usługa AI ({self._provider_label}) jest chwilowo niedostępna ({last_error[:120]}).",
            provider=self._provider_label,
        )


class _GeminiExperienceItem(BaseModel):
    """Strict Gemini response-schema model forcing `highlights` to be required."""

    id: str = Field(..., min_length=1, description="Exact experience `id` from candidate_profile.experience.")
    highlights: list[str] = Field(
        ...,
        description="Non-empty list of rewritten 1st-person bullet points (include all max_highlights bullets).",
    )
    location: str | None = Field(default=None, description="Location string or null.")


class _GeminiProjectItem(BaseModel):
    """Strict Gemini response-schema model forcing `highlights` to be required."""

    id: str = Field(..., min_length=1, description="Exact project `id` from candidate_profile.projects.")
    highlights: list[str] = Field(
        ...,
        description="Non-empty list of rewritten 1st-person project bullet points (include all max_highlights bullets).",
    )
    description: str | None = Field(default=None, description="Concise 1-line project description in target language.")


class _GeminiCvDraft(BaseModel):
    """Strict Gemini response-schema model forcing skills, experience, projects & message to be required."""

    language: CvLanguage
    headline: str = Field(..., min_length=1, description="Concise role headline with top matched profile skills.")
    summary: str = Field(..., min_length=1, description="2-3 sentence 1st-person professional summary (<= 80 words).")
    skills: list[SkillGroup] = Field(..., description="2-3 natural technical skill categories using verbatim profile skills.")
    experience: list[_GeminiExperienceItem] = Field(
        ...,
        description="Every experience entry from candidate_profile.experience with all its rewritten highlights.",
    )
    projects: list[_GeminiProjectItem] = Field(
        ...,
        description="Relevant projects from candidate_profile.projects (all of them when profile has 1-2) with highlights.",
    )
    education: list[EducationTranslation] | None = None
    languages: list[LanguageTranslation] | None = None
    consent: str | None = None
    application_message: str = Field(
        ...,
        min_length=1,
        description="Natural 3-4 sentence 1st-person intro message to the recruiter (<= 85 words).",
    )


class GeminiLlmProvider:
    """Google Gemini structured-output CV drafter with ordered multi-model fallback chain & strict rate-limit errors."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-4-hydrogen",
        fallback_models: Sequence[str] = ("gemini-3.8-flash", "gemini-3.6-flash"),
        timeout_seconds: float = 45.0,
        reasoning_effort: str = "high",
        max_output_tokens: int = 8192,
    ) -> None:
        self._api_key = api_key
        chain: list[str] = []
        for candidate in (model, *fallback_models):
            clean = candidate.strip()
            if clean and clean not in chain:
                chain.append(clean)
        self._models: list[str] = chain or [model]
        self._timeout_seconds: float = max(2.0, float(timeout_seconds))
        self._reasoning_effort: str = (reasoning_effort or "high").strip().lower()
        self._max_output_tokens: int = max(1024, int(max_output_tokens))
        self._last_provider: str = f"gemini:{self._models[0]}"
        self._cooldown_until: dict[str, float] = {}

    @property
    def models(self) -> list[str]:
        return list(self._models)

    @property
    def provider_name(self) -> str:
        return self._last_provider

    def _build_thinking_config(self, types_mod: Any) -> Any | None:
        if self._reasoning_effort == "none":
            return None
        level_enum = getattr(types_mod, "ThinkingLevel", None)
        thinking_cls = getattr(types_mod, "ThinkingConfig", None)
        if level_enum is None or thinking_cls is None:
            return None
        level_map = {
            "low": getattr(level_enum, "LOW", None),
            "medium": getattr(level_enum, "MEDIUM", None),
            "high": getattr(level_enum, "HIGH", None),
        }
        chosen = level_map.get(self._reasoning_effort)
        if chosen is None:
            return None
        return thinking_cls(thinking_level=chosen)

    async def _call_single_model(self, model_name: str, prompt: str) -> TailoredCvDraft | None:
        from google import genai
        from google.genai import types

        timeout_ms = int(self._timeout_seconds * 1000)
        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        def _make_config(include_thinking: bool) -> Any:
            kwargs: dict[str, Any] = {
                "temperature": 0.25,
                "max_output_tokens": self._max_output_tokens,
                "response_mime_type": "application/json",
                "response_schema": _GeminiCvDraft,
            }
            if include_thinking:
                tc = self._build_thinking_config(types)
                if tc is not None:
                    kwargs["thinking_config"] = tc
            return types.GenerateContentConfig(**kwargs)

        try:
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=_make_config(include_thinking=True),
                    ),
                    timeout=self._timeout_seconds,
                )
            except Exception as first_exc:
                err_lower = str(first_exc).lower()
                if "thinking" in err_lower and self._reasoning_effort != "none":
                    logger.info(
                        "Gemini model %s rejected thinking_config; retrying without thinking_config.",
                        model_name,
                    )
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=_make_config(include_thinking=False),
                        ),
                        timeout=self._timeout_seconds,
                    )
                else:
                    raise

            if response.parsed is not None:
                parsed_obj = response.parsed
                raw_dict = parsed_obj.model_dump() if hasattr(parsed_obj, "model_dump") else parsed_obj
                return TailoredCvDraft.model_validate(raw_dict)
            if response.text:
                return TailoredCvDraft.model_validate_json(_extract_json_object(response.text))
            return None
        finally:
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
        prompt = build_cv_prompt(profile, offer, evidence, feedback, attempt, include_json_schema=False)
        now = time.monotonic()
        saw_rate_limit = False
        last_error = ""

        ordered = [
            m
            for m in self._models
            if max(
                self._cooldown_until.get(m, 0.0),
                _SHARED_MODEL_COOLDOWN.get(("gemini", m), 0.0),
            )
            <= now
        ]
        if not ordered:
            ordered = list(self._models)

        for model_name in ordered:
            try:
                draft = await self._call_single_model(model_name, prompt)
                if draft is not None:
                    self._last_provider = f"gemini:{model_name}"
                    self._cooldown_until.pop(model_name, None)
                    _SHARED_MODEL_COOLDOWN.pop(("gemini", model_name), None)
                    return draft
                last_error = f"{model_name} returned empty payload"
                logger.warning("Gemini model %s returned empty payload; trying next fallback.", model_name)
            except Exception as exc:
                safe_msg = str(exc).replace(self._api_key, "***")[:240]
                last_error = f"{type(exc).__name__}: {safe_msg}"
                if _is_rate_limit_exception(exc):
                    saw_rate_limit = True
                    until = time.monotonic() + _MODEL_COOLDOWN_SECONDS
                    self._cooldown_until[model_name] = until
                    _SHARED_MODEL_COOLDOWN[("gemini", model_name)] = until
                logger.warning(
                    "Gemini model %s failed (%s); falling back to next model.",
                    model_name,
                    last_error,
                )

        if saw_rate_limit:
            raise LlmRateLimitError(
                "Limit zapytań AI (Gemini) został chwilowo wyczerpany. Spróbuj ponownie za chwilę.",
                retry_after=60,
                provider="gemini",
            )
        raise LlmUnavailableError(
            f"Usługa AI (Gemini) jest chwilowo niedostępna ({last_error[:120]}).",
            provider="gemini",
        )


def get_llm_provider(settings: Settings | None = None) -> LlmProvider:
    """Factory returning the configured LLM provider."""
    cfg = settings or get_settings()
    eff = cfg.effective_llm_provider

    if eff == "nvidia" and cfg.nvidia_api_key:
        chain = cfg.nvidia_model_chain
        return OpenAICompatibleLlmProvider(
            provider_label="nvidia",
            base_url=cfg.nvidia_base_url,
            api_key=cfg.nvidia_api_key,
            model=chain[0],
            fallback_models=chain[1:],
            timeout_seconds=cfg.llm_timeout_seconds,
            reasoning_effort=cfg.llm_reasoning_effort,
            max_tokens=cfg.llm_max_tokens,
        )

    if eff == "cerebras" and cfg.cerebras_api_key:
        chain = cfg.cerebras_model_chain
        return OpenAICompatibleLlmProvider(
            provider_label="cerebras",
            base_url=cfg.cerebras_base_url,
            api_key=cfg.cerebras_api_key,
            model=chain[0],
            fallback_models=chain[1:],
            timeout_seconds=cfg.llm_timeout_seconds,
            reasoning_effort=cfg.llm_reasoning_effort,
            max_tokens=cfg.llm_max_tokens,
            use_max_completion_tokens=True,
            reasoning_format="parsed",
        )

    if eff == "groq" and cfg.groq_api_key:
        chain = cfg.groq_model_chain
        return OpenAICompatibleLlmProvider(
            provider_label="groq",
            base_url=cfg.groq_base_url,
            api_key=cfg.groq_api_key,
            model=chain[0],
            fallback_models=chain[1:],
            timeout_seconds=cfg.groq_timeout_seconds,
            reasoning_effort=cfg.llm_reasoning_effort,
            max_tokens=cfg.groq_max_tokens,
            use_max_completion_tokens=True,
            reasoning_format="parsed",
        )

    if eff == "openai_compat" and cfg.llm_api_key and cfg.llm_base_url and cfg.llm_model:
        chain = cfg.active_llm_models
        return OpenAICompatibleLlmProvider(
            provider_label="openai_compat",
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            model=chain[0],
            fallback_models=chain[1:],
            timeout_seconds=cfg.llm_timeout_seconds,
            reasoning_effort=cfg.llm_reasoning_effort,
            max_tokens=cfg.llm_max_tokens,
        )

    if eff == "gemini" and cfg.gemini_api_key:
        chain = cfg.gemini_model_chain
        return GeminiLlmProvider(
            api_key=cfg.gemini_api_key,
            model=chain[0],
            fallback_models=chain[1:],
            timeout_seconds=cfg.gemini_timeout_seconds,
            reasoning_effort=cfg.llm_reasoning_effort,
            max_output_tokens=cfg.llm_max_tokens,
        )

    return LocalTemplateLlmProvider()
