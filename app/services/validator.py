"""Strict deterministic zero-hallucination CV validator and profile applier."""

from __future__ import annotations

import re
from typing import Any

from app.schemas.cv import CvBasics, CvContent, SkillGroup, TailoredCvDraft
from app.schemas.profile import (
    CandidateProfile,
    EducationEntry,
    ExperienceEntry,
    LanguageEntry,
    ProjectEntry,
)
from app.services.skills import SKILL_CATALOG, contains_term, is_jest_tech_mention, skill_key

MAX_SUMMARY_WORDS = 80

GENERIC_PHRASES: tuple[str, ...] = (
    "passionate",
    "results-driven",
    "results-oriented",
    "visionary",
    "synergy",
    "go-getter",
    "team player",
    "hard-working",
    "hardworking",
    "self-motivated",
    "successfully",
    "pasjonat",
    "zorientowany na rezultat",
    "zorientowana na rezultat",
    "nastawiony na rezultat",
    "nastawiona na rezultat",
    "wizjoner",
    "synergi",
    "skutecznie",
    "komunikatywn",
    "odporny na stres",
    "odporna na stres",
)

META_SKILL_GROUP_PHRASES: tuple[str, ...] = (
    "dopasowane",
    "pasujące",
    "pasujace",
    "do oferty",
    "dla oferty",
    "pod ofertę",
    "pod oferte",
    "matched",
    "tailored",
    "for this role",
)

_NUMBER_RE = re.compile(r"[0-9]+")


def _extract_catalog_skills_in_text(text: str) -> set[str]:
    """Return canonical skill keys explicitly mentioned in text."""
    found: set[str] = set()
    for entry in SKILL_CATALOG:
        for alias in entry.aliases:
            if alias == "go":
                if re.search(
                    r"(?:^|[^\w+#.])Go(?!-to-market)(?:$|(?![\w+#])(?!\.\w))",
                    text,
                ):
                    found.add(skill_key(entry.canonical))
                    break
            elif alias == "jest":
                if is_jest_tech_mention(text):
                    found.add(skill_key(entry.canonical))
                    break
            elif alias in ("ts", "js"):
                upper = alias.upper()
                if re.search(
                    rf"(?:^|[^\w+#.]){upper}(?:$|(?![\w+#])(?!\.\w))",
                    text,
                ):
                    found.add(skill_key(entry.canonical))
                    break
            elif contains_term(text, alias):
                found.add(skill_key(entry.canonical))
                break
    return found


def _collect_substantive_profile_strings(profile: CandidateProfile) -> list[str]:
    """Collect profile strings relevant for numeric/tech evidence (excluding phone/email/filename)."""
    parts: list[str] = [profile.role, profile.summary, *profile.skills]
    for exp in profile.experience:
        parts.extend(
            [
                exp.role,
                exp.company,
                exp.location or "",
                exp.start,
                exp.end or "",
                exp.dates_display or "",
                *exp.highlights,
                *exp.highlights_en,
            ]
        )
    for proj in profile.projects:
        parts.extend(
            [
                proj.name,
                proj.description,
                proj.description_en or "",
                proj.dates or "",
                *proj.highlights,
                *proj.highlights_en,
            ]
        )
    for edu in profile.education:
        parts.extend(
            [
                edu.institution,
                edu.institution_en or "",
                edu.degree,
                edu.degree_en or "",
                edu.field or "",
                edu.field_en or "",
                edu.start,
                edu.end or "",
                edu.dates_display or "",
            ]
        )
    for lang in profile.languages:
        parts.extend([lang.name, lang.level, lang.name_en or "", lang.level_en or ""])
    return [p for p in parts if p]


def _check_items(
    section: str,
    source: list[ExperienceEntry] | list[ProjectEntry],
    chosen: list[Any],
    problems: list[str],
    require_all: bool,
) -> None:
    by_id = {item.id: item for item in source}
    seen: set[str] = set()

    for item in chosen:
        original = by_id.get(item.id)
        if original is None:
            valid_ids = ", ".join(by_id.keys()) or "none"
            problems.append(f'{section}: unknown id "{item.id}" (profile ids: {valid_ids})')
            continue
        if item.id in seen:
            problems.append(f'{section}: "{item.id}" is listed twice')
            continue
        seen.add(item.id)

        available = max(len(original.highlights), len(original.highlights_en))
        min_allowed = min(1, available)
        max_allowed = available
        count = len(item.highlights)
        if count < min_allowed or count > max_allowed:
            bounds = str(max_allowed) if min_allowed == max_allowed else f"{min_allowed}-{max_allowed}"
            problems.append(
                f'{section} "{item.id}": {count} highlights, allowed {bounds} (profile has {available})'
            )

    if require_all:
        for orig_id in by_id:
            if orig_id not in seen:
                problems.append(
                    f'{section}: "{orig_id}" is missing; include every experience entry from the profile'
                )


def validate_tailored_cv(
    profile: CandidateProfile,
    draft: TailoredCvDraft,
    *,
    expected_language: str | None = None,
) -> list[str]:
    """Deterministically verify that `draft` contains zero hallucinations relative to `profile`.

    Returns an empty list when completely verified; otherwise returns concrete violation messages
    that are fed directly back into the LangGraph retry loop.
    """
    problems: list[str] = []

    if expected_language and draft.language != expected_language:
        problems.append(
            f'language: draft language "{draft.language}" does not match target language "{expected_language}"'
        )

    # 1. Every skill in draft.skills must exist in profile.skills (canonicalized) and be unique
    known_skills = {skill_key(s) for s in profile.skills if s.strip()}
    used_skills: set[str] = set()
    unknown_skill_found = False

    if known_skills and not draft.skills:
        problems.append("skills: draft has no skill groups, but the profile defines skills")

    for group in draft.skills:
        group_name_lower = group.name.lower()
        for meta_phrase in META_SKILL_GROUP_PHRASES:
            if meta_phrase in group_name_lower:
                problems.append(
                    f'skill group "{group.name}": never mention offer matching on a CV; '
                    'use a natural technical category like "Backend", "Frontend", "Technologie główne", or "Core Technologies"'
                )
                break
        for skill in group.skills:
            key = skill_key(skill)
            if key not in known_skills:
                problems.append(f'skills: "{skill}" is not in the candidate profile')
                unknown_skill_found = True
            elif key in used_skills:
                problems.append(f'skills: "{skill}" is listed twice')
            used_skills.add(key)

    if unknown_skill_found:
        allowed = ", ".join(profile.skills) if profile.skills else "none"
        problems.append(f"skills allowed (from profile): {allowed}")

    # 2. Experience & Project IDs, completeness, and highlight count bounds
    _check_items("experience", profile.experience, draft.experience, problems, require_all=True)
    _check_items("projects", profile.projects, draft.projects, problems, require_all=False)

    # 3. Translation integrity (never fabricate missing location, field, or extra education/languages)
    exp_by_id = {e.id: e for e in profile.experience}
    for exp_item in draft.experience:
        orig_exp = exp_by_id.get(exp_item.id)
        if exp_item.location is not None and orig_exp is not None and not orig_exp.location:
            problems.append(f'experience "{exp_item.id}": location given, but profile job has none')

    if draft.education is not None:
        if len(draft.education) != len(profile.education):
            problems.append(
                f"education: {len(draft.education)} entries, profile has {len(profile.education)}"
            )
        else:
            for idx, edu_tr in enumerate(draft.education):
                if edu_tr.field is not None and not profile.education[idx].field:
                    problems.append(f"education {idx + 1}: field given, but profile entry has none")

    if draft.languages is not None and len(draft.languages) != len(profile.languages):
        problems.append(
            f"languages: {len(draft.languages)} entries, profile has {len(profile.languages)}"
        )

    # 4. Summary length, generic buzzwords, invented numbers, and invented technologies
    summary_words = [w for w in draft.summary.split() if w]
    if len(summary_words) > MAX_SUMMARY_WORDS:
        problems.append(
            f"summary: {len(summary_words)} words, allowed at most {MAX_SUMMARY_WORDS}"
        )

    profile_substantive = _collect_substantive_profile_strings(profile)
    profile_joined = " ".join(profile_substantive)
    known_numbers = set(_NUMBER_RE.findall(profile_joined))
    allowed_tech_keys = known_skills | _extract_catalog_skills_in_text(profile_joined)

    # Exempt verbatim candidate-authored bullets from GENERIC_PHRASES rejection
    verbatim_bullets = {
        b.strip().lower()
        for exp in profile.experience
        for b in (*exp.highlights, *exp.highlights_en)
        if b.strip()
    } | {
        b.strip().lower()
        for proj in profile.projects
        for b in (*proj.highlights, *proj.highlights_en)
        if b.strip()
    }

    checked_texts: list[tuple[str, str, bool]] = [
        ("headline", draft.headline, True),
        ("summary", draft.summary, True),
    ]
    for group in draft.skills:
        checked_texts.append((f'skill group "{group.name}"', group.name, False))
    for exp_item in draft.experience:
        if exp_item.location:
            checked_texts.append((f'experience "{exp_item.id}" location', exp_item.location, False))
        for h in exp_item.highlights:
            if not h.strip():
                problems.append(f'experience "{exp_item.id}": contains empty highlight')
                continue
            checked_texts.append(
                (f'experience "{exp_item.id}"', h, h.strip().lower() not in verbatim_bullets)
            )
    for proj_item in draft.projects:
        if proj_item.description:
            checked_texts.append((f'projects "{proj_item.id}"', proj_item.description, True))
        for h in proj_item.highlights:
            if not h.strip():
                problems.append(f'projects "{proj_item.id}": contains empty highlight')
                continue
            checked_texts.append(
                (f'projects "{proj_item.id}"', h, h.strip().lower() not in verbatim_bullets)
            )
    if draft.education:
        for idx, edu_tr in enumerate(draft.education):
            for fld_name, fld_val in (
                ("institution", edu_tr.institution),
                ("degree", edu_tr.degree),
                ("field", edu_tr.field),
            ):
                if fld_val:
                    checked_texts.append((f"education {idx + 1} {fld_name}", fld_val, False))
    if draft.languages:
        for idx, lang_tr in enumerate(draft.languages):
            checked_texts.append((f"languages {idx + 1}", f"{lang_tr.name} {lang_tr.level}", False))

    for where, text, check_buzzwords in checked_texts:
        lower = text.lower()
        if check_buzzwords:
            for phrase in GENERIC_PHRASES:
                if phrase in lower:
                    problems.append(
                        f'{where}: "{phrase}" sounds like generic AI filler; state concrete work instead'
                    )
        for num in _NUMBER_RE.findall(text):
            if num not in known_numbers:
                problems.append(
                    f'{where}: number "{num}" is not in the candidate profile; never invent metrics'
                )
        mentioned_tech = _extract_catalog_skills_in_text(text)
        for tech_key in sorted(mentioned_tech):
            if tech_key not in allowed_tech_keys:
                problems.append(
                    f'{where}: technology "{tech_key}" is not in the candidate profile'
                )

    # Guard draft.consent against prompt-injected technologies or fabricated experience claims
    if draft.consent:
        for tech_key in sorted(_extract_catalog_skills_in_text(draft.consent)):
            if tech_key not in allowed_tech_keys:
                problems.append(
                    f'consent: technology "{tech_key}" is not in the candidate profile'
                )
        for m in re.finditer(r"(\d+)\s*(?:years?|lat|lata|%)", draft.consent, flags=re.IGNORECASE):
            if m.group(1) not in known_numbers:
                problems.append(
                    f'consent: number "{m.group(1)}" is not in the candidate profile'
                )

    return problems


def _sort_newest_first(items: list[Any]) -> list[Any]:
    """Sort entries by start date descending while keeping original order for ties."""
    def sort_key(pair: tuple[int, Any]) -> tuple[str, int]:
        idx, item = pair
        start = getattr(item, "start", "") or ""
        # Normalize YYYY-MM or MM.YYYY to sortable string
        m = re.match(r"^(\d{2})\.(\d{4})$", start)
        norm = f"{m.group(2)}-{m.group(1)}" if m else start
        return (norm, -idx)

    indexed = list(enumerate(items))
    indexed.sort(key=sort_key, reverse=True)
    return [item for _, item in indexed]


def apply_tailored_cv(profile: CandidateProfile, draft: TailoredCvDraft) -> CvContent:
    """Materialize a verified `TailoredCvDraft` against the canonical `CandidateProfile`.

    Always preserves canonical names, companies, dates, links, and profile skill spellings.
    """
    spelling = {skill_key(s): s for s in profile.skills if s.strip()}
    chosen_exp = {e.id: e for e in draft.experience}
    proj_by_id = {p.id: p for p in profile.projects}

    email = profile.email.strip()
    location = (
        profile.location_en
        if draft.language == "en" and profile.location_en
        else profile.location
    )
    links = [{"label": lnk.label, "url": lnk.url} for lnk in profile.links if lnk.url.strip()]

    # Map skills with canonical profile spelling, strictly stripping any unowned/duplicate skills
    skills: list[SkillGroup] = []
    seen_skill_keys: set[str] = set()
    for group in draft.skills:
        clean_group_skills: list[str] = []
        for s in group.skills:
            k = skill_key(s)
            if not k or k in seen_skill_keys:
                continue
            if k not in spelling:
                continue
            seen_skill_keys.add(k)
            clean_group_skills.append(spelling.get(k, s))
        if clean_group_skills:
            skills.append(SkillGroup(name=group.name, skills=clean_group_skills))

    # Materialize experience newest-first (preserve every canonical job even if draft omitted it)
    materialized_exp: list[ExperienceEntry] = []
    for orig in profile.experience:
        chosen = chosen_exp.get(orig.id)
        if chosen is None:
            fallback_hl = list(
                orig.highlights_en
                if (draft.language == "en" and orig.highlights_en)
                else orig.highlights
            )
            materialized_exp.append(orig.model_copy(update={"highlights": fallback_hl}))
            continue
        clean_hl = [h.strip() for h in chosen.highlights if h.strip()]
        materialized_exp.append(
            orig.model_copy(
                update={
                    "highlights": clean_hl,
                    "location": chosen.location if (chosen.location and orig.location) else orig.location,
                }
            )
        )
    materialized_exp = _sort_newest_first(materialized_exp)

    # Materialize projects in draft order (deduplicated by id)
    materialized_projects: list[ProjectEntry] = []
    seen_proj_ids: set[str] = set()
    for p_item in draft.projects:
        if p_item.id in seen_proj_ids:
            continue
        orig_p = proj_by_id.get(p_item.id)
        if orig_p is None:
            continue
        seen_proj_ids.add(p_item.id)
        desc = p_item.description
        if not desc:
            desc = (
                orig_p.description_en
                if draft.language == "en" and orig_p.description_en
                else orig_p.description
            )
        materialized_projects.append(
            orig_p.model_copy(
                update={
                    "description": desc,
                    "highlights": [h.strip() for h in p_item.highlights if h.strip()],
                }
            )
        )

    # Materialize education
    materialized_edu: list[EducationEntry] = []
    for idx, orig_ed in enumerate(profile.education):
        tr = draft.education[idx] if draft.education and idx < len(draft.education) else None
        if tr:
            inst = tr.institution or (
                orig_ed.institution_en
                if draft.language == "en" and orig_ed.institution_en
                else orig_ed.institution
            )
            fallback_field = (
                orig_ed.field_en or orig_ed.field
                if draft.language == "en"
                else orig_ed.field
            )
            materialized_edu.append(
                orig_ed.model_copy(
                    update={
                        "institution": inst,
                        "degree": tr.degree,
                        "field": tr.field if (tr.field is not None and orig_ed.field) else fallback_field,
                    }
                )
            )
        elif draft.language == "en":
            materialized_edu.append(
                orig_ed.model_copy(
                    update={
                        "institution": orig_ed.institution_en or orig_ed.institution,
                        "degree": orig_ed.degree_en or orig_ed.degree,
                        "field": orig_ed.field_en or orig_ed.field,
                    }
                )
            )
        else:
            materialized_edu.append(orig_ed)
    materialized_edu = _sort_newest_first(materialized_edu)

    # Materialize languages
    materialized_langs: list[LanguageEntry] = []
    for idx, orig_lang in enumerate(profile.languages):
        tr_l = draft.languages[idx] if draft.languages and idx < len(draft.languages) else None
        if tr_l:
            materialized_langs.append(LanguageEntry(name=tr_l.name, level=tr_l.level))
        elif draft.language == "en":
            materialized_langs.append(
                LanguageEntry(
                    name=orig_lang.name_en or orig_lang.name,
                    level=orig_lang.level_en or orig_lang.level,
                )
            )
        else:
            materialized_langs.append(LanguageEntry(name=orig_lang.name, level=orig_lang.level))

    return CvContent(
        language=draft.language,
        basics=CvBasics(
            name=profile.name,
            email=email,
            phone=profile.phone,
            location=location,
            links=links,
        ),
        headline=draft.headline,
        summary=draft.summary,
        skills=skills,
        experience=materialized_exp,
        projects=materialized_projects,
        education=materialized_edu,
        languages=materialized_langs,
        consent=draft.consent,
    )
