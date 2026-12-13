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
    LinkEntry,
    ProjectEntry,
)
from app.services.skills import SKILL_CATALOG, contains_term, is_jest_tech_mention, skill_key

MAX_SUMMARY_WORDS = 80
MAX_APPLICATION_MESSAGE_WORDS = 110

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

META_PROSE_PHRASES: tuple[str, ...] = (
    "dopasowane do oferty",
    "dopasowałem pod ofertę",
    "dopasowałam pod ofertę",
    "uporządkowałem pod kątem",
    "uporządkowałam pod kątem",
    "pod wymagania stanowiska",
    "aplikuję na stanowisko",
    "tailored to this role",
    "tailored for this offer",
    "prioritized for this job",
)

# Common Polish inflected forms of catalog technologies (catches hallucinations like "w Dockerze", "w Javie")
_POLISH_TECH_INFLECTIONS: tuple[tuple[str, str], ...] = (
    ("docker", "dockerze"),
    ("docker", "dockera"),
    ("docker", "dockerem"),
    ("kubernetes", "kubernetesie"),
    ("kubernetes", "kubernetesa"),
    ("kubernetes", "kubernetesem"),
    ("java", "javie"),
    ("java", "javy"),
    ("java", "javą"),
    ("java", "jawie"),
    ("python", "pythonie"),
    ("python", "pythona"),
    ("python", "pythonem"),
    ("postgresql", "postgresie"),
    ("postgresql", "postgresa"),
    ("postgresql", "postgresqla"),
    ("postgresql", "postgresqlu"),
    ("kafka", "kafce"),
    ("kafka", "kafki"),
    ("kafka", "kafką"),
    ("redis", "redisie"),
    ("redis", "redisa"),
    ("terraform", "terraformie"),
    ("terraform", "terraforma"),
    ("angular", "angularze"),
    ("angular", "angulara"),
    ("react", "reakcie"),
    ("react", "reactcie"),
    ("react", "reacta"),
    ("typescript", "typescripcie"),
    ("typescript", "typescriptcie"),
    ("typescript", "typescripta"),
    ("javascript", "javascripcie"),
    ("javascript", "javascriptcie"),
    ("javascript", "javascripta"),
    ("linux", "linuksie"),
    ("linux", "linuxie"),
    ("linux", "linuxa"),
    ("azure", "azurze"),
    ("kotlin", "kotlinie"),
    ("kotlin", "kotlina"),
    ("rust", "ruście"),
    ("rust", "rustcie"),
    ("django", "djangiem"),
    ("flask", "flasku"),
    ("flask", "flaska"),
    ("graphql", "graphqla"),
    ("graphql", "graphqlu"),
    ("mongodb", "mongo"),
)

_CEFR_RE = re.compile(r"\b[ABC][12]\b", re.IGNORECASE)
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
    for canonical, inflected in _POLISH_TECH_INFLECTIONS:
        if contains_term(text, inflected):
            found.add(skill_key(canonical))
    return found


def _collect_substantive_profile_strings(
    profile: CandidateProfile,
    *,
    include_dates_and_cefr: bool = True,
) -> list[str]:
    """Collect profile strings relevant for numeric/tech evidence (excluding phone/email/filename)."""
    parts: list[str] = [profile.role, profile.summary, *profile.skills]
    for exp in profile.experience:
        parts.extend(
            [
                exp.role,
                exp.company,
                exp.location or "",
                *([exp.start, exp.end or "", exp.dates_display or ""] if include_dates_and_cefr else []),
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
                *([proj.dates or ""] if include_dates_and_cefr else []),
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
                *([edu.start, edu.end or "", edu.dates_display or ""] if include_dates_and_cefr else []),
            ]
        )
    for lang in profile.languages:
        level_pl = lang.level if include_dates_and_cefr else _CEFR_RE.sub("", lang.level)
        level_en = (lang.level_en or "") if include_dates_and_cefr else _CEFR_RE.sub("", lang.level_en or "")
        parts.extend([lang.name, level_pl, lang.name_en or "", level_en])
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
        entry_label = "project" if section == "projects" else "experience"
        for orig_id in by_id:
            if orig_id not in seen:
                problems.append(
                    f'{section}: "{orig_id}" is missing; include every {entry_label} entry from the profile'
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
    require_all_projects = 1 <= len(profile.projects) <= 2
    _check_items("projects", profile.projects, draft.projects, problems, require_all=require_all_projects)
    if profile.projects and not draft.projects and not require_all_projects:
        problems.append(
            f"projects: draft omitted all projects, but profile has {len(profile.projects)}; "
            "include at least 1 relevant project with highlights"
        )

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

    if len(draft.headline) > 240:
        problems.append(f"headline: {len(draft.headline)} chars, allowed at most 240")
    if len(draft.summary) > 3000:
        problems.append(f"summary: {len(draft.summary)} chars, allowed at most 3000")
    if len(draft.skills) > 12:
        problems.append(f"skills: {len(draft.skills)} groups, allowed at most 12")
    if draft.consent and len(draft.consent) > 600:
        problems.append(f"consent: {len(draft.consent)} chars, allowed at most 600")
    if draft.application_message:
        if len(draft.application_message) > 1200:
            problems.append(
                f"application_message: {len(draft.application_message)} chars, allowed at most 1200"
            )
        msg_words = [w for w in draft.application_message.split() if w]
        if len(msg_words) > MAX_APPLICATION_MESSAGE_WORDS:
            problems.append(
                f"application_message: {len(msg_words)} words, allowed at most {MAX_APPLICATION_MESSAGE_WORDS}"
            )
    if draft.languages:
        for idx, lg in enumerate(draft.languages):
            if len(lg.name) > 64 or len(lg.level) > 64:
                problems.append(f"languages {idx + 1}: name and level must be at most 64 chars")
    for exp_item in draft.experience:
        for h in exp_item.highlights:
            if len(h) > 400:
                problems.append(f'experience "{exp_item.id}": highlight exceeds 400 chars ({len(h)})')
    for proj_item in draft.projects:
        if proj_item.description and len(proj_item.description) > 300:
            problems.append(f'projects "{proj_item.id}": description exceeds 300 chars')
        for h in proj_item.highlights:
            if len(h) > 400:
                problems.append(f'projects "{proj_item.id}": highlight exceeds 400 chars ({len(h)})')

    # 4. Summary length, generic buzzwords, invented numbers, and invented technologies
    summary_words = [w for w in draft.summary.split() if w]
    if len(summary_words) > MAX_SUMMARY_WORDS:
        problems.append(
            f"summary: {len(summary_words)} words, allowed at most {MAX_SUMMARY_WORDS}"
        )

    profile_substantive = _collect_substantive_profile_strings(profile, include_dates_and_cefr=True)
    profile_joined = " ".join(profile_substantive)
    profile_metric_strings = _collect_substantive_profile_strings(profile, include_dates_and_cefr=False)
    known_numbers = set(_NUMBER_RE.findall(" ".join(profile_metric_strings)))
    # Also allow explicit 4-digit years from profile dates (e.g. 2023) without leaking month/CEFR digits like 2 or 10
    for token in _NUMBER_RE.findall(profile_joined):
        if len(token) == 4 and token.startswith(("19", "20")):
            known_numbers.add(token)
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
    if draft.application_message and draft.application_message.strip():
        checked_texts.append(("application_message", draft.application_message, True))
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
        if where in ("headline", "summary"):
            for meta in META_PROSE_PHRASES:
                if meta in lower:
                    problems.append(
                        f'{where}: "{meta}" sounds like meta-commentary about tailoring; state real work directly'
                    )
        num_text = _CEFR_RE.sub("", text) if where.startswith("languages ") else text
        for num in _NUMBER_RE.findall(num_text):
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


_PL_LOCATION_TO_EN: dict[str, str] = {
    "zdalnie": "Remote",
    "praca zdalna": "Remote",
    "hybryda": "Hybrid",
    "hybrydowo": "Hybrid",
    "stacjonarnie": "On-site",
    "warszawa": "Warsaw",
    "kraków": "Krakow",
    "krakow": "Krakow",
    "wrocław": "Wroclaw",
    "wroclaw": "Wroclaw",
    "gdańsk": "Gdansk",
    "gdansk": "Gdansk",
    "poznań": "Poznan",
    "poznan": "Poznan",
    "łódź": "Lodz",
    "lodz": "Lodz",
    "polska": "Poland",
}


def _resolve_experience_location(
    orig: ExperienceEntry,
    chosen_location: str | None,
    language: str,
) -> str | None:
    """Resolve canonical experience location, translating Polish work-mode/city words in EN CVs."""
    if not orig.location:
        return None
    if language == "en":
        if chosen_location and chosen_location.strip():
            cleaned = chosen_location.strip()
            mapped = _PL_LOCATION_TO_EN.get(cleaned.lower())
            if mapped:
                return mapped[:120]
            return cleaned[:120]
        if orig.location_en:
            return orig.location_en[:120]
        mapped_orig = _PL_LOCATION_TO_EN.get(orig.location.strip().lower())
        return (mapped_orig or orig.location)[:120]
    return (chosen_location.strip() if chosen_location and chosen_location.strip() else orig.location)[:120]


def apply_tailored_cv(
    profile: CandidateProfile,
    draft: TailoredCvDraft,
    *,
    clamp_highlights: bool = True,
) -> CvContent:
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
    links = [
        LinkEntry(label=lnk.label[:60], url=lnk.url.strip()[:300])
        for lnk in profile.links
        if lnk.url.strip()
    ][:10]

    # Map skills with canonical profile spelling, strictly stripping any unowned/duplicate skills
    skills: list[SkillGroup] = []
    seen_skill_keys: set[str] = set()
    for group in draft.skills[:12]:
        clean_group_skills: list[str] = []
        for s in group.skills:
            k = skill_key(s)
            if not k or k in seen_skill_keys:
                continue
            if k not in spelling:
                continue
            seen_skill_keys.add(k)
            clean_group_skills.append(spelling.get(k, s)[:64])
        if clean_group_skills:
            skills.append(SkillGroup(name=(group.name.strip() or "Technologie")[:120], skills=clean_group_skills[:60]))

    # Materialize experience newest-first (preserve every canonical job even if draft omitted it)
    materialized_exp: list[ExperienceEntry] = []
    for orig in profile.experience[:25]:
        chosen = chosen_exp.get(orig.id)
        if chosen is None:
            fallback_hl = [
                h[:400]
                for h in (
                    orig.highlights_en
                    if (draft.language == "en" and orig.highlights_en)
                    else orig.highlights
                )
            ][:15]
            materialized_exp.append(
                orig.model_copy(
                    update={
                        "highlights": fallback_hl,
                        "location": _resolve_experience_location(orig, None, draft.language),
                    }
                )
            )
            continue
        clean_hl = [
            (h.strip()[:400] if clamp_highlights else h.strip())
            for h in chosen.highlights
            if h.strip()
        ][:15]
        # Safety net: never wipe out a job's verified highlights with an empty list
        if not clean_hl:
            clean_hl = [
                h[:400]
                for h in (
                    orig.highlights_en
                    if (draft.language == "en" and orig.highlights_en)
                    else orig.highlights
                )
                if h.strip()
            ][:15]
        materialized_exp.append(
            orig.model_copy(
                update={
                    "highlights": clean_hl,
                    "location": _resolve_experience_location(orig, chosen.location, draft.language),
                }
            )
        )
    materialized_exp = _sort_newest_first(materialized_exp)

    # Materialize projects in draft order (deduplicated by id)
    materialized_projects: list[ProjectEntry] = []
    seen_proj_ids: set[str] = set()
    for p_item in draft.projects:
        if len(materialized_projects) >= 20:
            break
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
        proj_hl = [
            (h.strip()[:400] if clamp_highlights else h.strip())
            for h in p_item.highlights
            if h.strip()
        ][:15]
        if not proj_hl:
            proj_hl = [
                h[:400]
                for h in (
                    orig_p.highlights_en
                    if (draft.language == "en" and orig_p.highlights_en)
                    else orig_p.highlights
                )
                if h.strip()
            ][:15]
        materialized_projects.append(
            orig_p.model_copy(
                update={
                    "description": (desc or "").strip().rstrip(".")[:300],
                    "highlights": proj_hl,
                }
            )
        )

    # Final safety net: if the draft omitted all projects despite profile having them, preserve canonical projects
    if clamp_highlights and not materialized_projects and profile.projects:
        for orig_p in profile.projects[:2]:
            fallback_desc = (
                orig_p.description_en
                if draft.language == "en" and orig_p.description_en
                else orig_p.description
            )
            fallback_proj_hl = [
                h[:400]
                for h in (
                    orig_p.highlights_en
                    if (draft.language == "en" and orig_p.highlights_en)
                    else orig_p.highlights
                )
                if h.strip()
            ][:15]
            materialized_projects.append(
                orig_p.model_copy(
                    update={
                        "description": (fallback_desc or "").strip().rstrip(".")[:300],
                        "highlights": fallback_proj_hl,
                    }
                )
            )

    # Materialize education
    materialized_edu: list[EducationEntry] = []
    for idx, orig_ed in enumerate(profile.education[:10]):
        tr = draft.education[idx] if draft.education and idx < len(draft.education) else None
        if tr:
            inst = (
                tr.institution
                or (
                    orig_ed.institution_en
                    if draft.language == "en" and orig_ed.institution_en
                    else orig_ed.institution
                )
            )[:200]
            fallback_field = (
                orig_ed.field_en or orig_ed.field
                if draft.language == "en"
                else orig_ed.field
            )
            field_val = tr.field if (tr.field is not None and orig_ed.field) else fallback_field
            materialized_edu.append(
                orig_ed.model_copy(
                    update={
                        "institution": inst,
                        "degree": tr.degree[:120],
                        "field": field_val[:160] if field_val else None,
                    }
                )
            )
        elif draft.language == "en":
            materialized_edu.append(
                orig_ed.model_copy(
                    update={
                        "institution": (orig_ed.institution_en or orig_ed.institution)[:200],
                        "degree": (orig_ed.degree_en or orig_ed.degree)[:120],
                        "field": (orig_ed.field_en or orig_ed.field)[:160]
                        if (orig_ed.field_en or orig_ed.field)
                        else None,
                    }
                )
            )
        else:
            materialized_edu.append(orig_ed)
    materialized_edu = _sort_newest_first(materialized_edu)

    # Materialize languages
    materialized_langs: list[LanguageEntry] = []
    for idx, orig_lang in enumerate(profile.languages[:10]):
        tr_l = draft.languages[idx] if draft.languages and idx < len(draft.languages) else None
        if tr_l:
            materialized_langs.append(LanguageEntry(name=tr_l.name[:64], level=tr_l.level[:64]))
        elif draft.language == "en":
            materialized_langs.append(
                LanguageEntry(
                    name=(orig_lang.name_en or orig_lang.name)[:64],
                    level=(orig_lang.level_en or orig_lang.level)[:64],
                )
            )
        else:
            materialized_langs.append(LanguageEntry(name=orig_lang.name[:64], level=orig_lang.level[:64]))

    return CvContent(
        language=draft.language,
        basics=CvBasics(
            name=profile.name[:160],
            email=email[:160],
            phone=None,
            location=location[:120] if location else None,
            links=links,
        ),
        headline=draft.headline.strip()[:240],
        summary=draft.summary.strip()[:3000],
        skills=skills[:12],
        experience=materialized_exp[:25],
        projects=materialized_projects[:20],
        education=materialized_edu[:10],
        languages=materialized_langs[:10],
        consent=draft.consent.strip()[:600] if draft.consent and draft.consent.strip() else None,
        application_message=(
            draft.application_message.strip()[:1200]
            if draft.application_message and draft.application_message.strip()
            else None
        ),
    )
