"""Zero-dependency partial JSON repair & live CV preview builder for Gemini streaming."""

from __future__ import annotations

import json
import re
from typing import Any

from app.schemas.offer import ParsedOffer
from app.schemas.profile import CandidateProfile
from app.services.skills import skill_key

_JSON_NUMBER_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_FENCE_START_RE = re.compile(r"^```(?:json)?\s*", flags=re.IGNORECASE)
_FENCE_END_RE = re.compile(r"\s*```\s*$")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_STREAM_FIELDS = ("headline", "summary", "skills", "experience", "projects", "consent")


def parse_partial_json_object(raw: str) -> dict[str, Any] | None:
    """Safely close and parse an incomplete JSON object prefix streamed from an LLM.

    Handles mid-string cuts, incomplete escape sequences (``\\`` or ``\\u12``),
    trailing commas, dangling object keys/colons, incomplete primitive tokens
    (``true``/``false``/``null``/numbers), and arbitrarily nested arrays/objects.
    Returns ``None`` if no valid JSON object prefix can be recovered.
    """
    if not raw or not isinstance(raw, str):
        return None

    text = raw.strip()
    if not text:
        return None

    if text.startswith("```"):
        text = _FENCE_START_RE.sub("", text, count=1)
        text = _FENCE_END_RE.sub("", text, count=1).strip()

    first_brace = text.find("{")
    if first_brace == -1:
        return None
    if first_brace > 0:
        # Reject non-object JSON roots such as "[1, 2]" before "{"
        prefix = text[:first_brace].strip()
        if prefix:
            return None
        text = text[first_brace:]

    # Fast path for already-complete JSON objects
    try:
        parsed_fast = json.loads(text)
        return parsed_fast if isinstance(parsed_fast, dict) else None
    except json.JSONDecodeError:
        pass

    out: list[str] = []
    stack: list[dict[str, Any]] = []
    in_string = False
    escape = False
    unicode_rem = 0
    in_prim = False
    prim_chars: list[str] = []

    def _mark_value_complete() -> None:
        if not stack:
            return
        top = stack[-1]
        top["state"] = "OBJ_COMMA_OR_END" if top["kind"] == "{" else "ARR_COMMA_OR_END"

    for ch in text:
        if in_string:
            if escape:
                escape = False
                if ch == "u":
                    unicode_rem = 4
                out.append(ch)
            elif unicode_rem > 0:
                if ch in _HEX_CHARS:
                    unicode_rem -= 1
                    out.append(ch)
                else:
                    # Truncate cleanly before corrupt unicode escape
                    break
            elif ch == "\\":
                escape = True
                out.append(ch)
            elif ch == '"':
                in_string = False
                out.append(ch)
                if stack and stack[-1]["kind"] == "{" and stack[-1]["state"] in ("OBJ_KEY_OR_END", "OBJ_KEY"):
                    stack[-1]["state"] = "OBJ_COLON"
                else:
                    _mark_value_complete()
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) >= 0x20:
                out.append(ch)
            continue

        if in_prim:
            if ch in " \t\r\n,}]":
                in_prim = False
                prim_chars.clear()
                _mark_value_complete()
            else:
                prim_chars.append(ch)
                out.append(ch)
                continue

        if ch in " \t\r\n":
            out.append(ch)
            continue

        if ch == "{":
            out.append(ch)
            stack.append({"kind": "{", "state": "OBJ_KEY_OR_END", "rollback_idx": len(out)})
        elif ch == "[":
            out.append(ch)
            stack.append({"kind": "[", "state": "ARR_VALUE_OR_END", "rollback_idx": len(out)})
        elif ch == "}":
            out.append(ch)
            if stack and stack[-1]["kind"] == "{":
                stack.pop()
                _mark_value_complete()
                if not stack:
                    break
        elif ch == "]":
            out.append(ch)
            if stack and stack[-1]["kind"] == "[":
                stack.pop()
                _mark_value_complete()
        elif ch == ":":
            out.append(ch)
            if stack and stack[-1]["kind"] == "{":
                stack[-1]["state"] = "OBJ_VALUE"
        elif ch == ",":
            if stack:
                stack[-1]["rollback_idx"] = len(out)
                stack[-1]["state"] = "OBJ_KEY" if stack[-1]["kind"] == "{" else "ARR_VALUE"
            out.append(ch)
        elif ch == '"':
            in_string = True
            out.append(ch)
        else:
            in_prim = True
            prim_chars = [ch]
            out.append(ch)

    # EOF repair: close or roll back any incomplete token
    if in_string:
        if escape and out:
            out.pop()
        elif unicode_rem > 0:
            trim_len = 2 + (4 - unicode_rem)
            if trim_len <= len(out):
                del out[-trim_len:]

        if stack and stack[-1]["kind"] == "{" and stack[-1]["state"] in ("OBJ_KEY_OR_END", "OBJ_KEY"):
            rb = stack[-1]["rollback_idx"]
            if rb <= len(out):
                del out[rb:]
            stack[-1]["state"] = "OBJ_COMMA_OR_END"
        else:
            out.append('"')
            _mark_value_complete()
    elif in_prim:
        prim = "".join(prim_chars)
        if prim in ("true", "false", "null") or _JSON_NUMBER_RE.match(prim):
            _mark_value_complete()
        elif stack:
            rb = stack[-1]["rollback_idx"]
            if rb <= len(out):
                del out[rb:]
            _mark_value_complete()

    if stack and stack[-1]["state"] in ("OBJ_KEY", "OBJ_COLON", "OBJ_VALUE", "ARR_VALUE"):
        rb = stack[-1]["rollback_idx"]
        if rb <= len(out):
            del out[rb:]
        _mark_value_complete()

    for frame in reversed(stack):
        out.append("}" if frame["kind"] == "{" else "]")

    repaired = "".join(out)
    try:
        parsed = json.loads(repaired)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _detect_active_field(partial_draft: dict[str, Any]) -> str:
    """Detect which CV section is actively being written from JSON key order & content."""
    keys = list(partial_draft.keys())
    if not keys:
        return "headline"

    last_key = keys[-1]
    for key in reversed(keys):
        if key not in _STREAM_FIELDS:
            continue
        val = partial_draft.get(key)
        if key == "consent":
            if isinstance(val, str) and val:
                return "consent"
            continue
        if key == last_key:
            return key
        if isinstance(val, str) and val:
            return key
        if isinstance(val, list) and len(val) > 0:
            return key

    return "headline"


def build_partial_cv_preview(
    partial_draft: dict[str, Any],
    profile: CandidateProfile,
    offer: ParsedOffer,
) -> tuple[dict[str, Any], str]:
    """Merge a partial streamed LLM draft with canonical profile metadata for live A4 preview.

    Returns ``(preview_cv_dict, active_field)`` where ``preview_cv_dict`` matches the
    ``CvContent`` JSON shape expected by the frontend A4 sheet renderer and
    ``active_field`` is one of ``headline``, ``summary``, ``skills``, ``experience``,
    ``projects``, or ``consent``.
    """
    raw_lang = partial_draft.get("language")
    lang = raw_lang if raw_lang in ("pl", "en") else offer.language
    is_en = lang == "en"

    location = profile.location_en if (is_en and profile.location_en) else profile.location
    basics = {
        "name": profile.name,
        "email": profile.email.strip(),
        "phone": profile.phone,
        "location": location,
        "links": [{"label": lnk.label, "url": lnk.url} for lnk in profile.links if lnk.url.strip()],
    }

    headline = partial_draft.get("headline")
    headline_str = headline if isinstance(headline, str) else ""

    summary = partial_draft.get("summary")
    summary_str = summary if isinstance(summary, str) else ""

    # Skills: map canonical spelling when matched, keep live partial tokens smoothly while typing
    spelling = {skill_key(s): s for s in profile.skills if s.strip()}
    skills_out: list[dict[str, Any]] = []
    seen_skill_keys: set[str] = set()
    raw_skills = partial_draft.get("skills")
    if isinstance(raw_skills, list):
        for group in raw_skills:
            if not isinstance(group, dict):
                continue
            g_name = group.get("name")
            name_str = g_name if isinstance(g_name, str) else ""
            raw_items = group.get("skills")
            clean_items: list[str] = []
            if isinstance(raw_items, list):
                for s in raw_items:
                    if not isinstance(s, str) or not s.strip():
                        continue
                    k = skill_key(s)
                    if k and k in spelling:
                        if k in seen_skill_keys:
                            continue
                        seen_skill_keys.add(k)
                        clean_items.append(spelling[k])
                    else:
                        clean_items.append(s)
            if name_str or clean_items:
                skills_out.append({"name": name_str, "skills": clean_items})

    # Experience: attach canonical role/company/dates by ID as each entry streams in
    exp_by_id = {e.id: e for e in profile.experience}
    exp_out: list[dict[str, Any]] = []
    seen_exp_ids: set[str] = set()
    raw_exp = partial_draft.get("experience")
    if isinstance(raw_exp, list):
        for item in raw_exp:
            if not isinstance(item, dict):
                continue
            eid = item.get("id")
            if not isinstance(eid, str) or eid in seen_exp_ids:
                continue
            orig = exp_by_id.get(eid)
            if orig is None:
                continue
            seen_exp_ids.add(eid)
            raw_hl = item.get("highlights")
            highlights = (
                [h for h in raw_hl if isinstance(h, str) and h]
                if isinstance(raw_hl, list)
                else []
            )
            loc = item.get("location")
            resolved_loc = loc if (isinstance(loc, str) and loc and orig.location) else orig.location
            exp_out.append(
                {
                    "id": orig.id,
                    "role": orig.role,
                    "company": orig.company,
                    "location": resolved_loc,
                    "start": orig.start,
                    "end": orig.end,
                    "dates_display": orig.dates_display,
                    "highlights": highlights,
                    "highlights_en": [],
                }
            )

    # Projects: attach canonical project name/url/dates by ID as each entry streams in
    proj_by_id = {p.id: p for p in profile.projects}
    proj_out: list[dict[str, Any]] = []
    seen_proj_ids: set[str] = set()
    raw_proj = partial_draft.get("projects")
    if isinstance(raw_proj, list):
        for item in raw_proj:
            if not isinstance(item, dict):
                continue
            pid = item.get("id")
            if not isinstance(pid, str) or pid in seen_proj_ids:
                continue
            orig_p = proj_by_id.get(pid)
            if orig_p is None:
                continue
            seen_proj_ids.add(pid)
            raw_desc = item.get("description")
            if isinstance(raw_desc, str) and raw_desc:
                desc = raw_desc
            else:
                desc = (
                    orig_p.description_en
                    if (is_en and orig_p.description_en)
                    else orig_p.description
                )
            raw_hl = item.get("highlights")
            highlights = (
                [h for h in raw_hl if isinstance(h, str) and h]
                if isinstance(raw_hl, list)
                else []
            )
            proj_out.append(
                {
                    "id": orig_p.id,
                    "name": orig_p.name,
                    "description": desc,
                    "description_en": None,
                    "url": orig_p.url,
                    "dates": orig_p.dates,
                    "highlights": highlights,
                    "highlights_en": [],
                }
            )

    # Education: materialize once the stream reaches education / languages / consent
    edu_out: list[dict[str, Any]] = []
    if any(k in partial_draft for k in ("education", "languages", "consent")):
        raw_edu = partial_draft.get("education")
        tr_edu_list = raw_edu if isinstance(raw_edu, list) else []
        for idx, orig_ed in enumerate(profile.education):
            tr = tr_edu_list[idx] if idx < len(tr_edu_list) and isinstance(tr_edu_list[idx], dict) else None
            if tr:
                inst = tr.get("institution") or (
                    orig_ed.institution_en
                    if (is_en and orig_ed.institution_en)
                    else orig_ed.institution
                )
                deg = tr.get("degree") or (
                    orig_ed.degree_en if (is_en and orig_ed.degree_en) else orig_ed.degree
                )
                fallback_field = (
                    (orig_ed.field_en or orig_ed.field) if is_en else orig_ed.field
                )
                raw_field = tr.get("field")
                field_val = (
                    raw_field
                    if (isinstance(raw_field, str) and raw_field and orig_ed.field)
                    else fallback_field
                )
            elif is_en:
                inst = orig_ed.institution_en or orig_ed.institution
                deg = orig_ed.degree_en or orig_ed.degree
                field_val = orig_ed.field_en or orig_ed.field
            else:
                inst = orig_ed.institution
                deg = orig_ed.degree
                field_val = orig_ed.field

            edu_out.append(
                {
                    "institution": inst,
                    "institution_en": None,
                    "degree": deg,
                    "degree_en": None,
                    "field": field_val,
                    "field_en": None,
                    "start": orig_ed.start,
                    "end": orig_ed.end,
                    "dates_display": orig_ed.dates_display,
                }
            )

    # Languages: materialize once the stream reaches languages / consent
    lang_out: list[dict[str, Any]] = []
    if any(k in partial_draft for k in ("languages", "consent")):
        raw_langs = partial_draft.get("languages")
        tr_lang_list = raw_langs if isinstance(raw_langs, list) else []
        for idx, orig_lang in enumerate(profile.languages):
            tr_l = (
                tr_lang_list[idx]
                if idx < len(tr_lang_list) and isinstance(tr_lang_list[idx], dict)
                else None
            )
            if tr_l and isinstance(tr_l.get("name"), str) and tr_l.get("name"):
                l_name = tr_l["name"]
                l_level = tr_l.get("level") if isinstance(tr_l.get("level"), str) and tr_l.get("level") else orig_lang.level
            elif is_en:
                l_name = orig_lang.name_en or orig_lang.name
                l_level = orig_lang.level_en or orig_lang.level
            else:
                l_name = orig_lang.name
                l_level = orig_lang.level
            lang_out.append(
                {
                    "name": l_name,
                    "level": l_level,
                    "name_en": None,
                    "level_en": None,
                }
            )

    raw_consent = partial_draft.get("consent")
    consent_str = raw_consent if isinstance(raw_consent, str) and raw_consent else None

    preview_cv: dict[str, Any] = {
        "language": lang,
        "basics": basics,
        "headline": headline_str,
        "summary": summary_str,
        "skills": skills_out,
        "experience": exp_out,
        "projects": proj_out,
        "education": edu_out,
        "languages": lang_out,
        "consent": consent_str,
    }
    return preview_cv, _detect_active_field(partial_draft)
