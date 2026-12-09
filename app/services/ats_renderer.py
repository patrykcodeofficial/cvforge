"""Monochrome ATS Layout A HTML renderer (1:1 port of JobNow template.ts) and 1-page A4 checker."""

from __future__ import annotations

import html as html_lib
import math
import re
from dataclasses import dataclass

from app.schemas.cv import CvContent, CvLanguage
from app.services.pdf_export import (
    PdfMeasurement,
    measure_weasyprint_pages,
    measure_weasyprint_pages_async,
)

# A4 geometry: 210x297mm with 15mm margins -> 180x267mm printable box (~756pt height)
PAGE_WIDTH_MM = 210
PAGE_HEIGHT_MM = 297
PAGE_MARGIN_MM = 15
PRINTABLE_HEIGHT_PT = (PAGE_HEIGHT_MM - 2 * PAGE_MARGIN_MM) * (72.0 / 25.4)  # ~756.85 pt

LABELS: dict[CvLanguage, dict[str, str]] = {
    "pl": {
        "summary": "Podsumowanie",
        "skills": "Umiejętności",
        "experience": "Doświadczenie",
        "projects": "Projekty",
        "education": "Edukacja",
        "languages": "Języki",
        "present": "obecnie",
    },
    "en": {
        "summary": "Summary",
        "skills": "Skills",
        "experience": "Experience",
        "projects": "Projects",
        "education": "Education",
        "languages": "Languages",
        "present": "present",
    },
}

SEPARATOR = " · "
DATE_RANGE = " – "

# Exact Layout A monochrome CSS from JobNow/mcp/src/cv/template.ts
STYLE = f"""
@page {{ size: A4; margin: {PAGE_MARGIN_MM}mm; }}
html {{ font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.4; color: #000; }}
body {{ margin: 0; display: flow-root; }}
h1, h2, p, ul {{ margin: 0; }}
a {{ color: inherit; text-decoration: none; }}
h1 {{ font-size: 20pt; font-weight: 600; line-height: 1.2; }}
.headline {{ font-size: 11pt; margin-top: 2pt; }}
.contact {{ color: #555; margin-top: 3pt; }}
.list span {{ white-space: nowrap; }}
h2 {{ font-size: 11pt; font-weight: 600; margin: 11pt 0 4pt; padding-bottom: 2pt; border-bottom: 0.75pt solid #ccc; break-after: avoid; }}
.item + .item {{ margin-top: 6pt; }}
.item {{ break-inside: avoid; }}
.row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12pt; }}
.when {{ color: #555; white-space: nowrap; }}
ul {{ padding-left: 13pt; margin-top: 2pt; }}
li + li {{ margin-top: 1pt; }}
.consent {{ color: #555; font-size: 8pt; margin-top: 12pt; }}
""".strip()


def escape_html(text: str) -> str:
    return html_lib.escape(text or "", quote=True)


def display_url(url: str) -> str:
    """'https://www.github.com/jan/' -> 'github.com/jan'."""
    cleaned = re.sub(r"^https?://", "", url or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"^www\.", "", cleaned, flags=re.IGNORECASE)
    return cleaned.rstrip("/")


def _format_month_year(year_month: str) -> str:
    """'2024-03' -> '03.2024'; passes already-formatted dates through."""
    m = re.match(r"^(\d{4})-(\d{2})$", year_month.strip())
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    return year_month.strip()


def format_date_range(
    start: str,
    end: str | None,
    present_label: str,
    dates_display: str | None = None,
) -> str | None:
    if dates_display:
        return dates_display
    if not start:
        return None
    start_str = _format_month_year(start)
    end_clean = end.strip() if isinstance(end, str) else ""
    end_str = present_label if not end_clean else _format_month_year(end_clean)
    return f"{start_str}{DATE_RANGE}{end_str}"


_SAFE_HREF_RE = re.compile(r"^(?:https?://|mailto:)", re.IGNORECASE)


def _is_safe_href(href: str) -> bool:
    cleaned = (href or "").strip()
    if not cleaned or any(ord(ch) < 32 for ch in cleaned):
        return False
    return _SAFE_HREF_RE.match(cleaned) is not None


def _link(href: str, text: str) -> str:
    cleaned = (href or "").strip()
    if not _is_safe_href(cleaned):
        return escape_html(text)
    return f'<a href="{escape_html(cleaned)}">{escape_html(text)}</a>'


def _section(title: str, body: str) -> str:
    return f"<section>\n<h2>{escape_html(title)}</h2>\n{body}\n</section>"


def _inline_list(html_items: list[str], class_name: str = "list") -> str:
    joined = SEPARATOR.join(f"<span>{item}</span>" for item in html_items)
    return f'<p class="{class_name}">{joined}</p>'


def _bullets(items: list[str]) -> str:
    if not items:
        return ""
    lis = "".join(f"<li>{escape_html(i)}</li>" for i in items)
    return f"<ul>{lis}</ul>"


def _row(title: str, details: list[str | None], note_html: str | None) -> str:
    rest = ", ".join(d for d in details if d)
    left = f"<p><strong>{escape_html(title)}</strong>{escape_html(SEPARATOR + rest) if rest else ''}</p>"
    right = "" if note_html is None else f'<p class="when">{note_html}</p>'
    return f'<div class="row">{left}{right}</div>'


def render_cv_html(cv: CvContent) -> str:
    """Render a standalone monochrome ATS Layout A HTML document matching template.ts."""
    label = LABELS[cv.language]
    basics = cv.basics

    contact_items: list[str] = []
    if basics.location:
        contact_items.append(escape_html(basics.location))
    if basics.email:
        contact_items.append(_link(f"mailto:{basics.email}", basics.email))
    if basics.phone:
        contact_items.append(escape_html(basics.phone))
    for lnk in basics.links:
        url = lnk.url if hasattr(lnk, "url") else lnk.get("url", "")
        if url:
            contact_items.append(_link(url, display_url(url)))

    sections: list[str] = []
    if cv.summary and cv.summary.strip():
        sections.append(_section(label["summary"], f"<p>{escape_html(cv.summary)}</p>"))

    if cv.skills:
        skill_lines = "\n".join(
            f"<p><strong>{escape_html(g.name)}:</strong> {escape_html(', '.join(g.skills))}</p>"
            for g in cv.skills
        )
        sections.append(_section(label["skills"], skill_lines))

    if cv.experience:
        exp_items: list[str] = []
        for job in cv.experience:
            when = format_date_range(job.start, job.end, label["present"], job.dates_display)
            when_html = escape_html(when) if when else None
            exp_items.append(
                f'<div class="item">{_row(job.role, [job.company, job.location], when_html)}{_bullets(job.highlights)}</div>'
            )
        sections.append(_section(label["experience"], "\n".join(exp_items)))

    if cv.projects:
        proj_items: list[str] = []
        for proj in cv.projects:
            note_html: str | None = None
            if proj.url:
                note_html = _link(proj.url, display_url(proj.url))
            elif proj.dates:
                note_html = escape_html(proj.dates)
            proj_items.append(
                f'<div class="item">{_row(proj.name, [proj.description or None], note_html)}{_bullets(proj.highlights)}</div>'
            )
        sections.append(_section(label["projects"], "\n".join(proj_items)))

    if cv.education:
        edu_items: list[str] = []
        for edu in cv.education:
            when = format_date_range(edu.start, edu.end, label["present"], edu.dates_display)
            when_html = escape_html(when) if when else None
            edu_items.append(
                f'<div class="item">{_row(edu.institution, [edu.degree or None, edu.field], when_html)}</div>'
            )
        sections.append(_section(label["education"], "\n".join(edu_items)))

    if cv.languages:
        lang_html = [escape_html(f"{lang.name} ({lang.level})") for lang in cv.languages]
        sections.append(_section(label["languages"], _inline_list(lang_html)))

    if cv.consent:
        sections.append(f'<p class="consent">{escape_html(cv.consent)}</p>')

    contact_block = f'{_inline_list(contact_items, "list contact")}\n' if contact_items else ""
    body_sections = "\n".join(sections)
    return (
        f"<!DOCTYPE html>\n"
        f'<html lang="{cv.language}">\n'
        f"<head>\n"
        f'<meta charset="utf-8">\n'
        f"<title>{escape_html(f'{basics.name} – CV')}</title>\n"
        f"<style>{STYLE}</style>\n"
        f"</head>\n"
        f"<body>\n"
        f"<header>\n"
        f"<h1>{escape_html(basics.name)}</h1>\n"
        f'<p class="headline">{escape_html(cv.headline)}</p>\n'
        f"{contact_block}"
        f"</header>\n"
        f"{body_sections}\n"
        f"</body>\n"
        f"</html>\n"
    )


@dataclass(frozen=True)
class PageFitResult:
    fits_one_page: bool
    page_fill: float
    measured_by: str  # "weasyprint" | "budget"
    hint: str | None = None


def _estimate_pt_height(cv: CvContent) -> float:
    """Calibrated vertical height estimation in pt for 10pt Segoe UI / Arial on 180mm A4 body."""
    line_pt = 14.0  # 10pt * 1.4
    chars_per_line = 92.0
    bullet_chars_per_line = 86.0

    def wrapped_lines(text: str, width: float = chars_per_line) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / width))

    # Header: h1 (24pt) + headline (1+ lines) + contact (1+ lines)
    contact_parts = [
        p
        for p in (
            cv.basics.location,
            cv.basics.email,
            cv.basics.phone,
            *(display_url(lnk.url if hasattr(lnk, "url") else lnk.get("url", "")) for lnk in cv.basics.links),
        )
        if p
    ]
    contact_len = len(SEPARATOR.join(contact_parts))
    height = (
        24.0
        + wrapped_lines(cv.headline, 76.0) * 16.0
        + (wrapped_lines("x" * contact_len, 96.0) * 14.0 if contact_len else 0.0)
        + 4.0
    )

    # Summary section
    if cv.summary and cv.summary.strip():
        height += 28.0 + wrapped_lines(cv.summary) * line_pt

    # Skills section
    if cv.skills:
        height += 28.0
        for g in cv.skills:
            line = f"{g.name}: {', '.join(g.skills)}"
            height += wrapped_lines(line) * line_pt

    # Experience section
    if cv.experience:
        height += 28.0
        for idx, job in enumerate(cv.experience):
            if idx > 0:
                height += 6.0
            row_len = len(job.role) + len(job.company or "") + len(job.location or "") + 18
            height += wrapped_lines("x" * row_len, 82.0) * line_pt  # title row
            if job.highlights:
                height += 2.0
                for b_idx, bullet in enumerate(job.highlights):
                    if b_idx > 0:
                        height += 1.0
                    height += wrapped_lines(bullet, bullet_chars_per_line) * line_pt

    # Projects section
    if cv.projects:
        height += 28.0
        for idx, proj in enumerate(cv.projects):
            if idx > 0:
                height += 6.0
            proj_row_len = len(proj.name) + len(proj.description or "") + len(proj.url or proj.dates or "") + 6
            height += wrapped_lines("x" * proj_row_len, 82.0) * line_pt
            if proj.highlights:
                height += 2.0
                for b_idx, bullet in enumerate(proj.highlights):
                    if b_idx > 0:
                        height += 1.0
                    height += wrapped_lines(bullet, bullet_chars_per_line) * line_pt

    # Education section
    if cv.education:
        height += 28.0
        for idx, _edu in enumerate(cv.education):
            if idx > 0:
                height += 6.0
            height += line_pt

    # Languages section
    if cv.languages:
        height += 28.0
        lang_line = SEPARATOR.join(f"{lg.name} ({lg.level})" for lg in cv.languages)
        height += wrapped_lines(lang_line) * line_pt

    # Consent footer
    if cv.consent:
        height += 12.0 + wrapped_lines(cv.consent, 110.0) * 11.2

    return height


def _build_page_fit_result(page_fill: float, wp: PdfMeasurement) -> PageFitResult:
    if wp.available and wp.pages is not None:
        fits = wp.pages <= 1
        hint = (
            None
            if fits
            else f"CV rendered to {wp.pages} A4 pages; shorten summary or trim secondary highlights/projects to fit 1 page."
        )
        return PageFitResult(
            fits_one_page=fits,
            page_fill=page_fill,
            measured_by="weasyprint",
            hint=hint,
        )

    fits = page_fill <= 0.98
    hint = (
        None
        if fits
        else f"Estimated A4 fill is {int(page_fill * 100)}% (>98%); shorten summary or trim secondary highlights/projects to fit 1 page."
    )
    return PageFitResult(
        fits_one_page=fits,
        page_fill=page_fill,
        measured_by="budget",
        hint=hint,
    )


def check_one_page_fit(cv: CvContent, rendered_html: str) -> PageFitResult:
    """Check whether the rendered ATS CV fits cleanly on 1 A4 page (sync)."""
    estimated_pt = _estimate_pt_height(cv)
    page_fill = round(estimated_pt / PRINTABLE_HEIGHT_PT, 3)
    wp = measure_weasyprint_pages(rendered_html)
    return _build_page_fit_result(page_fill, wp)


async def check_one_page_fit_async(cv: CvContent, rendered_html: str) -> PageFitResult:
    """Check 1-page A4 fit without blocking the asyncio event loop or bypassing PDF semaphore."""
    estimated_pt = _estimate_pt_height(cv)
    page_fill = round(estimated_pt / PRINTABLE_HEIGHT_PT, 3)
    wp = await measure_weasyprint_pages_async(rendered_html)
    return _build_page_fit_result(page_fill, wp)
