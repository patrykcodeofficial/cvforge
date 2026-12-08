"""Real PDF CV parser using pypdf to extract structured CandidateProfile data."""

from __future__ import annotations

import io
import re

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.schemas.profile import (
    CandidateProfile,
    EducationEntry,
    ExperienceEntry,
    LanguageEntry,
    LinkEntry,
    ProjectEntry,
)
from app.services.skills import extract_skills_from_text

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?:(?<!\d)\+\d{1,3}[\s-]?(?:\d[\s-]?){8,11}(?!\d)|"
    r"(?<!\d)\d{3}[\s-]\d{3}[\s-]\d{3}(?!\d))"
)
_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com/in)/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/?",
    re.IGNORECASE,
)
_DATE_RANGE_RE = re.compile(
    r"((?:\d{2}\.\d{4}|\d{4}-\d{2}|\d{4})\s*[–—-]\s*(?:\d{2}\.\d{4}|\d{4}-\d{2}|\d{4}|obecnie|present))",
    re.IGNORECASE,
)

MAX_PDF_PAGES = 20
MAX_PDF_TEXT_CHARS = 60_000

_ROLE_KEYWORDS = (
    "developer",
    "engineer",
    "architect",
    "programmer",
    "programista",
    "intern",
    "stażysta",
    "stazysta",
    "analyst",
    "analityk",
    "scientist",
    "devops",
    "full-stack",
    "fullstack",
    "frontend",
    "backend",
    "qa",
    "tester",
)

_SECTION_HEADERS = {
    "experience": ("doświadczenie", "doswiadczenie", "experience", "work experience", "employment"),
    "projects": ("projekty", "projects", "selected projects"),
    "education": ("edukacja", "wykształcenie", "wyksztalcenie", "education"),
    "languages": ("języki", "jezyki", "languages"),
    "skills": ("umiejętności", "umiejetnosci", "skills", "technologie", "technologies", "tech stack"),
    "summary": ("podsumowanie", "o mnie", "summary", "profile", "about"),
}


def _detect_section_header(line: str) -> str | None:
    cleaned = re.sub(r"[:\s]+$", "", line.strip()).lower()
    if len(cleaned) > 36:
        return None
    for sec, aliases in _SECTION_HEADERS.items():
        if cleaned in aliases:
            return sec
    return None


def _infer_name_from_filename(filename: str) -> str:
    base = re.sub(r"\.pdf$", "", filename or "", flags=re.IGNORECASE)
    base = re.sub(r"(?:^|[\s_-])(?:cv|resume|zyciorys|202\d)(?:[\s_-]|$)", " ", base, flags=re.IGNORECASE)
    base = re.sub(r"[_-]+", " ", base)
    words = [w for w in base.split() if re.match(r"^[A-Za-zÀ-ž]{2,}$", w)]
    if 2 <= len(words) <= 3:
        return " ".join(w.capitalize() for w in words[:2])
    return "Kandydat"


def parse_cv_text(
    text: str,
    file_name: str = "uploaded.pdf",
    *,
    assume_experience_body: bool = False,
    fallback_role: str = "",
) -> CandidateProfile:
    """Parse extracted plain CV text into a structured CandidateProfile."""
    bounded_text = (text or "")[:MAX_PDF_TEXT_CHARS]
    lines = [line.strip() for line in bounded_text.splitlines() if line.strip()]

    email_match = _EMAIL_RE.search(bounded_text)
    email = email_match.group(0) if email_match else ""

    phone_match = _PHONE_RE.search(bounded_text)
    phone = phone_match.group(0).strip() if phone_match else None

    # Extract GitHub / LinkedIn links
    links: list[LinkEntry] = []
    seen_urls: set[str] = set()
    for match in _URL_RE.finditer(bounded_text):
        raw = match.group(0).rstrip("/")
        full = raw if raw.startswith("http") else f"https://{raw}"
        if full.lower() not in seen_urls:
            seen_urls.add(full.lower())
            label = "GitHub" if "github.com" in full.lower() else "LinkedIn"
            links.append(LinkEntry(label=label, url=full[:300]))

    name = ""
    name_line_idx = -1
    role = fallback_role.strip()
    location: str | None = None

    if not assume_experience_body:
        # Candidate name: usually first non-empty line without @ or digits and 2-4 words
        for idx, line in enumerate(lines[:6]):
            if "@" in line or "http" in line.lower() or _detect_section_header(line):
                continue
            words = line.split()
            if 2 <= len(words) <= 4 and not any(ch.isdigit() for ch in line) and len(line) <= 48:
                name = line
                name_line_idx = idx
                break
        if not name:
            name = _infer_name_from_filename(file_name)

        # Candidate role: look in header lines right after name
        if not role:
            for line in lines[max(0, name_line_idx + 1) : name_line_idx + 5]:
                if "@" in line or "http" in line.lower() or _detect_section_header(line):
                    continue
                if any(kw in line.lower() for kw in _ROLE_KEYWORDS) and len(line) <= 90:
                    role = line.split("·")[0].strip()
                    break

        # Detect location from top header lines
        for city in ("Warszawa", "Warsaw", "Kraków", "Krakow", "Wrocław", "Wroclaw", "Gdańsk", "Gdansk", "Poznań", "Poznan", "Katowice", "Łódź", "Lodz"):
            if re.search(rf"\b{re.escape(city)}\b", "\n".join(lines[:8]), flags=re.IGNORECASE):
                location = city
                break
    else:
        name = _infer_name_from_filename(file_name)

    # Extract canonical IT skills across entire text
    skills = extract_skills_from_text(bounded_text)

    # Split lines into logical sections
    buckets: dict[str, list[str]] = {
        "summary": [],
        "experience": [],
        "projects": [],
        "education": [],
        "languages": [],
        "skills": [],
    }
    current_sec: str | None = "experience" if assume_experience_body else None
    body_lines = lines if assume_experience_body else lines[max(0, name_line_idx + 1) :]
    for line in body_lines:
        header = _detect_section_header(line)
        if header is not None:
            current_sec = header
            continue
        if current_sec is not None:
            buckets[current_sec].append(line)

    # Parse experience entries
    experience: list[ExperienceEntry] = []
    cur_exp: ExperienceEntry | None = None
    for line in buckets["experience"]:
        if re.match(r"^[-•*▪]\s+", line):
            bullet = re.sub(r"^[-•*▪]\s+", "", line).strip()
            if cur_exp is None:
                cur_exp = ExperienceEntry(id=f"exp-{len(experience) + 1}", role=role or "Software Developer")
                experience.append(cur_exp)
            cur_exp.highlights.append(bullet)
            continue

        date_m = _DATE_RANGE_RE.search(line)
        clean_header = _DATE_RANGE_RE.sub("", line).strip(" ()·-|—–")
        looks_like_header = date_m is not None or (
            len(clean_header) <= 96 and ("·" in line or "|" in line or "—" in line)
        )
        if looks_like_header and clean_header:
            parts = re.split(r"\s*[·|—]\s*", clean_header, maxsplit=1)
            entry_role = parts[0].strip()
            company = ""
            entry_loc: str | None = None
            if len(parts) > 1:
                sub = [p.strip() for p in parts[1].split(",", maxsplit=1)]
                company = sub[0]
                if len(sub) > 1:
                    entry_loc = sub[1]
            dates_str = date_m.group(1).strip() if date_m else None
            cur_exp = ExperienceEntry(
                id=f"exp-{len(experience) + 1}",
                role=entry_role[:160],
                company=company[:140],
                location=entry_loc[:120] if entry_loc else None,
                dates_display=dates_str,
                highlights=[],
            )
            experience.append(cur_exp)
        else:
            if cur_exp is None:
                cur_exp = ExperienceEntry(
                    id=f"exp-{len(experience) + 1}",
                    role=(role or "Software Developer")[:160],
                )
                experience.append(cur_exp)
            if len(cur_exp.highlights) < 15:
                cur_exp.highlights.append(line[:400])

    # Parse project entries
    projects: list[ProjectEntry] = []
    cur_proj: ProjectEntry | None = None
    for line in buckets["projects"]:
        if re.match(r"^[-•*▪]\s+", line):
            bullet = re.sub(r"^[-•*▪]\s+", "", line).strip()
            if cur_proj is None:
                cur_proj = ProjectEntry(id=f"proj-{len(projects) + 1}", name="Projekt")
                projects.append(cur_proj)
            cur_proj.highlights.append(bullet)
            continue
        url_m = _URL_RE.search(line)
        proj_url = None
        clean_line = line
        if url_m:
            raw_u = url_m.group(0).rstrip("/")
            proj_url = raw_u if raw_u.startswith("http") else f"https://{raw_u}"
            clean_line = line.replace(url_m.group(0), "").strip(" ()·-|—–")
        looks_like_header = len(clean_line) <= 96 and ("·" in clean_line or "|" in clean_line or "—" in clean_line or cur_proj is None)
        if looks_like_header and clean_line:
            parts = re.split(r"\s*[·|—]\s*", clean_line, maxsplit=1)
            cur_proj = ProjectEntry(
                id=f"proj-{len(projects) + 1}",
                name=parts[0].strip(),
                description=parts[1].strip() if len(parts) > 1 else "",
                url=proj_url,
                highlights=[],
            )
            projects.append(cur_proj)
        elif cur_proj is not None:
            cur_proj.highlights.append(line)

    # Parse education entries
    education: list[EducationEntry] = []
    for line in buckets["education"]:
        clean = re.sub(r"^[-•*▪]\s+", "", line).strip()
        if not clean:
            continue
        date_m = _DATE_RANGE_RE.search(clean)
        dates_str = date_m.group(1).strip() if date_m else None
        without_dates = _DATE_RANGE_RE.sub("", clean).strip(" ()·-|—–")
        parts = re.split(r"\s*[·|—]\s*", without_dates, maxsplit=1)
        inst = parts[0].strip()
        degree = ""
        field: str | None = None
        if len(parts) > 1:
            sub = [p.strip() for p in parts[1].split(",", maxsplit=1)]
            degree = sub[0]
            if len(sub) > 1:
                field = sub[1]
        if inst:
            education.append(
                EducationEntry(
                    institution=inst,
                    degree=degree,
                    field=field,
                    dates_display=dates_str,
                )
            )

    # Parse languages
    languages: list[LanguageEntry] = []
    for line in buckets["languages"]:
        clean = re.sub(r"^[-•*▪]\s+", "", line).strip()
        for chunk in re.split(r"\s*[·|,]\s*", clean):
            chunk = chunk.strip()
            if not chunk:
                continue
            m = re.match(r"^(.+?)\s*\(([^)]+)\)$", chunk)
            if m:
                languages.append(LanguageEntry(name=m.group(1).strip(), level=m.group(2).strip()))
            else:
                parts = chunk.split(None, 1)
                if len(parts) == 2:
                    languages.append(LanguageEntry(name=parts[0], level=parts[1]))

    summary = " ".join(buckets["summary"]).strip()
    if not role:
        role = f"Software Developer ({', '.join(skills[:2])})" if skills else "Software Developer"

    return CandidateProfile(
        file_name=file_name,
        name=name,
        email=email,
        phone=phone,
        location=location,
        role=role,
        summary=summary,
        links=links,
        skills=skills,
        experience=experience,
        projects=projects,
        education=education,
        languages=languages,
    )


def parse_freeform_experience_text(
    raw_text: str,
    *,
    fallback_role: str = "",
    file_name: str = "manual.txt",
) -> CandidateProfile:
    """Parse freeform manual-form experience/projects text without dropping headerless lines."""
    return parse_cv_text(
        raw_text,
        file_name=file_name,
        assume_experience_body=True,
        fallback_role=fallback_role,
    )


def parse_pdf_bytes(pdf_bytes: bytes, file_name: str = "uploaded.pdf") -> CandidateProfile:
    """Extract text from real PDF bytes via pypdf (bounded pages & chars) into CandidateProfile."""
    if not pdf_bytes or not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Uploaded file is not a valid PDF document.")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise ValueError("PDF file is password-protected and cannot be read.")
        extracted_pages: list[str] = []
        total_chars = 0
        for page in reader.pages[:MAX_PDF_PAGES]:
            page_text = page.extract_text() or ""
            if page_text.strip():
                remaining = MAX_PDF_TEXT_CHARS - total_chars
                if remaining <= 0:
                    break
                sliced = page_text[:remaining]
                extracted_pages.append(sliced)
                total_chars += len(sliced)
    except ValueError:
        raise
    except (PyPdfError, OSError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            "Uploaded PDF is corrupted or uses an unsupported format."
        ) from exc

    full_text = "\n".join(extracted_pages).strip()
    if not full_text:
        raise ValueError("PDF contains no extractable text (scanned image PDFs require OCR).")

    return parse_cv_text(full_text, file_name=file_name)
