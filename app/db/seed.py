"""Seed data: 16 realistic Polish IT offers + canonical demo candidate profile."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import JobOfferModel
from app.schemas.profile import (
    CandidateProfile,
    EducationEntry,
    ExperienceEntry,
    LanguageEntry,
    LinkEntry,
    ProjectEntry,
)
from app.services.embeddings import EmbeddingProvider, LocalHashEmbeddingProvider
from app.services.skills import canonical_skill_name, skill_key, strip_diacritics

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)
_YEAR_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")

SEED_OFFERS: list[dict[str, object]] = [
    {
        "slug": "nordcraft-junior-frontend-react",
        "title": "Junior Frontend Developer (React)",
        "company": "NordCraft Studio",
        "city": "Warszawa",
        "work_mode": "Zdalnie",
        "salary": "9 000 – 12 000 PLN",
        "seniority": "junior",
        "language": "pl",
        "keywords": ["React", "TypeScript", "Tailwind CSS", "REST API", "Next.js", "Git"],
        "description": (
            "Junior Frontend Developer (React / TypeScript) — NordCraft Studio (Zdalnie).\n"
            "Szukamy Junior Frontend Developera do rozwoju nowoczesnej aplikacji SaaS dla zespołów produktowych.\n"
            "Wymagania: dobra znajomość React i TypeScript, praktyczne doświadczenie z Tailwind CSS, "
            "integracja z REST API, podstawy Next.js (App Router) oraz codzienna praca z Git.\n"
            "Oferujemy: 9 000 – 12 000 PLN netto B2B, mentoring seniora, 100% remote."
        ),
        "url": "https://nordcraft.example.pl/careers/junior-frontend-react",
    },
    {
        "slug": "klara-health-fullstack-react-python",
        "title": "Full-Stack Developer (React + Python)",
        "company": "Klara Health",
        "city": "Warszawa",
        "work_mode": "Hybryda",
        "salary": "12 500 – 16 500 PLN",
        "seniority": "mid",
        "language": "pl",
        "keywords": ["React", "TypeScript", "Python", "FastAPI", "PostgreSQL", "Docker"],
        "description": (
            "Full-Stack Developer (React + Python) — Klara Health (Warszawa / Hybryda).\n"
            "Budujemy platformę medyczną dla klinik w Polsce i Europie.\n"
            "Wymagania: doświadczenie w React i TypeScript po stronie frontu oraz Python + FastAPI na backendzie, "
            "praca z PostgreSQL i konteneryzacja aplikacji w Docker.\n"
            "Oferujemy: 12 500 – 16 500 PLN B2B lub UoP."
        ),
        "url": "https://klarahealth.example.pl/jobs/fullstack-react-python",
    },
    {
        "slug": "veridian-labs-python-ai-mcp",
        "title": "Junior Python AI Engineer (MCP)",
        "company": "Veridian Labs",
        "city": "Kraków",
        "work_mode": "Zdalnie",
        "salary": "11 500 – 15 500 PLN",
        "seniority": "junior",
        "language": "en",
        "keywords": ["Python", "FastAPI", "PostgreSQL", "MCP", "LangGraph", "Docker"],
        "description": (
            "Junior Python AI Engineer (MCP & Agents) — Veridian Labs (Remote / Kraków).\n"
            "We are building deterministic AI workflows and developer tooling for engineering teams.\n"
            "Requirements: strong Python skills and FastAPI APIs, PostgreSQL data modeling, "
            "familiarity with Model Context Protocol (MCP) or LangGraph workflows, and Docker deployments."
        ),
        "url": "https://veridianlabs.example.io/roles/junior-python-ai-mcp",
    },
    {
        "slug": "vektor-systems-llm-app-engineer",
        "title": "LLM Application Engineer (MCP & Tools)",
        "company": "Vektor Systems",
        "city": "Warszawa",
        "work_mode": "Zdalnie",
        "salary": "13 500 – 18 000 PLN",
        "seniority": "mid",
        "language": "en",
        "keywords": ["Python", "MCP", "TypeScript", "FastAPI", "AI/LLM", "Redis"],
        "description": (
            "LLM Application Engineer (MCP & Tools) — Vektor Systems (Remote / Warsaw).\n"
            "Build agentic tool servers, structured extraction pipelines, and developer dashboards.\n"
            "Requirements: Python, FastAPI, Model Context Protocol (MCP), AI/LLM evaluation workflows, "
            "TypeScript for client tooling, and Redis caching."
        ),
        "url": "https://vektorsystems.example.io/careers/llm-app-engineer",
    },
    {
        "slug": "lumengrid-frontend-nextjs-saas",
        "title": "Frontend Developer (Next.js / SaaS)",
        "company": "LumenGrid",
        "city": "Gdańsk",
        "work_mode": "Zdalnie",
        "salary": "10 500 – 14 500 PLN",
        "seniority": "junior",
        "language": "pl",
        "keywords": ["React", "TypeScript", "Tailwind CSS", "Next.js", "Playwright", "Git"],
        "description": (
            "Frontend Developer (Next.js / SaaS) — LumenGrid (Gdańsk / Zdalnie).\n"
            "Tworzymy szybkie interfejsy analityczne dla klientów B2B.\n"
            "Wymagania: React, TypeScript, Tailwind CSS, Next.js, testy E2E w Playwright oraz Git."
        ),
        "url": "https://lumengrid.example.pl/jobs/frontend-nextjs",
    },
    {
        "slug": "nexo-intelligence-ai-rag-langgraph",
        "title": "AI Engineer — RAG & LangGraph",
        "company": "Nexo Intelligence",
        "city": "Wrocław",
        "work_mode": "Zdalnie",
        "salary": "14 500 – 19 500 PLN",
        "seniority": "mid",
        "language": "en",
        "keywords": ["Python", "RAG", "AI/LLM", "LangGraph", "PostgreSQL", "pgvector", "Docker"],
        "description": (
            "AI Engineer — RAG & LangGraph — Nexo Intelligence (Remote / Wrocław).\n"
            "Design hybrid retrieval systems and stateful verification graphs over enterprise documents.\n"
            "Requirements: Python, RAG architecture, LangGraph, AI/LLM structured outputs, PostgreSQL with pgvector, Docker."
        ),
        "url": "https://nexointelligence.example.io/jobs/ai-rag-langgraph",
    },
    {
        "slug": "finpulse-junior-python-backend",
        "title": "Junior Backend Developer (Python)",
        "company": "FinPulse",
        "city": "Poznań",
        "work_mode": "Zdalnie",
        "salary": "9 500 – 13 000 PLN",
        "seniority": "junior",
        "language": "pl",
        "keywords": ["Python", "FastAPI", "PostgreSQL", "SQL", "Docker", "Pytest"],
        "description": (
            "Junior Backend Developer (Python) — FinPulse (Poznań / Zdalnie).\n"
            "Rozwój mikroserwisów rozliczeniowych i API dla aplikacji finansowej.\n"
            "Wymagania: Python, FastAPI, PostgreSQL, SQL, testy automatyczne w Pytest oraz Docker."
        ),
        "url": "https://finpulse.example.pl/careers/junior-python-backend",
    },
    {
        "slug": "orbitpay-typescript-fullstack",
        "title": "TypeScript Full-Stack Developer",
        "company": "OrbitPay",
        "city": "Warszawa",
        "work_mode": "Zdalnie",
        "salary": "13 000 – 17 500 PLN",
        "seniority": "mid",
        "language": "pl",
        "keywords": ["TypeScript", "React", "Node.js", "Next.js", "PostgreSQL", "Docker"],
        "description": (
            "TypeScript Full-Stack Developer — OrbitPay (Warszawa / Zdalnie).\n"
            "Budowa paneli merchantskich oraz bramki płatności w ekosystemie TypeScript.\n"
            "Wymagania: TypeScript, React, Next.js, Node.js, PostgreSQL i Docker."
        ),
        "url": "https://orbitpay.example.pl/jobs/ts-fullstack",
    },
    {
        "slug": "quantia-retail-python-sql-data",
        "title": "Python & SQL Data Engineer",
        "company": "Quantia Retail",
        "city": "Poznań",
        "work_mode": "Hybryda",
        "salary": "11 500 – 15 500 PLN",
        "seniority": "mid",
        "language": "pl",
        "keywords": ["Python", "SQL", "PostgreSQL", "Docker", "AWS", "Git"],
        "description": (
            "Python & SQL Data Engineer — Quantia Retail (Poznań / Hybryda).\n"
            "Projektowanie pipeline'ów ETL i hurtowni danych dla sieci e-commerce.\n"
            "Wymagania: Python, zaawansowany SQL i PostgreSQL, kontenery Docker, podstawy AWS i Git."
        ),
        "url": "https://quantiaretail.example.pl/careers/python-sql-data",
    },
    {
        "slug": "balticpay-junior-java-backend",
        "title": "Junior Java Backend Developer",
        "company": "BalticPay",
        "city": "Gdańsk",
        "work_mode": "Hybryda",
        "salary": "9 500 – 13 500 PLN",
        "seniority": "junior",
        "language": "pl",
        "keywords": ["Java", "Spring Boot", "PostgreSQL", "SQL", "Docker", "Git"],
        "description": (
            "Junior Java Backend Developer — BalticPay (Gdańsk / Hybryda).\n"
            "Tworzenie usług płatniczych i integracji bankowych w Java i Spring Boot.\n"
            "Wymagania: Java 21, Spring Boot, PostgreSQL, SQL, Docker i Git."
        ),
        "url": "https://balticpay.example.pl/jobs/junior-java",
    },
    {
        "slug": "meridian-bank-java-spring-cloud",
        "title": "Java & Spring Boot Cloud Engineer",
        "company": "Meridian Bank Tech",
        "city": "Warszawa",
        "work_mode": "Hybryda",
        "salary": "16 000 – 22 000 PLN",
        "seniority": "senior",
        "language": "pl",
        "keywords": ["Java", "Spring Boot", "Kubernetes", "AWS", "SQL", "Docker"],
        "description": (
            "Java & Spring Boot Cloud Engineer — Meridian Bank Tech (Warszawa / Hybryda).\n"
            "Architektura i skalowanie krytycznych systemów bankowych w chmurze AWS.\n"
            "Wymagania: Java, Spring Boot, Kubernetes, AWS, Docker oraz relacyjne bazy SQL."
        ),
        "url": "https://meridianbank.example.pl/careers/java-spring-cloud",
    },
    {
        "slug": "stratomesh-backend-go-cloud",
        "title": "Backend Engineer (Go / Cloud)",
        "company": "StratoMesh",
        "city": "Kraków",
        "work_mode": "Zdalnie",
        "salary": "15 500 – 21 000 PLN",
        "seniority": "mid",
        "language": "en",
        "keywords": ["Go", "Docker", "Kubernetes", "PostgreSQL", "AWS", "REST API"],
        "description": (
            "Backend Engineer (Go / Cloud) — StratoMesh (Remote / Kraków).\n"
            "Build high-throughput distributed networking services in Go.\n"
            "Requirements: production Go experience, REST API design, PostgreSQL, Docker, Kubernetes, and AWS."
        ),
        "url": "https://stratomesh.example.io/jobs/backend-go-cloud",
    },
    {
        "slug": "cloudforge-kubernetes-aws",
        "title": "Cloud & Kubernetes Engineer (AWS)",
        "company": "CloudForge PL",
        "city": "Wrocław",
        "work_mode": "Zdalnie",
        "salary": "16 000 – 22 000 PLN",
        "seniority": "mid",
        "language": "en",
        "keywords": ["Docker", "Kubernetes", "AWS", "Linux", "CI/CD", "Python"],
        "description": (
            "Cloud & Kubernetes Engineer (AWS) — CloudForge PL (Remote / Wrocław).\n"
            "Automate multi-cluster EKS infrastructure and zero-downtime deployment pipelines.\n"
            "Requirements: AWS, Kubernetes, Docker, Linux administration, CI/CD automation, and Python scripting."
        ),
        "url": "https://cloudforge.example.pl/jobs/cloud-k8s-aws",
    },
    {
        "slug": "aether-compute-ai-platform-go",
        "title": "AI Platform Engineer (Go / RAG)",
        "company": "Aether Compute",
        "city": "Kraków",
        "work_mode": "Zdalnie",
        "salary": "16 500 – 22 500 PLN",
        "seniority": "senior",
        "language": "en",
        "keywords": ["Go", "Python", "RAG", "AI/LLM", "Kubernetes", "Docker"],
        "description": (
            "AI Platform Engineer (Go / RAG) — Aether Compute (Remote / Kraków).\n"
            "Own low-latency inference gateways and retrieval indexing clusters.\n"
            "Requirements: Go, Python, RAG systems, AI/LLM serving, Kubernetes, and Docker."
        ),
        "url": "https://aethercompute.example.io/roles/ai-platform-go",
    },
    {
        "slug": "synthetix-ml-fastapi-pgvector",
        "title": "Python Backend & Vector Search Engineer",
        "company": "Synthetix Search",
        "city": "Warszawa",
        "work_mode": "Zdalnie",
        "salary": "14 000 – 18 500 PLN",
        "seniority": "mid",
        "language": "en",
        "keywords": ["Python", "FastAPI", "PostgreSQL", "pgvector", "SQLAlchemy", "Pytest"],
        "description": (
            "Python Backend & Vector Search Engineer — Synthetix Search (Remote / Warsaw).\n"
            "Build hybrid lexical + semantic retrieval APIs serving millions of queries.\n"
            "Requirements: Python, FastAPI, async SQLAlchemy, PostgreSQL with pgvector, and Pytest."
        ),
        "url": "https://synthetix.example.io/jobs/python-vector-search",
    },
    {
        "slug": "pixelworks-react-design-systems",
        "title": "Frontend Engineer (React / Design Systems)",
        "company": "PixelWorks PL",
        "city": "Kraków",
        "work_mode": "Zdalnie",
        "salary": "12 000 – 16 000 PLN",
        "seniority": "mid",
        "language": "pl",
        "keywords": ["React", "TypeScript", "Tailwind CSS", "HTML/CSS", "Figma", "Vitest"],
        "description": (
            "Frontend Engineer (React / Design Systems) — PixelWorks PL (Kraków / Zdalnie).\n"
            "Tworzenie dostępnej biblioteki komponentów UI i współpraca z zespołem produktowym.\n"
            "Wymagania: React, TypeScript, Tailwind CSS, semantyczny HTML/CSS, Figma oraz testy w Vitest."
        ),
        "url": "https://pixelworks.example.pl/careers/frontend-design-systems",
    },
]


def _dedupe_canonical_skills(skills: list[str]) -> list[str]:
    """Deduplicate raw profile skills using canonical cvforge keys to prevent alias collisions."""
    result: list[str] = []
    seen: set[str] = set()
    for raw in skills:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        key = skill_key(cleaned)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(canonical_skill_name(cleaned))
    return result


def _format_ym(value: str | None) -> str:
    text = (value or "").strip()
    m = _YEAR_MONTH_RE.match(text)
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    return text


def _format_ym_range(start: str | None, end: str | None) -> str | None:
    s = _format_ym(start)
    e = _format_ym(end)
    if s and e:
        return f"{s} – {e}"
    if s:
        return f"{s} – obecnie"
    return None


def _default_file_name(name: str) -> str:
    ascii_name = re.sub(r"[^A-Za-z0-9]+", "_", strip_diacritics(name)).strip("_")
    return f"{ascii_name or 'Candidate'}_CV.pdf"


def load_profile_from_json(path: str | Path) -> CandidateProfile:
    """Load a CandidateProfile from either JobNow's nested profile.json or flat cvforge JSON."""
    raw_text = Path(path).read_text(encoding="utf-8")
    data: Any = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Profile JSON root must be an object.")

    if isinstance(data.get("basics"), dict):
        basics = data["basics"]
        name = str(basics.get("name") or "").strip()
        links = [
            LinkEntry(
                label=str(item.get("label") or "").strip(),
                url=str(item.get("url") or "").strip(),
            )
            for item in (basics.get("links") or [])
            if isinstance(item, dict) and str(item.get("url") or "").strip()
        ]
        loc_en_map = {
            "zdalnie": "Remote",
            "praca zdalna": "Remote",
            "hybryda": "Hybrid",
            "hybrydowo": "Hybrid",
            "stacjonarnie": "On-site",
            "warszawa": "Warsaw",
        }
        experience: list[ExperienceEntry] = []
        for idx, item in enumerate(data.get("experience") or []):
            if not isinstance(item, dict):
                continue
            start = str(item.get("start") or "").strip()
            end_raw = item.get("end")
            end = str(end_raw).strip() if end_raw else None
            loc_val = str(item["location"]).strip() if item.get("location") else None
            loc_en_val = (
                str(item["location_en"]).strip()
                if item.get("location_en")
                else (loc_en_map.get(loc_val.lower()) if loc_val else None)
            )
            experience.append(
                ExperienceEntry(
                    id=str(item.get("id") or f"exp-{idx + 1}").strip(),
                    role=str(item.get("role") or "").strip(),
                    company=str(item.get("company") or "").strip(),
                    location=loc_val,
                    location_en=loc_en_val,
                    start=start,
                    end=end,
                    dates_display=(
                        str(item["dates_display"]).strip()
                        if item.get("dates_display")
                        else _format_ym_range(start, end)
                    ),
                    highlights=[str(h).strip() for h in (item.get("highlights") or []) if str(h).strip()],
                    highlights_en=[str(h).strip() for h in (item.get("highlights_en") or []) if str(h).strip()],
                )
            )
        projects: list[ProjectEntry] = []
        for idx, item in enumerate(data.get("projects") or []):
            if not isinstance(item, dict):
                continue
            projects.append(
                ProjectEntry(
                    id=str(item.get("id") or f"proj-{idx + 1}").strip(),
                    name=str(item.get("name") or "").strip(),
                    description=str(item.get("description") or "").strip().rstrip("."),
                    description_en=(
                        str(item["description_en"]).strip().rstrip(".")
                        if item.get("description_en")
                        else None
                    ),
                    url=str(item["url"]).strip() if item.get("url") else None,
                    dates=str(item["dates"]).strip() if item.get("dates") else None,
                    highlights=[str(h).strip() for h in (item.get("highlights") or []) if str(h).strip()],
                    highlights_en=[str(h).strip() for h in (item.get("highlights_en") or []) if str(h).strip()],
                )
            )
        education: list[EducationEntry] = []
        for item in data.get("education") or []:
            if not isinstance(item, dict):
                continue
            start = str(item.get("start") or "").strip()
            end_raw = item.get("end")
            end = str(end_raw).strip() if end_raw else None
            education.append(
                EducationEntry(
                    institution=str(item.get("institution") or "").strip(),
                    institution_en=str(item["institution_en"]).strip() if item.get("institution_en") else None,
                    degree=str(item.get("degree") or "").strip(),
                    degree_en=str(item["degree_en"]).strip() if item.get("degree_en") else None,
                    field=str(item["field"]).strip() if item.get("field") else None,
                    field_en=str(item["field_en"]).strip() if item.get("field_en") else None,
                    start=start,
                    end=end,
                    dates_display=(
                        str(item["dates_display"]).strip()
                        if item.get("dates_display")
                        else _format_ym_range(start, end)
                    ),
                )
            )
        lang_name_en = {"polski": "Polish", "angielski": "English"}
        lang_level_en = {"ojczysty": "native"}
        languages: list[LanguageEntry] = []
        for item in data.get("languages") or []:
            if not isinstance(item, dict):
                continue
            lname = str(item.get("name") or "").strip()
            llevel = str(item.get("level") or "").strip()
            if not lname or not llevel:
                continue
            languages.append(
                LanguageEntry(
                    name=lname,
                    level=llevel,
                    name_en=(
                        str(item["name_en"]).strip()
                        if item.get("name_en")
                        else lang_name_en.get(lname.lower())
                    ),
                    level_en=(
                        str(item["level_en"]).strip()
                        if item.get("level_en")
                        else lang_level_en.get(llevel.lower(), llevel)
                    ),
                )
            )
        location_val = str(basics["location"]).strip() if basics.get("location") else None
        location_en_val = str(basics["location_en"]).strip() if basics.get("location_en") else None
        return CandidateProfile(
            file_name=str(data.get("file_name") or _default_file_name(name)),
            name=name,
            email=str(basics.get("email") or "").strip(),
            phone=str(basics["phone"]).strip() if basics.get("phone") else None,
            location=location_val,
            location_en=location_en_val,
            role=str(basics.get("headline") or data.get("role") or "").strip(),
            summary=str(data.get("summary") or "").strip(),
            links=links,
            skills=_dedupe_canonical_skills([str(s) for s in (data.get("skills") or [])]),
            experience=experience,
            projects=projects,
            education=education,
            languages=languages,
        )

    flat = dict(data)
    if isinstance(flat.get("skills"), list):
        flat["skills"] = _dedupe_canonical_skills([str(s) for s in flat["skills"]])
    return CandidateProfile.model_validate(flat)


def _default_demo_profile() -> CandidateProfile:
    """Built-in canonical profile synced from Patryk Mikołajczak's profile.json config."""
    return CandidateProfile(
        file_name="Patryk_Mikolajczak_CV.pdf",
        name="Patryk Mikołajczak",
        email="patrykcodegh@gmail.com",
        phone=None,
        location="Biała Podlaska",
        location_en="Biała Podlaska, Poland",
        role="Fullstack Developer (React, TypeScript, Python, AI)",
        summary=(
            "Samouk, fullstack developer (React, TypeScript, Python) skupiony na integracjach AI. "
            "Komercyjnie budowałem serwery MCP i integracje AI w aplikacji webowej opartej na React. "
            "Przez ostatni rok rozwijałem własne projekty AI, m.in. serwer MCP, który wyszukuje "
            "oferty pracy dopasowane do profilu kandydata i generuje pod nie CV."
        ),
        links=[
            LinkEntry(label="GitHub", url="https://github.com/patrykcodeofficial"),
        ],
        skills=[
            "TypeScript",
            "JavaScript",
            "React",
            "HTML/CSS",
            "Python",
            "FastAPI",
            "PostgreSQL",
            "SQLite",
            "API",
            "REST API",
            "Git",
            "GitHub Actions",
            "AI",
            "AI/LLM",
            "AI Agents",
            "Prompts",
            "Claude Code",
            "MCP",
            "RAG",
            "Embeddings",
            "LangChain",
            "LangGraph",
        ],
        experience=[
            ExperienceEntry(
                id="qasttor",
                role="Full-Stack Low-Code Developer (React + Xano)",
                company="Qasttor",
                location="zdalnie",
                location_en="Remote",
                start="2025-06",
                end="2025-09",
                dates_display="06.2025 – 09.2025",
                highlights=[
                    "Budowałem serwery MCP łączące aplikację z modelami AI.",
                    "Tworzyłem integracje AI w aplikacji webowej.",
                    "Rozwijałem aplikację webową w React oraz integracje z backendem low-code.",
                ],
                highlights_en=[
                    "Built MCP servers connecting the application with AI models.",
                    "Implemented AI integrations inside a production web application.",
                    "Developed the React web frontend and integrated backend workflows.",
                ],
            )
        ],
        projects=[
            ProjectEntry(
                id="jobnow",
                name="JobNow",
                description=(
                    "Serwer MCP do wyszukiwania ofert IT w Polsce dopasowanych do profilu kandydata, "
                    "z generatorem CV pod wybraną ofertę"
                ),
                description_en=(
                    "MCP server matching Polish IT job offers to a candidate profile with a tailored CV generator"
                ),
                url="https://github.com/patrykcodeofficial/job-now",
                dates="2025",
                highlights=[
                    "Lokalna baza ok. 15 tys. ofert synchronizowana automatycznie w tle (SQLite).",
                    "Dopasowanie ofert do umiejętności z profilu i ranking najlepiej pasujących.",
                    "Generator CV przez MCP: agent AI dobiera treść z profilu pod ofertę, serwer sprawdza zgodność z profilem i tworzy PDF na jedną stronę.",
                ],
                highlights_en=[
                    "Built a local SQLite database of ~15k job offers synced automatically in the background.",
                    "Implemented profile-to-offer skill matching and ranking for Polish IT job listings.",
                    "Built an MCP CV generator where an AI agent selects profile content, validates grounding, and renders a single-page PDF.",
                ],
            ),
        ],
        education=[
            EducationEntry(
                institution="Akademia Vizja, Warszawa",
                institution_en="Akademia Vizja, Warsaw",
                degree="Studia I stopnia (nieukończone, 5 semestrów)",
                degree_en="Bachelor's studies (canceled, 5 semesters)",
                field="Informatyka",
                field_en="Computer Science",
                start="2023-10",
                end="2026-06",
                dates_display="10.2023 – 06.2026",
            )
        ],
        languages=[
            LanguageEntry(name="polski", level="ojczysty", name_en="Polish", level_en="native"),
            LanguageEntry(name="angielski", level="B2", name_en="English", level_en="B2"),
        ],
    )


def get_demo_profile(settings: Settings | None = None) -> CandidateProfile:
    """Return the canonical demo candidate profile (or load override from DEMO_PROFILE_PATH)."""
    if settings is not None and settings.demo_profile_path:
        try:
            return load_profile_from_json(settings.demo_profile_path)
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning(
                "Failed to load DEMO_PROFILE_PATH=%s (%s); falling back to built-in default profile.",
                settings.demo_profile_path,
                exc,
            )
    return _default_demo_profile()


SEED_SLUGS: frozenset[str] = frozenset(str(item["slug"]) for item in SEED_OFFERS)


async def seed_offers_if_empty(
    session: AsyncSession,
    embedder: EmbeddingProvider | None = None,
) -> int:
    """Seed sample IT offers only when the table is completely empty (local dev/tests).

    Once real offers have been synced, restarting the app never re-inserts sample offers.
    """
    total_existing = int(
        (await session.scalar(select(func.count()).select_from(JobOfferModel))) or 0
    )
    if total_existing > 0:
        return 0
    existing_slugs: set[str] = set()
    provider = embedder or LocalHashEmbeddingProvider()
    inserted = 0

    base_time = datetime.now(UTC)
    for idx, item in enumerate(SEED_OFFERS):
        slug = str(item["slug"])
        if slug in existing_slugs:
            continue
        keywords = list(item["keywords"])  # type: ignore[arg-type]
        embed_text = (
            f"{item['title']} {item['company']} {item['seniority']} "
            f"{' '.join(keywords)} {item['description']}"
        )
        vector = await provider.embed(embed_text)
        session.add(
            JobOfferModel(
                slug=slug,
                title=str(item["title"]),
                company=str(item["company"]),
                city=str(item["city"]),
                work_mode=str(item["work_mode"]),
                salary=str(item["salary"]),
                seniority=str(item["seniority"]),
                language=str(item["language"]),
                keywords=keywords,
                description=str(item["description"]),
                url=str(item["url"]) if item.get("url") else None,
                posted_at=base_time - timedelta(days=idx),
                embedding=vector,
            )
        )
        inserted += 1

    if inserted > 0:
        await session.commit()
    return inserted
