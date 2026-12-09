"""Seed data: 16 realistic Polish IT offers + canonical demo candidate profile."""

from __future__ import annotations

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


def get_demo_profile() -> CandidateProfile:
    """Return the canonical demo candidate profile used by 'Wypróbuj na przykładzie'."""
    return CandidateProfile(
        file_name="Patryk_Kowalski_CV_2025.pdf",
        name="Patryk Kowalski",
        email="patryk.kowalski@email.com",
        location="Warszawa",
        location_en="Warsaw, Poland",
        role="Junior Full-Stack & AI Developer",
        summary=(
            "Jako Junior Full-Stack & AI Developer tworzę aplikacje webowe w React, TypeScript i Tailwind CSS "
            "oraz rozwijam backend w Python, FastAPI, PostgreSQL i MCP."
        ),
        links=[
            LinkEntry(label="GitHub", url="https://github.com/patryk-kowalski"),
            LinkEntry(label="LinkedIn", url="https://linkedin.com/in/patryk-kowalski"),
        ],
        skills=[
            "React",
            "TypeScript",
            "Tailwind CSS",
            "Python",
            "FastAPI",
            "PostgreSQL",
            "REST API",
            "MCP",
            "Git",
        ],
        experience=[
            ExperienceEntry(
                id="exp-studio-cyfrowe",
                role="Frontend Developer Intern",
                company="Studio Cyfrowe",
                location="Warszawa",
                start="2025-06",
                end="2025-09",
                dates_display="06.2025 – 09.2025",
                highlights=[
                    "Budowałem modularne komponenty UI w React, TypeScript i Tailwind CSS dla panelu klienta SaaS.",
                    "Zintegrowałem widoki z backendem przez REST API i zoptymalizowałem renderowanie list (-28% czasu ładowania).",
                ],
                highlights_en=[
                    "Built modular SaaS dashboard UI components using React, TypeScript, and Tailwind CSS.",
                    "Integrated client views with backend REST APIs and optimized list rendering (-28% load time).",
                ],
            )
        ],
        projects=[
            ProjectEntry(
                id="proj-jobnow",
                name="JobNow",
                description="agregator ofert IT i dopasowanie CV",
                description_en="IT job aggregator and CV matcher",
                url="https://github.com/patryk-kowalski/jobnow",
                dates="2025",
                highlights=[
                    "Zaprojektowałem backend w Python, FastAPI i PostgreSQL z serwerem MCP do strukturalnego dopasowywania profilu do ogłoszeń.",
                    "Stworzyłem lekki interfejs przeglądu ofert w React i TypeScript oraz prowadziłem wersjonowanie kodu w Git.",
                ],
                highlights_en=[
                    "Built a Python, FastAPI, and PostgreSQL backend with an MCP server for structured profile-to-offer matching.",
                    "Maintained Git workflow and a lightweight React + TypeScript interface for reviewing job offers.",
                ],
            ),
            ProjectEntry(
                id="proj-pulseboard",
                name="PulseBoard",
                description="panel metryk produktowych SaaS",
                description_en="SaaS product analytics dashboard",
                url="https://github.com/patryk-kowalski/pulseboard",
                dates="2025",
                highlights=[
                    "Zbudowałem responsywny panel raportowy w React, TypeScript i Tailwind CSS z filtrowaniem danych w czasie rzeczywistym.",
                    "Wdrożyłem warstwę REST API w FastAPI nad PostgreSQL z indeksowaniem zapytań i czytelnym podziałem endpointów.",
                ],
                highlights_en=[
                    "Built a responsive reporting dashboard in React, TypeScript, and Tailwind CSS with real-time data filtering.",
                    "Implemented a FastAPI REST API layer over PostgreSQL with indexed queries and modular endpoint design.",
                ],
            ),
        ],
        education=[
            EducationEntry(
                institution="Politechnika Warszawska",
                institution_en="Warsaw University of Technology",
                degree="inżynier",
                degree_en="B.Eng.",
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

    for item in SEED_OFFERS:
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
                embedding=vector,
            )
        )
        inserted += 1

    if inserted > 0:
        await session.commit()
    return inserted
