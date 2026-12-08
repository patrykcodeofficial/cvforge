"""Canonical IT skill normalization, alias matching, and PL/EN language detection."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class SkillEntry:
    canonical: str
    aliases: tuple[str, ...]
    category: str  # "languages" | "frameworks" | "databases" | "cloud" | "ai" | "testing"


SKILL_CATALOG: tuple[SkillEntry, ...] = (
    # Frontend & Languages
    SkillEntry("React", ("react", "reactjs", "react.js"), "frameworks"),
    SkillEntry("TypeScript", ("typescript", "ts"), "languages"),
    SkillEntry("JavaScript", ("javascript", "js", "es6", "ecmascript"), "languages"),
    SkillEntry("Next.js", ("next.js", "nextjs", "next js"), "frameworks"),
    SkillEntry("Tailwind CSS", ("tailwind", "tailwindcss", "tailwind css"), "frameworks"),
    SkillEntry("HTML/CSS", ("html/css", "html", "css", "html5", "css3"), "languages"),
    SkillEntry("Vue", ("vue", "vue.js", "vuejs"), "frameworks"),
    SkillEntry("Angular", ("angular",), "frameworks"),
    SkillEntry("Redux", ("redux", "redux toolkit"), "frameworks"),
    SkillEntry("Zustand", ("zustand",), "frameworks"),
    SkillEntry("GraphQL", ("graphql",), "frameworks"),
    SkillEntry("REST API", ("rest api", "restful", "rest"), "frameworks"),
    SkillEntry("Vite", ("vite",), "cloud"),
    SkillEntry("Figma", ("figma",), "cloud"),
    # Testing
    SkillEntry("Jest", ("jest",), "testing"),
    SkillEntry("Vitest", ("vitest",), "testing"),
    SkillEntry("Cypress", ("cypress",), "testing"),
    SkillEntry("Playwright", ("playwright",), "testing"),
    SkillEntry("Pytest", ("pytest",), "testing"),
    # Backend & Languages
    SkillEntry("Python", ("python", "python3"), "languages"),
    SkillEntry("FastAPI", ("fastapi", "fast api"), "frameworks"),
    SkillEntry("Django", ("django",), "frameworks"),
    SkillEntry("Flask", ("flask",), "frameworks"),
    SkillEntry("SQLAlchemy", ("sqlalchemy",), "databases"),
    SkillEntry("Alembic", ("alembic",), "databases"),
    SkillEntry("Pydantic", ("pydantic",), "frameworks"),
    SkillEntry("Node.js", ("node.js", "nodejs", "node js"), "frameworks"),
    SkillEntry("Express", ("express", "express.js", "expressjs"), "frameworks"),
    SkillEntry("NestJS", ("nestjs", "nest.js"), "frameworks"),
    SkillEntry("Java", ("java",), "languages"),
    SkillEntry("Spring Boot", ("spring boot", "springboot", "spring"), "frameworks"),
    SkillEntry("Kotlin", ("kotlin",), "languages"),
    SkillEntry("Go", ("go", "golang"), "languages"),
    SkillEntry("Rust", ("rust",), "languages"),
    SkillEntry("C#", ("c#", "csharp"), "languages"),
    SkillEntry(".NET", (".net", "dotnet", "asp.net"), "frameworks"),
    SkillEntry("C++", ("c++", "cpp"), "languages"),
    # Databases & Data
    SkillEntry("PostgreSQL", ("postgresql", "postgres", "psql"), "databases"),
    SkillEntry("pgvector", ("pgvector",), "databases"),
    SkillEntry("SQL", ("sql", "mysql", "sqlite"), "databases"),
    SkillEntry("MongoDB", ("mongodb", "mongo"), "databases"),
    SkillEntry("Redis", ("redis",), "databases"),
    SkillEntry("Kafka", ("kafka", "apache kafka"), "databases"),
    SkillEntry("Elasticsearch", ("elasticsearch",), "databases"),
    # Cloud & DevOps
    SkillEntry("Docker", ("docker", "dockerfile", "docker compose"), "cloud"),
    SkillEntry("Kubernetes", ("kubernetes", "k8s"), "cloud"),
    SkillEntry("AWS", ("aws", "amazon web services"), "cloud"),
    SkillEntry("GCP", ("gcp", "google cloud", "google cloud platform"), "cloud"),
    SkillEntry("Azure", ("azure", "microsoft azure"), "cloud"),
    SkillEntry("Terraform", ("terraform",), "cloud"),
    SkillEntry("CI/CD", ("ci/cd", "github actions", "gitlab ci"), "cloud"),
    SkillEntry("Git", ("git", "github", "gitlab"), "cloud"),
    SkillEntry("Linux", ("linux", "bash"), "cloud"),
    # AI / LLM
    SkillEntry("LangGraph", ("langgraph",), "ai"),
    SkillEntry("LangChain", ("langchain",), "ai"),
    SkillEntry("MCP", ("mcp", "model context protocol"), "ai"),
    SkillEntry("AI/LLM", ("ai/llm", "llm", "llms", "genai", "generative ai"), "ai"),
    SkillEntry("RAG", ("rag", "retrieval augmented generation"), "ai"),
    SkillEntry("OpenAI API", ("openai", "openai api"), "ai"),
    SkillEntry("Gemini API", ("gemini", "gemini api", "google genai"), "ai"),
    SkillEntry("PyTorch", ("pytorch",), "ai"),
    SkillEntry("scikit-learn", ("scikit-learn", "sklearn"), "ai"),
    SkillEntry("Pandas", ("pandas",), "ai"),
)

_POLISH_MAP = str.maketrans(
    {
        "ą": "a",
        "ć": "c",
        "ę": "e",
        "ł": "l",
        "ń": "n",
        "ó": "o",
        "ś": "s",
        "ź": "z",
        "ż": "z",
        "Ą": "A",
        "Ć": "C",
        "Ę": "E",
        "Ł": "L",
        "Ń": "N",
        "Ó": "O",
        "Ś": "S",
        "Ź": "Z",
        "Ż": "Z",
    }
)

ALIAS_TO_CANONICAL: dict[str, str] = {}
CANONICAL_TO_CATEGORY: dict[str, str] = {}
for _entry in SKILL_CATALOG:
    ALIAS_TO_CANONICAL[_entry.canonical.lower()] = _entry.canonical
    CANONICAL_TO_CATEGORY[_entry.canonical.lower()] = _entry.category
    for _alias in _entry.aliases:
        ALIAS_TO_CANONICAL[_alias.lower()] = _entry.canonical


def strip_diacritics(text: str) -> str:
    """Fold Polish diacritics and Unicode accents to ASCII."""
    translated = text.translate(_POLISH_MAP)
    normalized = unicodedata.normalize("NFKD", translated)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def canonical_skill_name(skill: str) -> str:
    """Map an alias like 'React.js', 'ts', 'postgres' to its canonical display name."""
    cleaned = " ".join(skill.strip().split())
    if not cleaned:
        return ""
    lower = strip_diacritics(cleaned).lower()
    if lower in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[lower]
    # Handle trailing .js / js normalization (e.g. "React.js" -> "React", keeping "Next.js", "Node.js")
    stripped_js = re.sub(r"\.?js$", "", lower)
    if stripped_js and stripped_js in ALIAS_TO_CANONICAL and lower not in ("next.js", "node.js", "js"):
        return ALIAS_TO_CANONICAL[stripped_js]
    return cleaned


def skill_key(skill: str) -> str:
    """Normalized comparison key for skill equality checks."""
    canonical = canonical_skill_name(skill)
    return strip_diacritics(canonical).lower().strip()


def skill_category(skill: str) -> str:
    """Return a clean group bucket for a skill."""
    key = skill_key(skill)
    return CANONICAL_TO_CATEGORY.get(key, "other")


def contains_term(haystack: str, term: str) -> bool:
    """Whole-token, tech-symbol-safe match (e.g., 'Java' does not match 'JavaScript', 'C#' works)."""
    if not haystack or not term:
        return False
    lower_hay = haystack.lower()
    lower_term = term.lower().strip()
    if not lower_term:
        return False
    pattern = r"(?:^|[^a-z0-9_+#.])" + re.escape(lower_term) + r"(?:$|[^a-z0-9_+#.])"
    return re.search(pattern, lower_hay, flags=re.IGNORECASE) is not None


def extract_skills_from_text(text: str, extra_candidates: list[str] | None = None) -> list[str]:
    """Extract canonical skills mentioned in arbitrary job offer or CV text."""
    found: list[str] = []
    seen: set[str] = set()

    for entry in SKILL_CATALOG:
        # Guard ultra-short aliases like "go" or "ts" or "js" against accidental Polish words
        matched = False
        for alias in entry.aliases:
            if alias == "go":
                # Match "Go" / "Golang" when capitalized or explicitly paired with tech context
                if re.search(r"(?:^|[^a-zA-Z0-9_+#])Go(?:$|[^a-zA-Z0-9_+#])", text):
                    matched = True
                    break
            elif alias == "ai":
                if re.search(r"(?:^|[^a-zA-Z0-9_+#])AI(?:$|[^a-zA-Z0-9_+#])", text):
                    matched = True
                    break
            elif contains_term(text, alias):
                matched = True
                break
        if matched:
            key = entry.canonical.lower()
            if key not in seen:
                seen.add(key)
                found.append(entry.canonical)

    if extra_candidates:
        for candidate in extra_candidates:
            key = skill_key(candidate)
            if key and key not in seen and contains_term(text, candidate):
                seen.add(key)
                found.append(canonical_skill_name(candidate))

    return found


_PL_MARKERS = (
    "wymagania",
    "oferujemy",
    "znajomość",
    "znajomosc",
    "doświadczenie",
    "doswiadczenie",
    "zdalnie",
    "szukamy",
    "stanowisko",
    "mile widziane",
    "praca",
    "projektach",
    "zespole",
    "tworzenie",
    "rozwój",
    "rozwoj",
    "umiejętność",
    "umiejetnosc",
)
_EN_MARKERS = (
    "requirements",
    "experience",
    "building",
    "familiarity",
    "strong",
    "nice to have",
    "remote",
    "responsibilities",
    "skills",
    "team",
    "we are looking",
    "you will",
    "what we offer",
    "hands-on",
    "production",
)


def detect_language(text: str) -> str:
    """Detect whether job offer text is Polish ('pl') or English ('en')."""
    if not text or not text.strip():
        return "pl"
    lower = text.lower()
    pl_score = sum(1 for marker in _PL_MARKERS if marker in lower)
    en_score = sum(1 for marker in _EN_MARKERS if marker in lower)
    if re.search(r"[ąćęłńóśźż]", lower):
        pl_score += 2
    return "en" if en_score > pl_score else "pl"


def slugify(text: str, fallback: str = "kandydat") -> str:
    """Produce a clean lowercase URL/filename slug."""
    ascii_text = strip_diacritics(text or "").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug or fallback
