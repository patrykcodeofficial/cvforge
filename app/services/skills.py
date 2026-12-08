"""Canonical IT skill normalization, alias matching, and PL/EN language detection."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Iterable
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
    SkillEntry("REST API", ("rest api", "rest apis", "restful api", "restful apis", "restful"), "frameworks"),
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
    SkillEntry("Express", ("express.js", "expressjs"), "frameworks"),
    SkillEntry("NestJS", ("nestjs", "nest.js"), "frameworks"),
    SkillEntry("Java", ("java",), "languages"),
    SkillEntry("Spring Boot", ("spring boot", "springboot", "spring framework"), "frameworks"),
    SkillEntry("Kotlin", ("kotlin",), "languages"),
    SkillEntry("Go", ("go", "golang"), "languages"),
    SkillEntry("Rust", ("rust",), "languages"),
    SkillEntry("C#", ("c#", "csharp"), "languages"),
    SkillEntry(".NET", (".net", "dotnet", "asp.net"), "frameworks"),
    SkillEntry("C++", ("c++", "cpp"), "languages"),
    # Databases & Data
    SkillEntry("PostgreSQL", ("postgresql", "postgres", "psql"), "databases"),
    SkillEntry("pgvector", ("pgvector",), "databases"),
    SkillEntry("SQL", ("sql",), "databases"),
    SkillEntry("MySQL", ("mysql",), "databases"),
    SkillEntry("SQLite", ("sqlite", "sqlite3"), "databases"),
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
    SkillEntry("CI/CD", ("ci/cd", "cicd"), "cloud"),
    SkillEntry("GitHub Actions", ("github actions",), "cloud"),
    SkillEntry("GitLab CI", ("gitlab ci",), "cloud"),
    SkillEntry("Git", ("git",), "cloud"),
    SkillEntry("GitHub", ("github",), "cloud"),
    SkillEntry("GitLab", ("gitlab",), "cloud"),
    SkillEntry("Linux", ("linux",), "cloud"),
    SkillEntry("Bash", ("bash",), "cloud"),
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

# Standalone tag aliases safe ONLY for tag normalization (not free-form prose extraction)
ALIAS_TO_CANONICAL.setdefault("rest", "REST API")
ALIAS_TO_CANONICAL.setdefault("spring", "Spring Boot")
ALIAS_TO_CANONICAL.setdefault("express", "Express")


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


# Job-offer matching ONLY — NEVER import or apply in CV drafting or hallucination validation!
IMPLIED_SKILLS: dict[str, tuple[str, ...]] = {
    "postgresql": ("SQL",),
    "pgvector": ("PostgreSQL", "SQL"),
    "mysql": ("SQL",),
    "sqlite": ("SQL",),
    "sqlalchemy": ("SQL", "Python"),
    "alembic": ("SQLAlchemy", "SQL", "Python"),
    "typescript": ("JavaScript",),
    "next.js": ("React", "JavaScript"),
    "tailwind css": ("HTML/CSS",),
    "fastapi": ("Python", "REST API"),
    "django": ("Python",),
    "flask": ("Python",),
    "pytest": ("Python",),
    "pandas": ("Python",),
    "pytorch": ("Python",),
    "scikit-learn": ("Python",),
    "pydantic": ("Python",),
    "langgraph": ("LangChain", "AI/LLM", "AI", "Python"),
    "langchain": ("AI/LLM", "AI", "Python"),
    "mcp": ("AI/LLM", "AI"),
    "rag": ("AI/LLM", "AI"),
    "openai api": ("AI/LLM", "AI"),
    "gemini api": ("AI/LLM", "AI"),
    "ai/llm": ("AI", "Gen AI"),
    "ai": ("AI/LLM", "Gen AI"),
    "gen ai": ("AI/LLM", "AI"),
    "react": ("JavaScript",),
    "vue": ("JavaScript",),
    "angular": ("JavaScript",),
    "redux": ("React", "JavaScript"),
    "zustand": ("React", "JavaScript"),
    "node.js": ("JavaScript",),
    "spring boot": ("Java",),
    "express": ("Node.js", "JavaScript"),
    "nestjs": ("Node.js", "JavaScript"),
    "github actions": ("CI/CD", "GitHub", "Git"),
    "gitlab ci": ("CI/CD", "GitLab", "Git"),
    "github": ("Git",),
    "gitlab": ("Git",),
    "bash": ("Linux",),
}

# Soft/methodology/HR noise keywords frequently mixed into real job-board tags
NOISE_KEYWORDS: frozenset[str] = frozenset(
    {
        "agile",
        "scrum",
        "kanban",
        "jira",
        "confluence",
        "waterfall",
        "itil",
        "prince2",
        "lean",
        "safe",
        "trello",
        "asana",
        "notion",
        "slack",
        "teams",
        "ms teams",
        "microsoft teams",
        "english",
        "angielski",
        "jezyk angielski",
        "english b2",
        "english c1",
        "english c2",
        "angielski b2",
        "angielski c1",
        "polish",
        "polski",
        "jezyk polski",
        "german",
        "niemiecki",
        "french",
        "francuski",
        "spanish",
        "hiszpanski",
        "b2b",
        "uop",
        "uz",
        "umowa o prace",
        "remote",
        "zdalnie",
        "praca zdalna",
        "hybrid",
        "hybryda",
        "hybrydowo",
        "onsite",
        "on-site",
        "stacjonarnie",
        "full-time",
        "full time",
        "part-time",
        "part time",
        "pelny etat",
        "communication",
        "komunikacja",
        "komunikatywnosc",
        "teamwork",
        "praca zespolowa",
        "praca w zespole",
        "problem solving",
        "analytical thinking",
        "leadership",
        "mentoring",
        "time management",
        "creativity",
        "proactivity",
        "self-organization",
        "ms office",
        "microsoft office",
        "excel",
        "ms excel",
        "powerpoint",
        "word",
        "office 365",
        "microsoft 365",
        "google workspace",
    }
)


def is_noise_keyword(keyword: str) -> bool:
    """Return True if a job-board keyword is non-technical HR/soft/process noise."""
    folded = strip_diacritics(keyword or "").lower().strip()
    if not folded:
        return True
    return folded in NOISE_KEYWORDS


def expand_implied_skills(user_skills: Iterable[str]) -> set[str]:
    """Expand canonical user skill keys with realistic implied fundamentals for job matching ONLY.

    Example: PostgreSQL -> SQL, TypeScript -> JavaScript, FastAPI -> Python & REST API.
    Must never be used for CV drafting or zero-hallucination validation.
    """
    expanded: set[str] = set()
    queue: deque[str] = deque()

    for raw in user_skills:
        if not raw or not raw.strip():
            continue
        raw_folded = strip_diacritics(raw).lower().strip()
        canon_key = skill_key(raw)
        if canon_key and canon_key not in expanded:
            expanded.add(canon_key)
            queue.append(canon_key)
        # Also trigger implications keyed on raw alias (e.g. "MySQL", "GitHub Actions")
        if raw_folded and raw_folded != canon_key and raw_folded in IMPLIED_SKILLS:
            for implied in IMPLIED_SKILLS[raw_folded]:
                imp_key = skill_key(implied)
                if imp_key and imp_key not in expanded:
                    expanded.add(imp_key)
                    queue.append(imp_key)

    while queue:
        current = queue.popleft()
        for implied in IMPLIED_SKILLS.get(current, ()):
            imp_key = skill_key(implied)
            if imp_key and imp_key not in expanded:
                expanded.add(imp_key)
                queue.append(imp_key)

    return expanded


_POLISH_JEST_AFTER_RE = re.compile(
    r"^\s+(?:to|w|na|z|ze|do|dla|od|po|za|u|o|bardzo|tu|tutaj|tam|juz|już|"
    r"tez|też|takze|także|rowniez|również|mile|jednym|jedną|jedna|częścią|czescia|"
    r"opart\w*|napisan\w*|stworzon\w*|dostepn\w*|dostępn\w*|wymagan\w*|możliw\w*|mozliw\w*|"
    r"idealn\w*|świetn\w*|swietn\w*|dobr\w*|kluczow\w*|ważn\w*|wazn\w*|gotow\w*)\b",
    re.IGNORECASE,
)


def is_jest_tech_mention(text: str) -> bool:
    """Match capitalized 'Jest' tech mentions while ignoring Polish verb 'jest' ('is')."""
    for m in re.finditer(r"(?:^|[^\w+#.])Jest(?:$|(?![\w+#])(?!\.\w))", text):
        tail = text[m.end() :]
        if not _POLISH_JEST_AFTER_RE.match(tail):
            return True
    return False


def contains_term(haystack: str, term: str) -> bool:
    """Whole-token, Unicode- & tech-symbol-safe match that works before sentence-ending periods.

    Prevents partial-word and diacritic collisions ('Java' != 'JavaScript', 'js' != 'Next.js',
    'net' != '.NET', 'Go' != 'Gość') while matching tokens followed by periods ('... Python.').
    """
    if not haystack or not term:
        return False
    lower_hay = haystack.lower()
    lower_term = term.lower().strip()
    if not lower_term:
        return False
    left_boundary = r"(?:^|[^\w+#])" if lower_term.startswith(".") else r"(?:^|[^\w+#.])"
    right_boundary = r"(?:$|(?![\w+#])(?!\.\w))"
    pattern = left_boundary + re.escape(lower_term) + right_boundary
    return re.search(pattern, lower_hay, flags=re.IGNORECASE) is not None


def extract_skills_from_text(text: str, extra_candidates: list[str] | None = None) -> list[str]:
    """Extract canonical skills mentioned in arbitrary job offer or CV text."""
    found: list[str] = []
    seen: set[str] = set()

    for entry in SKILL_CATALOG:
        # Guard ambiguous short/Polish words ("go", "jest", "ts", "js") in freeform prose
        matched = False
        for alias in entry.aliases:
            if alias == "go":
                if re.search(
                    r"(?:^|[^\w+#.])Go(?!-to-market)(?:$|(?![\w+#])(?!\.\w))",
                    text,
                ):
                    matched = True
                    break
            elif alias == "jest":
                if is_jest_tech_mention(text):
                    matched = True
                    break
            elif alias in ("ts", "js"):
                upper = alias.upper()
                if re.search(
                    rf"(?:^|[^\w+#.]){upper}(?:$|(?![\w+#])(?!\.\w))",
                    text,
                ):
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
