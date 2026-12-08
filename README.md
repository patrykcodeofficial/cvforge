# cvforge

A full-Python, zero-hallucination **ATS CV tailoring engine and hybrid job matcher** built with **FastAPI**, **LangGraph**, **SQLAlchemy 2.0 async**, **Alembic**, and **PostgreSQL + `pgvector`** (with zero-setup local SQLite support).

Upload an existing PDF resume or enter your skills manually, rank IT job offers via hybrid skill-alias + vector search, and stream a verified, strictly single-page monochrome ATS A4 CV in Polish or English.

## Why cvforge

Most AI resume generators silently invent skills, exaggerate metrics, or spill onto a second page. `cvforge` treats the candidate profile as an immutable source of truth and enforces factual accuracy in deterministic Python code inside a stateful **LangGraph** verification loop:

1. **Zero-Hallucination Guardrail**: Every generated skill, experience/project ID, highlight count, number/metric, and technology mention is validated deterministically against the candidate's canonical profile.
2. **Self-Correcting LangGraph Loop**: If a draft invents a missing technology, drops a job, fabricates a percentage, uses generic AI buzzwords, or overflows 1 A4 page, the conditional edge routes explicit error feedback back to `draft_cv` (up to 3 attempts).
3. **Hybrid Retrieval (`pgvector` + Lexical Aliasing)**: Combines normalized technology overlap (`React.js` = `React`, `ts` = `TypeScript`, `postgres` = `PostgreSQL`) with 64-dim vector cosine similarity (`pgvector` `<=>` on PostgreSQL, pure-Python cosine on SQLite) fused via Reciprocal Rank Fusion (RRF).
4. **Strict Monochrome ATS Layout A**: Single-column A4 HTML/CSS (`@page { size: A4; margin: 15mm; }`, `#000` / `#555` / `#ccc`, plain comma-separated skills, zero decorative icons or multi-column traps) rendered to PDF via WeasyPrint (Docker/Linux) or browser print fallback.
5. **Works Offline for 0 zł**: Ships with deterministic local drafting and local feature-hashing embeddings out of the box, with seamless opt-in upgrade to Google Gemini (`gemini-2.5-flash` + `text-embedding-004`).

## Architecture

```mermaid
flowchart LR
  UI["Web UI / REST Client<br/>PDF upload · profile · SSE"] --> API["FastAPI<br/>REST + SSE stream"]
  API -->|pypdf| PDF["PDF Parser<br/>CandidateProfile"]
  API --> Match["Hybrid Matcher<br/>Alias Overlap + RRF + Cosine"]
  Match <--> DB[("PostgreSQL + pgvector<br/>(or local SQLite)")]

  subgraph Graph["LangGraph StateGraph"]
    direction LR
    N1["parse_offer<br/>PL/EN · skills"] --> N2["match_evidence<br/>rank bullets & projects"]
    N2 --> N3["draft_cv<br/>Local / Gemini JSON"]
    N3 --> N4["verify_and_fit<br/>zero-hallucination + 1-page A4"]
    N4 -. "violations or >1 page<br/>(retry ≤ 3 with feedback)" .-> N3
  end

  API -->|astream SSE| N1
  N4 -->|verified| DB
  N4 --> Out["Monochrome ATS HTML<br/>+ A4 PDF (WeasyPrint)"]
```

## Evaluation Results

Verified via `python -m evals.run_evals` across **15 PL/EN benchmark cases** (`evals/dataset.json`), covering frontend, full-stack, Python backend, AI/MCP/RAG, Java/Spring, Go/Cloud, DevOps, explicit PL/EN overrides, skill aliases, and dense multi-role profiles:

| Metric | Observed | Target |
|---|---:|---:|
| **Hallucination Rate** (validator violations + forbidden skill leaks) | **0.0%** (0 / 15) | `0.0%` |
| **One-Page A4 Fit Rate** | **100.0%** (15 / 15) | `100.0%` |
| **Language Match Rate** (`Auto` / `PL` / `EN`) | **100.0%** (15 / 15) | `100.0%` |
| **Hybrid Retrieval Recall@5** | **100.0%** (15 / 15) | `>= 90.0%` |
| **Avg. LangGraph Attempts** | **1.00** | `<= 2.0` |
| **Avg. End-to-End Latency (local provider)** | **~22 ms** | — |

In addition, `tests/test_graph.py` injects adversarial LLM doubles that deliberately hallucinate missing skills (`Kubernetes`), invent metrics (`99%`), drop experience entries, or overflow 1 A4 page on attempt 1, verifying that the LangGraph conditional retry loop delivers structured error feedback and recovers to a verified 1-page CV on attempt 2.

## Quickstart

### Option 1: Docker Compose (PostgreSQL 16 + `pgvector` + WeasyPrint PDF)

```bash
git clone <repo-url> cvforge
cd cvforge
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000) for the UI, or [http://localhost:8000/docs](http://localhost:8000/docs) for interactive OpenAPI/Swagger docs.

The container automatically runs `alembic upgrade head` (enabling `CREATE EXTENSION IF NOT EXISTS vector`), seeds 16 realistic Polish IT offers with vector embeddings, and enables server-side WeasyPrint A4 PDF export.

### Option 2: Local Python (Zero Docker, SQLite + `aiosqlite`)

Requires Python 3.11+:

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -e ".[dev,gemini]"
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000). On bare Windows without GTK/Pango system libraries, `GET /api/cv/{run_id}/pdf` returns HTTP `501` and the UI automatically falls back to exact `@page { size: A4; margin: 15mm; }` print-to-PDF.

### Option 3: Free-Tier Cloud Deploy (Azure Container Apps + Neon `pgvector` + GHCR)

`cvforge` is hardened for a **0 zł** cloud setup on **Azure Container Apps (`0.25 vCPU / 0.5 GiB`, scale to zero)** + **Neon PostgreSQL (free tier with `pgvector`)** + **GitHub Container Registry (`ghcr.io`)**:

1. **Container image (automatic)**: Pushing to `main` runs `.github/workflows/docker-ghcr.yml`, building and publishing `ghcr.io/<owner>/<repo>:latest` (with WeasyPrint + GTK/Pango, `--workers 1 --limit-concurrency 16`, and `asyncio.Semaphore(2)` around PDF rendering).
2. **Neon PostgreSQL**: Create a free Neon database and paste its raw connection string (`postgresql://...?sslmode=require&channel_binding=require`) directly into `DATABASE_URL` — `cvforge` and Alembic automatically rewrite it to `postgresql+asyncpg://` with `ssl="require"` and enable `CREATE EXTENSION IF NOT EXISTS vector`.
3. **Azure Container Apps env vars**:
   - `DATABASE_URL` = your Neon connection string
   - `SYNC_TOKEN` = random secret string (enables `POST /api/sync/run`)
   - `RATE_LIMIT_PER_MINUTE` = `10` (per-IP sliding window on CV generation & PDF upload)
   - Optional: `LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`, `GEMINI_API_KEY=...`
4. **Live Polish IT offers sync (every 6h)**: Add `CVFORGE_URL` (your Azure app URL) and `SYNC_TOKEN` as GitHub repository secrets. `.github/workflows/sync-offers.yml` automatically fetches up to 35 newest unseen offers from `czyjesteldorado.pl` every 6 hours and upserts them with vector embeddings.

### Optional: Enable Google Gemini (LLM + Embeddings)

Copy `.env.example` to `.env` and add your Gemini API key (free tier works):

```dotenv
LLM_PROVIDER=gemini
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=text-embedding-004
```

Structured JSON outputs (`response_schema=TailoredCvDraft`) are validated by the exact same deterministic zero-hallucination guardrail before returning to the user.

## API Reference

| Method & Path | Description |
|---|---|
| `GET /` | Web workspace (PDF upload, manual profile editor, live matched offers, SSE progress, ATS A4 preview) |
| `GET /health` | Service health, active DB dialect, indexed offer count, LLM/embedding providers, WeasyPrint status |
| `GET /api/profile/demo` | Canonical demo candidate profile JSON |
| `POST /api/profile/parse-pdf` | Multipart PDF upload parsed with `pypdf` into structured `CandidateProfile` JSON |
| `POST /api/offers/match` | Hybrid lexical-alias + vector cosine matching against indexed IT offers |
| `POST /api/sync/run` | Bounded sync of newest unseen `czyjesteldorado.pl` offers with embeddings (`X-Sync-Token` protected) |
| `POST /api/cv/generate/stream` | Server-Sent Events (SSE) stream emitting live LangGraph node updates and the final verified CV |
| `POST /api/cv/generate` | Synchronous JSON equivalent returning `run_id`, verification metadata, structured CV, and ATS HTML |
| `GET /api/cv/{run_id}/html` | Standalone monochrome ATS Layout A HTML document |
| `GET /api/cv/{run_id}/pdf` | Real A4 PDF via WeasyPrint (`200`), or clean print-fallback hint (`501`) when GTK is absent |

## Development & Verification

```bash
# Lint
ruff check .

# Database migrations
alembic upgrade head

# Unit, LangGraph retry, API, and eval gate tests
pytest -v

# 15-case PL/EN benchmark report
python -m evals.run_evals
```

## Tech Stack

- **API & Web**: FastAPI, Uvicorn, Server-Sent Events (SSE), Pydantic v2, `pydantic-settings`
- **Agent Workflow**: LangGraph (`StateGraph` with conditional verification loop), `langchain-core`
- **Database & Vector Search**: SQLAlchemy 2.0 async, Alembic, `asyncpg`, `pgvector`, `aiosqlite`
- **Document Processing**: `pypdf` (PDF upload parsing), WeasyPrint (optional A4 PDF rendering)
- **LLM / Embeddings**: Offline deterministic local engine + optional `google-genai` (`gemini-2.5-flash`, `text-embedding-004`)
- **Quality**: Pytest, `pytest-asyncio`, `httpx`, Ruff, GitHub Actions CI
