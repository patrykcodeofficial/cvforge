# cvforge

[![CI](https://github.com/patrykcodeofficial/cvforge/actions/workflows/ci.yml/badge.svg)](https://github.com/patrykcodeofficial/cvforge/actions/workflows/ci.yml)

**Live Demo:** [cv.agreeablesky-03c23a1f.polandcentral.azurecontainerapps.io](https://cv.agreeablesky-03c23a1f.polandcentral.azurecontainerapps.io) · **Companion MCP Server:** [job-now](https://github.com/patrykcodeofficial/job-now)

A full-Python **ATS CV tailoring studio and hybrid IT job matcher** built with **FastAPI**, **LangGraph**, **SQLAlchemy 2.0 async**, **Alembic**, and **PostgreSQL + `pgvector`** (with zero-setup local SQLite support).

Upload an existing PDF resume or enter your profile manually, rank **16k+ real Polish IT job offers** via 2-stage hybrid lexical + vector search, inspect full offer descriptions (with direct portal redirect), and generate a verified, strictly single-page monochrome ATS A4 CV in Polish or English — with inline A4 editing and server-side WeasyPrint PDF export.

![cvforge live demo — hybrid IT offer matching and verified 1-page ATS CV studio](docs/cvforge-demo.gif)

## Why cvforge

Most AI resume generators silently invent skills, exaggerate metrics, leak robotic meta-commentary (*"tailored to this offer"*), or spill onto page two. `cvforge` treats the candidate profile as an immutable source of truth and enforces factual accuracy in deterministic Python code inside a stateful **LangGraph** verification loop:

1. **Zero-Hallucination Guardrail**: Deterministically validates every generated skill, experience/project ID, highlight count, number/metric (excluding date/CEFR noise), technology mention (including Polish inflections like *"w Dockerze"* / *"w Javie"*), natural technical skill category labels, and absence of generic AI clichés or meta-tailoring prose.
2. **Self-Correcting LangGraph Loop**: If a draft violates any rule or overflows 1 A4 page, the conditional edge feeds structured error messages back into `draft_cv` (up to 3 attempts). Cloud providers surface explicit HTTP `429` / `503` errors instead of silently degrading to boilerplate.
3. **High-Reasoning Multi-Provider LLMs**: Supports **Groq** (`openai/gpt-oss-120b` → `qwen/qwen3.8-27b` → `openai/gpt-oss-20b`, `reasoning_effort=high`, 8k TPM guard + shared 429 cooldown), **NVIDIA NIM**, **Cerebras**, **Google Gemini** (`gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.6-flash`), any OpenAI-compatible endpoint (`openai_compat`), plus a zero-cost deterministic `local` drafter for offline tests and CI evals.
4. **2-Stage Hybrid Retrieval (`JSONB GIN` + `pgvector HNSW`)**: Combines canonical skill aliasing (`React.js` = `React`, `ts` = `TypeScript`, `postgres` = `PostgreSQL`) and skill implication graphs with 64-dim vector cosine similarity (`<=>`) fused via Reciprocal Rank Fusion (RRF), backed by a 60s Top-50 cache with infinite-scroll pagination (10 per page).
5. **Wide Split-View Studio & Strict Monochrome ATS A4 PDF**: Review the full offer alongside the live-editable A4 sheet, edit any text inline (`PUT /api/cv/{run_id}`), and export an exact monochrome single-column A4 PDF via WeasyPrint (`@page { size: A4; margin: 15mm; }`) with automatic browser print fallback.

## Architecture

```mermaid
flowchart LR
  UI["Split-View Studio UI<br/>PDF upload · Offer View · Inline A4 Editor"] --> API["FastAPI<br/>REST + SSE + /apply Redirect"]
  API -->|pypdf| PDF["PDF / Freeform Parser<br/>CandidateProfile"]
  API --> Match["2-Stage Hybrid Matcher<br/>JSONB GIN + pgvector HNSW + RRF"]
  Match <--> DB[("PostgreSQL + pgvector<br/>16k+ IT offers (or local SQLite)")]

  subgraph Graph["LangGraph StateGraph"]
    direction LR
    N1["parse_offer<br/>PL/EN · skills"] --> N2["match_evidence<br/>rank bullets & projects"]
    N2 --> N3["draft_cv<br/>Groq / NVIDIA / Gemini / Local"]
    N3 --> N4["verify_and_fit<br/>zero-hallucination + 1-page A4"]
    N4 -. "violations or >1 page<br/>(retry ≤ 3 with feedback)" .-> N3
  end

  API -->|astream SSE| N1
  N4 -->|verified| DB
  N4 --> Out["Monochrome ATS HTML<br/>+ A4 PDF (WeasyPrint)"]
```

## Evaluation Results

Verified via `python -m evals.run_evals` across **15 PL/EN benchmark cases** (`evals/dataset.json`) plus **82 automated pytest tests** covering unit validation, Polish inflection traps, LangGraph retry loops, PostgreSQL 2-stage matching, inline CV edits, SSE streaming, and LLM fallback/cooldown behavior:

| Metric | Observed | Target |
|---|---:|---:|
| **Hallucination Rate** (validator violations + forbidden skill leaks) | **0.0%** (0 / 15) | `0.0%` |
| **One-Page A4 Fit Rate** | **100.0%** (15 / 15) | `100.0%` |
| **Language Match Rate** (`Auto` / `PL` / `EN`) | **100.0%** (15 / 15) | `100.0%` |
| **Hybrid Retrieval Recall@5** | **100.0%** (15 / 15) | `>= 90.0%` |
| **Avg. LangGraph Attempts** | **1.00** | `<= 2.0` |
| **Avg. End-to-End Latency (local provider)** | **~25–30 ms** | — |

In addition, `tests/test_graph.py` injects adversarial LLM doubles that deliberately hallucinate missing skills (`Kubernetes`), invent metrics (`99%`), drop experience entries, or overflow 1 A4 page on attempt 1, proving that the LangGraph conditional retry loop delivers structured error feedback and recovers to a verified 1-page CV on attempt 2.

## Quickstart

### Option 1: Docker Compose (PostgreSQL 16 + `pgvector` + WeasyPrint PDF)

```bash
git clone https://github.com/patrykcodeofficial/cvforge.git
cd cvforge
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000) for the studio UI, or [http://localhost:8000/docs](http://localhost:8000/docs) for OpenAPI/Swagger docs.

`docker-compose.yml` runs `alembic upgrade head` on startup (enabling `CREATE EXTENSION IF NOT EXISTS vector`), seeds 16 demo offers when the database is empty, sets `TRUST_PROXY_MODE=none` for local safety, and enables server-side WeasyPrint A4 PDF export.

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

Open [http://localhost:8000](http://localhost:8000). On bare Windows without GTK/Pango libraries, `GET /api/cv/{run_id}/pdf` returns HTTP `501` and the UI automatically falls back to exact `@page { size: A4; margin: 15mm; }` browser print-to-PDF.

### Option 3: Zero-Cost Cloud Deploy (Azure Container Apps + Neon `pgvector` + GHCR)

`cvforge` is hardened for a **0 zł** cloud setup on **Azure Container Apps (`0.25 vCPU / 0.5 GiB`, scale to zero)** + **Neon PostgreSQL (free tier with `pgvector`)** + **GitHub Container Registry (`ghcr.io`)**:

1. **Automated build & deploy**: Pushing to `main` runs `.github/workflows/docker-ghcr.yml`, publishing an immutable SHA image to `ghcr.io/<owner>/<repo>:<sha>` (with WeasyPrint + GTK/Pango, `--workers 1 --limit-concurrency 16`, and `asyncio.Semaphore(1)` around PDF rendering) and updating the Azure Container App when `AZURE_CREDENTIALS` is configured. On startup, the container initializes missing schema idempotently in a background task with bounded retry so cold starts bind HTTP immediately.
2. **Neon PostgreSQL**: Paste Neon's raw connection string (`postgresql://...?sslmode=require&channel_binding=require`) directly into `DATABASE_URL` — `normalize_database_url()` automatically rewrites it to `postgresql+asyncpg://` with `ssl="require"` and sets `statement_cache_size=0` for Neon `-pooler.` endpoints.
3. **Recommended Azure Container Apps env vars**:
   - `DATABASE_URL` = your Neon connection string
   - `LLM_PROVIDER` = `groq` (or `nvidia`, `cerebras`, `gemini`, `openai_compat`)
   - `GROQ_API_KEY` = your free Groq key (`LLM_REASONING_EFFORT=high` is default)
   - `SYNC_TOKEN` = random secret string (enables `POST /api/sync/run`)
   - `RATE_LIMIT_PER_MINUTE` = `10`, `TRUST_PROXY_MODE` = `envoy`
4. **Live Polish IT offers sync (every 6h)**: Add `CVFORGE_URL` and `SYNC_TOKEN` as GitHub repository secrets. `.github/workflows/sync-offers.yml` triggers `POST /api/sync/run?max_pages=150` every 6 hours to upsert fresh offers from `czyjesteldorado.pl` and prune expired ones.

### Enable Cloud LLM Providers (Groq / NVIDIA NIM / Gemini)

Copy `.env.example` to `.env` and set your preferred provider:

```dotenv
# Recommended free high-reasoning setup (Groq: ~500 tok/s, no credit card)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
LLM_REASONING_EFFORT=high
# Default chain: openai/gpt-oss-120b -> qwen/qwen3.8-27b -> openai/gpt-oss-20b

# Alternatives: LLM_PROVIDER=nvidia | cerebras | gemini | openai_compat | local
```

You can benchmark multiple providers side-by-side on CV quality, speed, reasoning tokens, and validator compliance with:

```bash
python scripts/benchmark_llms.py --effort high
```

## API Reference

| Method & Path | Description |
|---|---|
| `GET /` | Split-View Studio web app (PDF upload, profile form, Top-50 hybrid matcher, offer detail, live-editable A4 CV) |
| `GET /health` | Service health, active DB dialect, indexed offer count, LLM provider/models/reasoning effort, WeasyPrint status |
| `GET /api/profile/demo` | Canonical demo candidate profile JSON |
| `POST /api/profile/parse-pdf` | Multipart PDF upload parsed with `pypdf` into structured `CandidateProfile` JSON |
| `POST /api/offers/match` | 2-stage hybrid lexical-alias + vector cosine matching (`offset`/`limit`, Top-50 cap) |
| `GET /api/offers/{offer_id}/apply` | Resolves & caches the direct source-portal redirect (`302`) for an indexed offer |
| `POST /api/sync/run` | Bounded sync (`max_pages=1..300`, default `80`) of unseen `czyjesteldorado.pl` offers (`X-Sync-Token` protected) |
| `POST /api/cv/generate/stream` | Server-Sent Events (SSE) stream emitting LangGraph node progress, heartbeats, and final verified CV |
| `POST /api/cv/generate` | Synchronous JSON equivalent returning `run_id`, verification metadata, structured CV, and ATS HTML |
| `PUT /api/cv/{run_id}` | Persists inline A4 edits, re-renders monochrome ATS HTML, and re-checks 1-page fit before PDF export |
| `GET /api/cv/{run_id}/html` | Standalone monochrome ATS Layout A HTML document |
| `GET /api/cv/{run_id}/pdf` | Real A4 PDF via WeasyPrint (`200`), or clean print-fallback hint (`501`) when GTK is absent |

## Development & Verification

```bash
# Lint
ruff check .

# Database migrations
alembic upgrade head

# Unit, LangGraph retry, API, security, and eval gate tests
pytest -v

# 15-case PL/EN evaluation benchmark
python -m evals.run_evals
```

## Tech Stack

- **API & Web**: FastAPI, Uvicorn, Server-Sent Events (SSE), Pydantic v2, `pydantic-settings`, vanilla ES + Tailwind CSS
- **Agent Workflow**: LangGraph (`StateGraph` with conditional verification & 1-page fit loop), `langchain-core`
- **Database & Vector Search**: SQLAlchemy 2.0 async, Alembic, `asyncpg`, `pgvector` (HNSW + JSONB GIN), `aiosqlite`
- **Document Processing**: `pypdf` (PDF upload & freeform parsing), WeasyPrint (server-side A4 PDF rendering)
- **LLM / Embeddings**: Groq (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`), NVIDIA NIM, Cerebras, Google Gemini (`google-genai`), generic OpenAI-compatible, plus offline deterministic local engine
- **Quality**: Pytest, `pytest-asyncio`, `httpx`, Ruff, GitHub Actions CI & GHCR auto-deploy
