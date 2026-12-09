r"""Local side-by-side LLM benchmark for CV generation quality, high reasoning, speed, and validator compliance.

Usage (PowerShell):
    $env:NVIDIA_API_KEY = "nvapi-..."
    .\.venv\Scripts\python.exe scripts\benchmark_llms.py

Optional flags:
    .\.venv\Scripts\python.exe scripts\benchmark_llms.py --effort high --max-tokens 8192 --timeout 90
    .\.venv\Scripts\python.exe scripts\benchmark_llms.py --filter super,glm,minimax

Optional additional providers:
    $env:CEREBRAS_API_KEY = "..."
    $env:GROQ_API_KEY = "..."
    $env:GEMINI_API_KEY = "..."
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from dataclasses import dataclass

import httpx

from app.config import get_settings
from app.db.seed import get_demo_profile
from app.schemas.offer import ParsedOffer
from app.services.ats_renderer import check_one_page_fit, render_cv_html
from app.services.llm import (
    GeminiLlmProvider,
    LlmProvider,
    MatchedEvidence,
    OpenAICompatibleLlmProvider,
)
from app.services.validator import apply_tailored_cv, validate_tailored_cv

SAMPLE_OFFER = ParsedOffer(
    title="Mid/Senior Python Developer",
    company="EuroCert Sp. z o.o.",
    language="pl",
    required_skills=["Python", "FastAPI", "REST API", "PostgreSQL", "Git", "SQL", "Docker"],
    raw_text=(
        "Mid/Senior Python Developer — EuroCert Sp. z o.o. (Warszawa / Hybryda).\n"
        "Rozwój i utrzymanie oprogramowania backendowego w Pythonie i interfejsów REST API.\n"
        "Wymagania: Python, FastAPI, projektowanie i rozwój REST API, bazy danych PostgreSQL, "
        "praca z systemem kontroli wersji Git, czysty kod oraz testy jednostkowe i integracyjne."
    ),
)

# Priority order of Free Endpoint NVIDIA NIM reasoning models to benchmark
NVIDIA_CANDIDATE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("glm-5-3-flash", "glm-5.3-flash"),
    ("minimax-m3.1-flash",),
    ("step-5-preview", "step-5", "stepfun"),
)

NVIDIA_FALLBACK_IDS: tuple[str, ...] = (
    "z-ai/glm-5-3-flash",
    "minimaxai/minimax-m3.1-flash",
    "stepfun-ai/step-5-preview",
)


@dataclass
class BenchSummary:
    label: str
    ok: bool
    seconds: float
    effort: str = "high"
    violations: int = 0
    fits: bool = False
    fill: float = 0.0
    reasoning_chars: int = 0
    completion_tokens: int = 0
    error: str = ""


GROQ_CANDIDATE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("openai/gpt-oss-120b", "gpt-oss-120b"),
    ("qwen/qwen3.8-27b", "qwen/qwen3", "qwen"),
    ("openai/gpt-oss-20b", "gpt-oss-20b"),
    ("kimi-k2",),
    ("llama-4-maverick",),
    ("llama-4-scout",),
)

GROQ_FALLBACK_IDS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
)


async def _resolve_live_models(
    base_url: str,
    api_key: str,
    groups: tuple[tuple[str, ...], ...],
    fallback_ids: tuple[str, ...],
    label: str,
) -> list[str]:
    """Query live /v1/models endpoint to resolve exact active model slugs without 404 typos."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                f"{base_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            data = resp.json()
        live_ids = [
            item["id"]
            for item in (data.get("data") or [])
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]
    except Exception as exc:
        print(f"[warn] Could not fetch live {label} /models ({exc}); using default IDs.")
        return list(fallback_ids)

    resolved: list[str] = []
    for aliases in groups:
        for alias in aliases:
            matches = [
                mid
                for mid in live_ids
                if alias in mid.lower()
                and not any(
                    skip in mid.lower()
                    for skip in ("embed", "safety", "guard", "translate", "whisper", "tts", "orpheus", "playai")
                )
            ]
            if matches:
                chosen = sorted(matches)[0]
                if chosen not in resolved:
                    resolved.append(chosen)
                break
    return resolved or list(fallback_ids)


async def _bench_one(label: str, provider: LlmProvider) -> BenchSummary:
    profile = get_demo_profile()
    evidence = MatchedEvidence(
        matched_skills=["Python", "FastAPI", "REST API", "PostgreSQL", "Git"],
        secondary_skills=["React", "TypeScript", "Tailwind CSS", "MCP"],
        missing_skills=["SQL", "Docker"],
        ranked_experience_highlights={e.id: list(e.highlights) for e in profile.experience},
        ranked_project_ids=[p.id for p in profile.projects],
        ranked_project_highlights={p.id: list(p.highlights) for p in profile.projects},
    )

    print(f"\n{'=' * 76}\nMODEL: {label}\n{'=' * 76}")
    t0 = time.perf_counter()
    try:
        draft = await provider.draft_cv(profile, SAMPLE_OFFER, evidence, feedback=[], attempt=1)
    except Exception as exc:
        dt = time.perf_counter() - t0
        msg = f"{type(exc).__name__}: {exc}"
        print(f"FAILED ({dt:.2f}s): {msg}")
        return BenchSummary(label=label, ok=False, seconds=dt, error=msg[:90])

    dt = time.perf_counter() - t0
    violations = validate_tailored_cv(profile, draft, expected_language="pl")
    materialized = apply_tailored_cv(profile, draft)
    fit = check_one_page_fit(materialized, render_cv_html(materialized))

    effective_effort = getattr(provider, "last_effective_reasoning_effort", "n/a")
    reasoning_chars = getattr(provider, "last_reasoning_chars", 0)
    usage = getattr(provider, "last_usage", {}) or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)

    print(
        f"OK in {dt:.2f}s | effort={effective_effort} | violations={len(violations)} | "
        f"fits_1_page={fit.fits_one_page} (fill={fit.page_fill:.0%}) | "
        f"reasoning_chars={reasoning_chars} | out_tokens={completion_tokens}"
    )
    if violations:
        for v in violations:
            print(f"  [!] {v}")
    print(f"\nHEADLINE:\n  {draft.headline}")
    print(f"\nSUMMARY:\n  {draft.summary}")
    print("\nSKILLS:")
    for sg in draft.skills:
        print(f"  {sg.name}: {', '.join(sg.skills)}")
    for exp in draft.experience:
        print(f"\nEXPERIENCE ({exp.id}):")
        for b in exp.highlights:
            print(f"  - {b}")
    for proj in draft.projects:
        print(f"\nPROJECT ({proj.id}):")
        for b in proj.highlights:
            print(f"  - {b}")

    return BenchSummary(
        label=label,
        ok=True,
        seconds=dt,
        effort=effective_effort,
        violations=len(violations),
        fits=fit.fits_one_page,
        fill=fit.page_fill,
        reasoning_chars=reasoning_chars,
        completion_tokens=completion_tokens,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark cloud LLMs for cvforge CV quality and speed.")
    parser.add_argument(
        "--effort",
        choices=("high", "medium", "low", "none"),
        default="high",
        help="reasoning_effort sent to OpenAI-compatible reasoning models (default: high)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Total output token budget covering reasoning + JSON answer (default: 8192)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Per-model request timeout in seconds (default: 45.0)",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Comma-separated substrings to filter models (e.g. --filter glm,minimax,super)",
    )
    return parser.parse_args()


async def main() -> None:
    args = _parse_args()
    filters = [part.strip().lower() for part in args.filter.split(",") if part.strip()]
    jobs: list[tuple[str, LlmProvider]] = []

    cfg = get_settings()
    nvidia_key = (os.environ.get("NVIDIA_API_KEY") or cfg.nvidia_api_key or "").strip()
    if nvidia_key:
        nvidia_models = await _resolve_live_models(
            "https://integrate.api.nvidia.com/v1",
            nvidia_key,
            NVIDIA_CANDIDATE_GROUPS,
            NVIDIA_FALLBACK_IDS,
            "NVIDIA",
        )
        print(f"NVIDIA live models matched ({len(nvidia_models)}): {', '.join(nvidia_models)}")
        for model in nvidia_models:
            jobs.append(
                (
                    f"nvidia:{model}",
                    OpenAICompatibleLlmProvider(
                        provider_label="nvidia",
                        base_url="https://integrate.api.nvidia.com/v1",
                        api_key=nvidia_key,
                        model=model,
                        timeout_seconds=args.timeout,
                        reasoning_effort=args.effort,
                        max_tokens=args.max_tokens,
                    ),
                )
            )

    cerebras_key = (os.environ.get("CEREBRAS_API_KEY") or cfg.cerebras_api_key or "").strip()
    if cerebras_key:
        for model in ("gpt-oss-120b", "qwen-3-32b"):
            jobs.append(
                (
                    f"cerebras:{model}",
                    OpenAICompatibleLlmProvider(
                        provider_label="cerebras",
                        base_url="https://api.cerebras.ai/v1",
                        api_key=cerebras_key,
                        model=model,
                        timeout_seconds=args.timeout,
                        reasoning_effort=args.effort,
                        max_tokens=args.max_tokens,
                        use_max_completion_tokens=True,
                        reasoning_format="parsed",
                    ),
                )
            )

    groq_key = (os.environ.get("GROQ_API_KEY") or cfg.groq_api_key or "").strip()
    if groq_key:
        groq_models = await _resolve_live_models(
            "https://api.groq.com/openai/v1",
            groq_key,
            GROQ_CANDIDATE_GROUPS,
            GROQ_FALLBACK_IDS,
            "Groq",
        )
        print(f"Groq live models matched ({len(groq_models)}): {', '.join(groq_models)}")
        groq_cap = min(args.max_tokens, cfg.groq_max_tokens)
        for model in groq_models:
            jobs.append(
                (
                    f"groq:{model}",
                    OpenAICompatibleLlmProvider(
                        provider_label="groq",
                        base_url="https://api.groq.com/openai/v1",
                        api_key=groq_key,
                        model=model,
                        timeout_seconds=max(args.timeout, 35.0),
                        reasoning_effort=args.effort,
                        max_tokens=groq_cap,
                        use_max_completion_tokens=True,
                        reasoning_format="parsed",
                    ),
                )
            )

    gemini_key = (os.environ.get("GEMINI_API_KEY") or cfg.gemini_api_key or "").strip()
    if gemini_key:
        jobs.append(
            (
                "gemini:gemini-3.8-flash",
                GeminiLlmProvider(api_key=gemini_key, model="gemini-3.8-flash", fallback_models=(), timeout_seconds=25.0),
            )
        )

    if filters:
        jobs = [(lbl, prov) for lbl, prov in jobs if any(f in lbl.lower() for f in filters)]

    if not jobs:
        print("Set at least one env var: NVIDIA_API_KEY, CEREBRAS_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY.")
        return

    print(f"Running {len(jobs)} model(s) | reasoning_effort={args.effort} | max_tokens={args.max_tokens} | timeout={args.timeout}s")
    results: list[BenchSummary] = []
    for label, provider in jobs:
        results.append(await _bench_one(label, provider))

    print(f"\n{'=' * 76}\nSCOREBOARD (reasoning_effort={args.effort}, max_tokens={args.max_tokens})\n{'=' * 76}")
    for r in results:
        if r.ok:
            print(
                f"  OK   | {r.seconds:6.2f}s | eff={r.effort:6s} | viol={r.violations} | "
                f"fit={str(r.fits):5s} ({r.fill:3.0%}) | reason={r.reasoning_chars:5d}ch | "
                f"tok={r.completion_tokens:5d} | {r.label}"
            )
        else:
            print(f"  FAIL | {r.seconds:6.2f}s | {r.label} -> {r.error}")


if __name__ == "__main__":
    asyncio.run(main())
