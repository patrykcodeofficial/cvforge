"""Local side-by-side LLM benchmark for CV generation quality, speed, and validator compliance.

Usage (PowerShell):
    $env:NVIDIA_API_KEY = "nvapi-..."
    .\.venv\Scripts\python.exe scripts\benchmark_llms.py

Optional additional providers:
    $env:CEREBRAS_API_KEY = "..."
    $env:GROQ_API_KEY = "..."
    $env:GEMINI_API_KEY = "..."
"""

from __future__ import annotations

import asyncio
import os
import time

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


async def _bench_one(label: str, provider: LlmProvider) -> None:
    profile = get_demo_profile()
    evidence = MatchedEvidence(
        matched_skills=["Python", "FastAPI", "REST API", "PostgreSQL", "Git"],
        secondary_skills=["React", "TypeScript", "Tailwind CSS", "MCP"],
        missing_skills=["SQL", "Docker"],
        ranked_experience_highlights={e.id: list(e.highlights) for e in profile.experience},
        ranked_project_ids=[p.id for p in profile.projects],
        ranked_project_highlights={p.id: list(p.highlights) for p in profile.projects},
    )

    print(f"\n{'=' * 72}\nMODEL: {label}\n{'=' * 72}")
    t0 = time.perf_counter()
    try:
        draft = await provider.draft_cv(profile, SAMPLE_OFFER, evidence, feedback=[], attempt=1)
    except Exception as exc:
        print(f"FAILED ({time.perf_counter() - t0:.2f}s): {type(exc).__name__}: {exc}")
        return

    dt = time.perf_counter() - t0
    violations = validate_tailored_cv(profile, draft, expected_language="pl")
    materialized = apply_tailored_cv(profile, draft)
    fit = check_one_page_fit(materialized, render_cv_html(materialized))

    print(
        f"OK in {dt:.2f}s | violations={len(violations)} | fits_1_page={fit.fits_one_page} "
        f"(fill={fit.page_fill:.0%})"
    )
    if violations:
        for v in violations:
            print(f"  [!] {v}")
    print(f"\nHEADLINE:\n  {draft.headline}")
    print(f"\nSUMMARY:\n  {draft.summary}")
    for exp in draft.experience:
        print(f"\nEXPERIENCE ({exp.id}):")
        for b in exp.highlights:
            print(f"  - {b}")
    for proj in draft.projects:
        print(f"\nPROJECT ({proj.id}):")
        for b in proj.highlights:
            print(f"  - {b}")


async def main() -> None:
    jobs: list[tuple[str, LlmProvider]] = []

    nvidia_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if nvidia_key:
        for model in (
            "mistralai/mistral-large-4-1t-a52b",
            "nvidia/nemotron-3.5-super-v1-120b-a12b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
        ):
            jobs.append(
                (
                    f"nvidia:{model}",
                    OpenAICompatibleLlmProvider(
                        provider_label="nvidia",
                        base_url="https://integrate.api.nvidia.com/v1",
                        api_key=nvidia_key,
                        model=model,
                        timeout_seconds=30.0,
                    ),
                )
            )

    cerebras_key = os.environ.get("CEREBRAS_API_KEY", "").strip()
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
                        timeout_seconds=20.0,
                    ),
                )
            )

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        for model in ("openai/gpt-oss-120b", "llama-3.3-70b-versatile"):
            jobs.append(
                (
                    f"groq:{model}",
                    OpenAICompatibleLlmProvider(
                        provider_label="groq",
                        base_url="https://api.groq.com/openai/v1",
                        api_key=groq_key,
                        model=model,
                        timeout_seconds=20.0,
                    ),
                )
            )

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        jobs.append(
            (
                "gemini:gemini-3.8-flash",
                GeminiLlmProvider(api_key=gemini_key, model="gemini-3.8-flash", fallback_models=(), timeout_seconds=18.0),
            )
        )

    if not jobs:
        print("Set at least one env var: NVIDIA_API_KEY, CEREBRAS_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY.")
        return

    for label, provider in jobs:
        await _bench_one(label, provider)


if __name__ == "__main__":
    asyncio.run(main())
