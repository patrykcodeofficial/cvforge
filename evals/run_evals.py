"""Automated evaluation harness for cvforge (15 PL/EN benchmark cases).

Computes:
- hallucination_rate: share of cases with ANY validator violation or forbidden skill leak (target: 0.0%)
- one_page_fit_rate: share of cases fitting 1 A4 page (target: 100.0%)
- language_match_rate: share of cases matching expected PL/EN language (target: 100.0%)
- retrieval_recall_at_5: share of cases whose expected offer slug appears in hybrid top-5 matches

Usage:
    python -m evals.run_evals
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.db.seed import seed_offers_if_empty
from app.db.session import DatabaseManager
from app.graph.state import CvGraphState
from app.graph.workflow import build_cv_graph
from app.schemas.offer import OfferMatchRequest
from app.schemas.profile import CandidateProfile
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.llm import LocalTemplateLlmProvider
from app.services.matching import match_job_offers
from app.services.skills import contains_term
from app.services.validator import validate_tailored_cv

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


@dataclass
class CaseResult:
    id: str
    passed: bool
    hallucinations: list[str]
    fits_one_page: bool
    page_fill: float
    language_matched: bool
    retrieval_hit_at_5: bool
    attempts: int
    latency_ms: int


@dataclass
class EvalSummary:
    total_cases: int
    hallucination_rate: float
    one_page_fit_rate: float
    language_match_rate: float
    retrieval_recall_at_5: float
    avg_attempts: float
    avg_latency_ms: float
    cases: list[CaseResult]


async def run_eval_suite(dataset_path: Path = DATASET_PATH) -> EvalSummary:
    """Execute all evaluation cases against an isolated in-memory async SQLite database."""
    raw_cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    embedder = LocalHashEmbeddingProvider()
    llm = LocalTemplateLlmProvider()
    graph = build_cv_graph(llm=llm, embedder=embedder)

    db = DatabaseManager("sqlite+aiosqlite:///:memory:")
    await db.init_schema()

    case_results: list[CaseResult] = []
    try:
        async with db.session_factory() as session:
            await seed_offers_if_empty(session, embedder=embedder)

            for case in raw_cases:
                profile = CandidateProfile.model_validate(case["profile"])
                requested_lang = case.get("requested_language", "auto")
                expected_lang = case["expected_language"]
                expected_slugs = set(case.get("expected_offer_slugs") or [])
                forbidden_skills = list(case.get("forbidden_skills") or [])

                # 1. Retrieval Recall@5 against seeded 16-offer DB
                match_resp = await match_job_offers(
                    session=session,
                    request=OfferMatchRequest(
                        skills=profile.skills,
                        role=profile.role,
                        summary=profile.summary,
                        limit=5,
                    ),
                    embedder=embedder,
                )
                top5_slugs = {m.offer.slug for m in match_resp.matches}
                retrieval_hit = bool(expected_slugs & top5_slugs) if expected_slugs else True

                # 2. Full LangGraph CV generation + strict verification
                initial = CvGraphState(
                    profile=profile,
                    offer_text=case["offer_text"],
                    offer_id=None,
                    offer_title_hint="",
                    offer_company_hint="",
                    offer_keywords_hint=[],
                    offer_language_hint=None,
                    requested_language=requested_lang,
                    validation_errors=[],
                    fits_one_page=True,
                    page_fill=0.0,
                    attempt=0,
                    max_attempts=3,
                    rendered_html="",
                    provider="local",
                    step_events=[],
                )
                started = time.perf_counter()
                final = await graph.ainvoke(initial)
                elapsed_ms = int((time.perf_counter() - started) * 1000)

                draft = final["draft_cv"]
                materialized = final["materialized_cv"]
                rendered_html = str(final["rendered_html"])
                fits = bool(final["fits_one_page"])
                page_fill = float(final["page_fill"])
                attempts = int(final["attempt"])

                # Strict deterministic check + forbidden skill leak check on final rendered HTML
                violations = validate_tailored_cv(profile, draft)
                for forb in forbidden_skills:
                    if contains_term(rendered_html, forb):
                        violations.append(f'forbidden skill "{forb}" leaked into rendered HTML')

                lang_matched = materialized.language == expected_lang
                passed = (len(violations) == 0) and fits and lang_matched and retrieval_hit

                case_results.append(
                    CaseResult(
                        id=str(case["id"]),
                        passed=passed,
                        hallucinations=violations,
                        fits_one_page=fits,
                        page_fill=page_fill,
                        language_matched=lang_matched,
                        retrieval_hit_at_5=retrieval_hit,
                        attempts=attempts,
                        latency_ms=elapsed_ms,
                    )
                )
    finally:
        await db.dispose()

    total = len(case_results)
    hallucinated = sum(1 for c in case_results if len(c.hallucinations) > 0)
    one_page = sum(1 for c in case_results if c.fits_one_page)
    lang_ok = sum(1 for c in case_results if c.language_matched)
    recall_ok = sum(1 for c in case_results if c.retrieval_hit_at_5)

    return EvalSummary(
        total_cases=total,
        hallucination_rate=round(hallucinated / total, 4) if total else 0.0,
        one_page_fit_rate=round(one_page / total, 4) if total else 0.0,
        language_match_rate=round(lang_ok / total, 4) if total else 0.0,
        retrieval_recall_at_5=round(recall_ok / total, 4) if total else 0.0,
        avg_attempts=round(sum(c.attempts for c in case_results) / total, 2) if total else 0.0,
        avg_latency_ms=round(sum(c.latency_ms for c in case_results) / total, 2) if total else 0.0,
        cases=case_results,
    )


def main() -> int:
    summary = asyncio.run(run_eval_suite())
    print("=" * 68)
    print(f"cvforge Evaluation Suite ({summary.total_cases} PL/EN cases)")
    print("=" * 68)
    print(f"  hallucination_rate    : {summary.hallucination_rate * 100:5.1f}%  (target: 0.0%)")
    print(f"  one_page_fit_rate     : {summary.one_page_fit_rate * 100:5.1f}%  (target: 100.0%)")
    print(f"  language_match_rate   : {summary.language_match_rate * 100:5.1f}%  (target: 100.0%)")
    print(f"  retrieval_recall_at_5 : {summary.retrieval_recall_at_5 * 100:5.1f}%  (target: >= 90.0%)")
    print(f"  avg_attempts          : {summary.avg_attempts:.2f}")
    print(f"  avg_latency_ms        : {summary.avg_latency_ms:.1f} ms")
    print("-" * 68)
    for c in summary.cases:
        status_str = "PASS" if c.passed else "FAIL"
        print(
            f"  [{status_str}] {c.id:<36} "
            f"fill={int(c.page_fill * 100):3d}% att={c.attempts} "
            f"r@5={'Y' if c.retrieval_hit_at_5 else 'N'} "
            f"lang={'Y' if c.language_matched else 'N'}"
        )
        for err in c.hallucinations:
            print(f"         ! {err}")
    print("=" * 68)

    if "--json" in sys.argv:
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))

    ok = (
        summary.hallucination_rate == 0.0
        and summary.one_page_fit_rate == 1.0
        and summary.language_match_rate == 1.0
        and summary.retrieval_recall_at_5 >= 0.90
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
