"""Pytest quality gate wrapping the 15-case PL/EN evaluation benchmark."""

from __future__ import annotations

from evals.run_evals import run_eval_suite


async def test_15_case_eval_suite_meets_strict_thresholds() -> None:
    summary = await run_eval_suite()
    assert summary.total_cases == 15
    assert summary.hallucination_rate == 0.0, [
        (c.id, c.hallucinations) for c in summary.cases if c.hallucinations
    ]
    assert summary.one_page_fit_rate == 1.0, [
        (c.id, c.page_fill) for c in summary.cases if not c.fits_one_page
    ]
    assert summary.language_match_rate == 1.0
    assert summary.retrieval_recall_at_5 >= 0.90
