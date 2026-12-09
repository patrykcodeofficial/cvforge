"""Tests proving the LangGraph StateGraph catches hallucinations and retries with feedback."""

from __future__ import annotations

from app.db.seed import get_demo_profile
from app.graph.state import CvGraphState
from app.graph.workflow import build_cv_graph
from app.schemas.cv import SkillGroup, TailoredCvDraft, TailoredExperienceItem
from app.schemas.offer import ParsedOffer
from app.schemas.profile import CandidateProfile
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.llm import LocalTemplateLlmProvider, MatchedEvidence


class HallucinatingThenFixingLlm:
    """Test double that hallucinates on attempt 1 and repairs itself from LangGraph feedback on attempt 2."""

    def __init__(self) -> None:
        self.received_feedback: list[list[str]] = []
        self._clean_fallback = LocalTemplateLlmProvider()

    @property
    def provider_name(self) -> str:
        return "mock-hallucinating-llm"

    async def draft_cv(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> TailoredCvDraft:
        self.received_feedback.append(list(feedback))

        if attempt == 1:
            # Deliberately hallucinate Kubernetes + invented number 99 + drop profile experience
            return TailoredCvDraft(
                language=offer.language,
                headline="Senior Kubernetes Architect",
                summary="Passionate developer with 99% uptime in Kubernetes and React.",
                skills=[
                    SkillGroup(name="Core", skills=["React", "Kubernetes", "AWS"]),
                ],
                experience=[],
                projects=[],
            )

        # Attempt 2: verify feedback was explicitly delivered, then produce clean verified draft
        assert len(feedback) >= 3
        return await self._clean_fallback.draft_cv(profile, offer, evidence, feedback, attempt)


async def test_langgraph_catches_hallucination_and_recovers_on_attempt_2() -> None:
    profile = get_demo_profile()
    flaky_llm = HallucinatingThenFixingLlm()
    graph = build_cv_graph(llm=flaky_llm, embedder=LocalHashEmbeddingProvider())

    initial = CvGraphState(
        profile=profile,
        offer_text=(
            "Junior Frontend Developer (React / TypeScript) — NordCraft Studio\n"
            "Wymagania: React, TypeScript, Tailwind CSS, REST API, Kubernetes, AWS."
        ),
        offer_id=None,
        offer_title_hint="",
        offer_company_hint="",
        offer_keywords_hint=[],
        offer_language_hint=None,
        requested_language="auto",
        validation_errors=[],
        fits_one_page=True,
        page_fill=0.0,
        attempt=0,
        max_attempts=3,
        rendered_html="",
        provider="mock-hallucinating-llm",
        step_events=[],
    )

    final_state = await graph.ainvoke(initial)

    # Attempt 1 failed verification -> conditional edge looped back to draft_cv -> attempt 2 succeeded!
    assert final_state["attempt"] == 2
    assert final_state["validation_errors"] == []
    assert final_state["fits_one_page"] is True
    assert final_state["materialized_cv"].language == "pl"

    # Verify attempt 2 received concrete violation errors from attempt 1
    assert flaky_llm.received_feedback[0] == []
    feedback_on_retry = " ".join(flaky_llm.received_feedback[1])
    assert "Kubernetes" in feedback_on_retry
    assert "qasttor" in feedback_on_retry
    assert "99" in feedback_on_retry

    # Verify final HTML contains zero hallucinated skills
    assert "Kubernetes" not in final_state["rendered_html"]
    assert "Patryk Mikołajczak" in final_state["rendered_html"]


class OversizedThenCompactLlm:
    """Test double that produces a >1-page draft on attempt 1 and compacts cleanly on attempt 2."""

    def __init__(self) -> None:
        self.received_feedback: list[list[str]] = []
        self._clean = LocalTemplateLlmProvider()

    @property
    def provider_name(self) -> str:
        return "mock-oversized-llm"

    async def draft_cv(
        self,
        profile: CandidateProfile,
        offer: ParsedOffer,
        evidence: MatchedEvidence,
        feedback: list[str],
        attempt: int,
    ) -> TailoredCvDraft:
        self.received_feedback.append(list(feedback))
        if attempt == 1:
            # Valid facts, but huge verbose highlights that blow past 1 A4 page budget
            long_bullet = (
                "Budowałem serwery MCP i integracje AI w aplikacji React z TypeScript "
                "oraz rozwijałem endpointy REST API w Python i FastAPI z lokalną bazą SQLite. "
            ) * 18
            return TailoredCvDraft(
                language="pl",
                headline="Fullstack Developer (React, TypeScript, Python, AI)",
                summary="Rozwijam aplikacje webowe w React, TypeScript i Python z integracjami AI i MCP.",
                skills=[SkillGroup(name="Technologie", skills=list(profile.skills))],
                experience=[
                    TailoredExperienceItem(
                        id=profile.experience[0].id,
                        highlights=[long_bullet, long_bullet],
                    )
                ],
                projects=[],
            )
        return await self._clean.draft_cv(profile, offer, evidence, feedback, attempt)


async def test_langgraph_retries_when_cv_exceeds_one_a4_page() -> None:
    profile = get_demo_profile()
    llm = OversizedThenCompactLlm()
    graph = build_cv_graph(llm=llm, embedder=LocalHashEmbeddingProvider())

    initial = CvGraphState(
        profile=profile,
        offer_text="Fullstack Developer — Wymagania: React, TypeScript, Python, FastAPI, MCP.",
        offer_id=None,
        offer_title_hint="",
        offer_company_hint="",
        offer_keywords_hint=[],
        offer_language_hint=None,
        requested_language="pl",
        validation_errors=[],
        fits_one_page=True,
        page_fill=0.0,
        attempt=0,
        max_attempts=3,
        rendered_html="",
        provider=llm.provider_name,
        step_events=[],
    )

    final_state = await graph.ainvoke(initial)

    assert final_state["attempt"] == 2
    assert final_state["fits_one_page"] is True
    assert final_state["validation_errors"] == []
    assert any("A4" in msg or "page" in msg.lower() for msg in llm.received_feedback[1])
