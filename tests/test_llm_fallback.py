"""Unit tests for the ordered Gemini multi-model fallback chain."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.db.seed import get_demo_profile
from app.schemas.cv import SkillGroup, TailoredCvDraft, TailoredExperienceItem, TailoredProjectItem
from app.schemas.offer import ParsedOffer
from app.services.llm import GeminiLlmProvider, MatchedEvidence, get_llm_provider


def _sample_offer() -> ParsedOffer:
    return ParsedOffer(
        title="Python AI Engineer",
        company="Acme",
        language="pl",
        required_skills=["Python", "FastAPI", "MCP"],
        raw_text="Python FastAPI MCP developer",
    )


def _sample_evidence() -> MatchedEvidence:
    return MatchedEvidence(
        matched_skills=["Python", "FastAPI", "MCP"],
        secondary_skills=["React", "TypeScript"],
        missing_skills=[],
        ranked_experience_highlights={"exp-studio-cyfrowe": ["Budowa komponentów UI w React."]},
        ranked_project_ids=["proj-jobnow"],
        ranked_project_highlights={"proj-jobnow": ["Backend w Python i FastAPI z serwerem MCP."]},
    )


def _valid_draft() -> TailoredCvDraft:
    return TailoredCvDraft(
        language="pl",
        headline="Python AI Engineer · Python, FastAPI, MCP",
        summary="Developer z doświadczeniem w Python, FastAPI i MCP.",
        skills=[SkillGroup(name="Dopasowane do oferty", skills=["Python", "FastAPI", "MCP"])],
        experience=[TailoredExperienceItem(id="exp-studio-cyfrowe", highlights=["Budowa komponentów UI w React."])],
        projects=[TailoredProjectItem(id="proj-jobnow", highlights=["Backend w Python i FastAPI z serwerem MCP."])],
    )


def test_default_gemini_model_chain() -> None:
    cfg = Settings(llm_provider="gemini", gemini_api_key="test-key")
    assert cfg.gemini_model_chain == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ]
    provider = get_llm_provider(cfg)
    assert isinstance(provider, GeminiLlmProvider)
    assert provider.models == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]


@pytest.mark.asyncio
async def test_gemini_falls_back_through_chain_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = GeminiLlmProvider(
        api_key="test-key",
        model="gemini-4-hydrogen",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
    )
    called: list[str] = []

    async def fake_call(model_name: str, _prompt: str) -> TailoredCvDraft | None:
        called.append(model_name)
        if model_name == "gemini-4-hydrogen":
            raise RuntimeError("429 ResourceExhausted")
        if model_name == "gemini-3.8-flash":
            raise RuntimeError("429 ResourceExhausted")
        return _valid_draft()

    monkeypatch.setattr(provider, "_call_single_model", fake_call)

    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert called == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
    assert provider.provider_name == "gemini:gemini-3.6-flash"
    assert draft.headline.startswith("Python AI Engineer")


@pytest.mark.asyncio
async def test_gemini_falls_back_to_local_when_all_models_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = GeminiLlmProvider(
        api_key="test-key",
        model="gemini-4-hydrogen",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
    )
    called: list[str] = []

    async def always_fail(model_name: str, _prompt: str) -> TailoredCvDraft | None:
        called.append(model_name)
        raise RuntimeError("429 quota exceeded")

    monkeypatch.setattr(provider, "_call_single_model", always_fail)

    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert called == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
    assert provider.provider_name == "local"
    assert draft.language == "pl"
