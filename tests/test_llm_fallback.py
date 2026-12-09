"""Unit & integration tests for NVIDIA NIM / OpenAI-compatible & Gemini providers and explicit 429 handling."""

from __future__ import annotations

import json

import httpx
import pytest

from app.api import routes
from app.config import Settings
from app.db.seed import get_demo_profile
from app.schemas.cv import SkillGroup, TailoredCvDraft, TailoredExperienceItem, TailoredProjectItem
from app.schemas.offer import ParsedOffer
from app.services.llm import (
    GeminiLlmProvider,
    LlmRateLimitError,
    LlmUnavailableError,
    MatchedEvidence,
    OpenAICompatibleLlmProvider,
    _extract_json_object,
    get_llm_provider,
)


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
        ranked_experience_highlights={"exp-studio-cyfrowe": ["Budowałem komponenty UI w React."]},
        ranked_project_ids=["proj-jobnow"],
        ranked_project_highlights={"proj-jobnow": ["Zaprojektowałem backend w Python i FastAPI z serwerem MCP."]},
    )


def _valid_draft() -> TailoredCvDraft:
    return TailoredCvDraft(
        language="pl",
        headline="Python AI Engineer · Python, FastAPI, MCP",
        summary="Tworzę aplikacje backendowe w Python, FastAPI i MCP.",
        skills=[SkillGroup(name="Dopasowane do oferty", skills=["Python", "FastAPI", "MCP"])],
        experience=[TailoredExperienceItem(id="exp-studio-cyfrowe", highlights=["Budowałem komponenty UI w React."])],
        projects=[
            TailoredProjectItem(
                id="proj-jobnow",
                highlights=["Zaprojektowałem backend w Python i FastAPI z serwerem MCP."],
            )
        ],
    )


def test_default_provider_chains() -> None:
    cfg_gem = Settings(llm_provider="gemini", gemini_api_key="test-key")
    assert cfg_gem.gemini_model_chain == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
    gem_provider = get_llm_provider(cfg_gem)
    assert isinstance(gem_provider, GeminiLlmProvider)
    assert gem_provider.models == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]

    cfg_nv = Settings(llm_provider="nvidia", nvidia_api_key="nvapi-test")
    nv_provider = get_llm_provider(cfg_nv)
    assert isinstance(nv_provider, OpenAICompatibleLlmProvider)
    assert nv_provider.models == [
        "mistralai/mistral-large-4-1t-a52b",
        "nvidia/nemotron-3.5-super-v1-120b-a12b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    ]
    assert cfg_nv.active_llm_models == nv_provider.models

    cfg_cb = Settings(llm_provider="cerebras", cerebras_api_key="cb-test")
    cb_provider = get_llm_provider(cfg_cb)
    assert isinstance(cb_provider, OpenAICompatibleLlmProvider)
    assert cb_provider.models[0] == "gpt-oss-120b"

    cfg_gq = Settings(llm_provider="groq", groq_api_key="gsk-test")
    gq_provider = get_llm_provider(cfg_gq)
    assert isinstance(gq_provider, OpenAICompatibleLlmProvider)
    assert gq_provider.models[0] == "openai/gpt-oss-120b"


def test_extract_json_object_strips_think_and_fences() -> None:
    raw = '<think>Analyzing offer carefully... {ignored}</think>\n```json\n{"language": "pl", "headline": "Dev"}\n```'
    extracted = _extract_json_object(raw)
    assert json.loads(extracted) == {"language": "pl", "headline": "Dev"}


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
        if model_name in ("gemini-4-hydrogen", "gemini-3.8-flash"):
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
async def test_gemini_raises_rate_limit_instead_of_silent_local_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

    with pytest.raises(LlmRateLimitError):
        await provider.draft_cv(
            profile=get_demo_profile(),
            offer=_sample_offer(),
            evidence=_sample_evidence(),
            feedback=[],
            attempt=1,
        )
    assert called == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]


@pytest.mark.asyncio
async def test_openai_compat_provider_fallback_and_strict_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = OpenAICompatibleLlmProvider(
        provider_label="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-test",
        model="mistralai/mistral-large-4-1t-a52b",
        fallback_models=("nvidia/nemotron-3.5-super-v1-120b-a12b",),
    )
    called: list[str] = []

    async def fake_call(model_name: str, _prompt: str) -> TailoredCvDraft | None:
        called.append(model_name)
        if model_name == "mistralai/mistral-large-4-1t-a52b":
            raise LlmRateLimitError("429", retry_after=15, provider="nvidia")
        return _valid_draft()

    monkeypatch.setattr(provider, "_call_single_model", fake_call)
    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert called == ["mistralai/mistral-large-4-1t-a52b", "nvidia/nemotron-3.5-super-v1-120b-a12b"]
    assert provider.provider_name == "nvidia:nvidia/nemotron-3.5-super-v1-120b-a12b"
    assert draft.language == "pl"

    # Non-rate-limit failures across all models raise LlmUnavailableError
    provider2 = OpenAICompatibleLlmProvider(
        provider_label="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-test",
        model="mistralai/mistral-large-4-1t-a52b",
    )

    async def always_500(_model_name: str, _prompt: str) -> TailoredCvDraft | None:
        raise RuntimeError("502 Bad Gateway")

    monkeypatch.setattr(provider2, "_call_single_model", always_500)
    with pytest.raises(LlmUnavailableError):
        await provider2.draft_cv(
            profile=get_demo_profile(),
            offer=_sample_offer(),
            evidence=_sample_evidence(),
            feedback=[],
            attempt=1,
        )


@pytest.mark.asyncio
async def test_api_surfaces_429_and_sse_rate_limit_error(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _RateLimitedLlm:
        @property
        def provider_name(self) -> str:
            return "nvidia:mistralai/mistral-large-4-1t-a52b"

        async def draft_cv(self, *_args, **_kwargs) -> TailoredCvDraft:
            raise LlmRateLimitError(
                "Limit zapytań AI (nvidia) został chwilowo wyczerpany.",
                retry_after=30,
                provider="nvidia",
            )

    monkeypatch.setattr(routes, "get_llm_provider", lambda _settings=None: _RateLimitedLlm())
    demo = (await client.get("/api/profile/demo")).json()

    sync_res = await client.post(
        "/api/cv/generate",
        json={"profile": demo, "offer_text": "Python FastAPI developer", "language": "pl"},
    )
    assert sync_res.status_code == 429
    assert sync_res.headers.get("retry-after") == "30"
    assert "Limit zapytań AI" in sync_res.json()["detail"]

    sse_res = await client.post(
        "/api/cv/generate/stream",
        json={"profile": demo, "offer_text": "Python FastAPI developer", "language": "pl"},
    )
    assert sse_res.status_code == 200
    assert "event: error" in sse_res.text
    assert '"code": "rate_limit"' in sse_res.text
    assert "event: complete" not in sse_res.text
