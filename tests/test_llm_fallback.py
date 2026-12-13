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
    clear_llm_cooldowns,
    get_llm_provider,
)


@pytest.fixture(autouse=True)
def _reset_llm_cooldowns() -> None:
    clear_llm_cooldowns()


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
        ranked_experience_highlights={"qasttor": ["Budowałem serwery MCP łączące aplikację z modelami AI."]},
        ranked_project_ids=["jobnow"],
        ranked_project_highlights={"jobnow": ["Lokalna baza ok. 15 tys. ofert synchronizowana automatycznie w tle (SQLite)."]},
    )


def _valid_draft() -> TailoredCvDraft:
    return TailoredCvDraft(
        language="pl",
        headline="Python AI Engineer · Python, FastAPI, MCP",
        summary="Tworzę aplikacje backendowe w Python, FastAPI i MCP.",
        skills=[SkillGroup(name="Backend", skills=["Python", "FastAPI", "MCP"])],
        experience=[TailoredExperienceItem(id="qasttor", highlights=["Budowałem serwery MCP łączące aplikację z modelami AI."])],
        projects=[
            TailoredProjectItem(
                id="jobnow",
                highlights=["Lokalna baza ok. 15 tys. ofert synchronizowana automatycznie w tle (SQLite)."],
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
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "minimaxai/minimax-m3.1-flash",
        "nvidia/nemotron-3-ultra-550b-a55b",
    ]
    assert nv_provider.reasoning_effort == "high"
    assert nv_provider.max_tokens == 8192
    assert cfg_nv.active_llm_models == nv_provider.models

    cfg_cb = Settings(llm_provider="cerebras", cerebras_api_key="cb-test")
    cb_provider = get_llm_provider(cfg_cb)
    assert isinstance(cb_provider, OpenAICompatibleLlmProvider)
    assert cb_provider.models[0] == "gpt-oss-120b"

    cfg_gq = Settings(llm_provider="groq", groq_api_key="gsk-test")
    gq_provider = get_llm_provider(cfg_gq)
    assert isinstance(gq_provider, OpenAICompatibleLlmProvider)
    assert gq_provider.models == [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
    assert gq_provider.max_tokens == 5500
    assert gq_provider.reasoning_effort == "high"


def test_extract_json_object_strips_think_and_fences() -> None:
    raw = '<think>Analyzing offer carefully... {ignored}</think>\n```json\n{"language": "pl", "headline": "Dev"}\n```'
    extracted = _extract_json_object(raw)
    assert json.loads(extracted) == {"language": "pl", "headline": "Dev"}

    # Half-open prefilled </think> tag and prose with stray braces before valid JSON
    half_open = 'Let me plan {step 1}\n</think>\nSure {not json} here is the JSON:\n{"language": "en", "headline": "Eng"}'
    assert json.loads(_extract_json_object(half_open)) == {"language": "en", "headline": "Eng"}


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


def test_gemini_response_schema_requires_highlights_projects_and_message() -> None:
    from app.services.llm import _GeminiCvDraft

    schema = _GeminiCvDraft.model_json_schema()
    required_top = set(schema.get("required") or [])
    assert {"language", "headline", "summary", "skills", "experience", "projects", "application_message"} <= required_top

    defs = schema.get("$defs") or {}
    assert {"id", "highlights"} <= set(defs["_GeminiExperienceItem"].get("required") or [])
    assert {"id", "highlights"} <= set(defs["_GeminiProjectItem"].get("required") or [])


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


@pytest.mark.asyncio
async def test_openai_compat_sends_high_reasoning_and_retries_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_payloads: list[dict] = []
    valid_json = _valid_draft().model_dump_json()

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, *, headers: dict, json: dict) -> httpx.Response:
            sent_payloads.append(dict(json))
            req = httpx.Request("POST", url)
            if len(sent_payloads) == 1:
                return httpx.Response(
                    400,
                    request=req,
                    text='{"error": {"message": "Unsupported parameter: reasoning_effort"}}',
                )
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "reasoning_content": "Thinking step by step...",
                                "content": valid_json,
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 312},
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    provider = OpenAICompatibleLlmProvider(
        provider_label="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-test",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        reasoning_effort="high",
        max_tokens=8192,
    )
    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert draft.language == "pl"
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["reasoning_effort"] == "high"
    assert sent_payloads[0]["max_tokens"] == 8192
    assert "reasoning_effort" not in sent_payloads[1]
    assert provider.last_reasoning_chars == len("Thinking step by step...")
    assert provider.last_usage.get("completion_tokens") == 312


@pytest.mark.asyncio
async def test_openai_compat_reports_reasoning_truncation_when_content_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _EmptyContentClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> _EmptyContentClient:
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, *, headers: dict, json: dict) -> httpx.Response:
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "reasoning_content": "x" * 1500,
                                "content": None,
                            },
                        }
                    ],
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _EmptyContentClient)

    provider = OpenAICompatibleLlmProvider(
        provider_label="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-test",
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        reasoning_effort="high",
        max_tokens=8192,
    )
    with pytest.raises(LlmUnavailableError, match="finish_reason=length"):
        await provider.draft_cv(
            profile=get_demo_profile(),
            offer=_sample_offer(),
            evidence=_sample_evidence(),
            feedback=[],
            attempt=1,
        )


@pytest.mark.asyncio
async def test_groq_uses_max_completion_tokens_and_retries_413(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_payloads: list[dict] = []
    valid_json = _valid_draft().model_dump_json()

    class _GroqClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> _GroqClient:
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, *, headers: dict, json: dict) -> httpx.Response:
            sent_payloads.append(dict(json))
            req = httpx.Request("POST", url)
            if len(sent_payloads) == 1:
                return httpx.Response(
                    413,
                    request=req,
                    text='{"error": {"message": "Request too large for model openai/gpt-oss-120b on TPM: Limit 8000"}}',
                )
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "reasoning": "Checking skills and rewriting in 1st person...",
                                "content": valid_json,
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 520},
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _GroqClient)

    cfg = Settings(llm_provider="groq", groq_api_key="gsk-test")
    provider = get_llm_provider(cfg)
    assert isinstance(provider, OpenAICompatibleLlmProvider)
    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert draft.language == "pl"
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["max_completion_tokens"] == 5500
    assert "max_tokens" not in sent_payloads[0]
    assert sent_payloads[0]["reasoning_effort"] == "high"
    assert "reasoning_format" not in sent_payloads[0]  # skipped proactively on gpt-oss models
    assert sent_payloads[1]["max_completion_tokens"] == 5400
    assert provider.last_effective_reasoning_effort == "high"
    assert provider.last_reasoning_chars > 0


@pytest.mark.asyncio
async def test_groq_strips_unsupported_reasoning_format_without_dropping_high_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_payloads: list[dict] = []
    valid_json = _valid_draft().model_dump_json()

    class _GroqFormatRetryClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> _GroqFormatRetryClient:
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, *, headers: dict, json: dict) -> httpx.Response:
            sent_payloads.append(dict(json))
            req = httpx.Request("POST", url)
            if len(sent_payloads) == 1:
                return httpx.Response(
                    400,
                    request=req,
                    text='{"error": {"message": "reasoning_format is not supported for qwen/qwen3.8-27b"}}',
                )
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "reasoning": "Deep high-effort check...",
                                "content": valid_json,
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 710},
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _GroqFormatRetryClient)

    cfg = Settings(llm_provider="groq", groq_api_key="gsk-test", groq_model="qwen/qwen3.8-27b")
    provider = get_llm_provider(cfg)
    assert isinstance(provider, OpenAICompatibleLlmProvider)
    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert draft.language == "pl"
    assert len(sent_payloads) == 2
    assert "reasoning_format" in sent_payloads[0]
    assert "reasoning_format" not in sent_payloads[1]
    assert sent_payloads[1]["reasoning_effort"] == "high"
    assert provider.last_effective_reasoning_effort == "high"


@pytest.mark.asyncio
async def test_openai_compat_max_tokens_swap_does_not_ping_pong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_payloads: list[dict] = []
    valid_json = _valid_draft().model_dump_json()

    class _TokenSwapClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> _TokenSwapClient:
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, url: str, *, headers: dict, json: dict) -> httpx.Response:
            sent_payloads.append(dict(json))
            req = httpx.Request("POST", url)
            if "max_tokens" in json:
                return httpx.Response(
                    400,
                    request=req,
                    text='{"error": {"message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."}}',
                )
            return httpx.Response(
                200,
                request=req,
                json={"choices": [{"finish_reason": "stop", "message": {"content": valid_json}}]},
            )

    monkeypatch.setattr(httpx, "AsyncClient", _TokenSwapClient)
    provider = OpenAICompatibleLlmProvider(
        provider_label="openai_compat",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="reasoning-model",
        use_max_completion_tokens=False,
    )
    draft = await provider.draft_cv(
        profile=get_demo_profile(),
        offer=_sample_offer(),
        evidence=_sample_evidence(),
        feedback=[],
        attempt=1,
    )
    assert draft.language == "pl"
    assert len(sent_payloads) == 2
    assert "max_tokens" in sent_payloads[0]
    assert "max_completion_tokens" in sent_payloads[1]
    assert "max_tokens" not in sent_payloads[1]


@pytest.mark.asyncio
async def test_shared_cooldown_persists_across_provider_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[str] = []

    async def fake_call_1(model_name: str, _prompt: str) -> TailoredCvDraft | None:
        called.append(f"p1:{model_name}")
        if model_name == "openai/gpt-oss-120b":
            raise LlmRateLimitError("429", retry_after=20, provider="groq")
        return _valid_draft()

    async def fake_call_2(model_name: str, _prompt: str) -> TailoredCvDraft | None:
        called.append(f"p2:{model_name}")
        return _valid_draft()

    cfg = Settings(llm_provider="groq", groq_api_key="gsk-test")
    p1 = get_llm_provider(cfg)
    p2 = get_llm_provider(cfg)
    monkeypatch.setattr(p1, "_call_single_model", fake_call_1)
    monkeypatch.setattr(p2, "_call_single_model", fake_call_2)

    await p1.draft_cv(get_demo_profile(), _sample_offer(), _sample_evidence(), [], 1)
    await p2.draft_cv(get_demo_profile(), _sample_offer(), _sample_evidence(), [], 1)

    assert called == [
        "p1:openai/gpt-oss-120b",
        "p1:qwen/qwen3.8-27b",
        "p2:qwen/qwen3.8-27b",
    ]
