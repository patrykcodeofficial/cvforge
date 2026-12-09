"""Unit & integration tests for partial JSON parsing, Gemini streaming, and SSE partial events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google import genai

from app.api import routes
from app.db.seed import get_demo_profile
from app.schemas.cv import (
    SkillGroup,
    TailoredCvDraft,
    TailoredExperienceItem,
    TailoredProjectItem,
)
from app.schemas.offer import ParsedOffer
from app.services.llm import GeminiLlmProvider, MatchedEvidence, draft_stream_context
from app.services.partial_json import build_partial_cv_preview, parse_partial_json_object


def _sample_offer(lang: str = "pl") -> ParsedOffer:
    return ParsedOffer(
        title="Junior Python AI Engineer",
        company="Veridian Labs",
        language="en" if lang == "en" else "pl",
        required_skills=["Python", "FastAPI", "PostgreSQL", "MCP"],
        raw_text="Python FastAPI PostgreSQL MCP developer",
    )


def _sample_evidence() -> MatchedEvidence:
    return MatchedEvidence(
        matched_skills=["Python", "FastAPI", "PostgreSQL", "MCP"],
        secondary_skills=["React", "TypeScript", "Tailwind CSS", "REST API", "Git"],
        missing_skills=[],
        ranked_experience_highlights={
            "exp-studio-cyfrowe": [
                "Budowa modularnych komponentów UI w React, TypeScript i Tailwind CSS dla panelu klienta SaaS.",
                "Integracja widoków z backendem przez REST API i optymalizacja renderowania list (-28% czasu ładowania).",
            ]
        },
        ranked_project_ids=["proj-jobnow"],
        ranked_project_highlights={
            "proj-jobnow": [
                "Backend w Python, FastAPI i PostgreSQL z serwerem MCP do strukturalnego dopasowywania profilu do ogłoszeń.",
                "Wersjonowanie kodu w Git oraz lekki interfejs przeglądu ofert w React i TypeScript.",
            ]
        },
    )


def _valid_draft_json() -> str:
    draft = TailoredCvDraft(
        language="pl",
        headline="Junior Python & Full-Stack Developer · Python, FastAPI, MCP",
        summary="Programista z praktycznym doświadczeniem w Python, FastAPI, PostgreSQL i serwerach MCP.",
        skills=[
            SkillGroup(name="Dopasowane do oferty", skills=["Python", "FastAPI", "PostgreSQL", "MCP"]),
            SkillGroup(name="Pozostałe", skills=["React", "TypeScript", "Tailwind CSS", "REST API", "Git"]),
        ],
        experience=[
            TailoredExperienceItem(
                id="exp-studio-cyfrowe",
                highlights=[
                    "Budowa modularnych komponentów UI w React, TypeScript i Tailwind CSS dla panelu klienta SaaS.",
                    "Integracja widoków z backendem przez REST API i optymalizacja renderowania list (-28% czasu ładowania).",
                ],
                location="Warszawa",
            )
        ],
        projects=[
            TailoredProjectItem(
                id="proj-jobnow",
                highlights=[
                    "Backend w Python, FastAPI i PostgreSQL z serwerem MCP do strukturalnego dopasowywania profilu do ogłoszeń.",
                    "Wersjonowanie kodu w Git oraz lekki interfejs przeglądu ofert w React i TypeScript.",
                ],
                description="agregator ofert IT i dopasowanie CV",
            )
        ],
        education=None,
        languages=None,
        consent=None,
    )
    return draft.model_dump_json()


def test_parse_partial_json_object_edge_cases() -> None:
    # Empty / invalid / non-object roots
    assert parse_partial_json_object("") is None
    assert parse_partial_json_object("   ") is None
    assert parse_partial_json_object("not json at all") is None
    assert parse_partial_json_object("[1, 2, 3]") is None

    # Mid-string truncation
    assert parse_partial_json_object('{"language": "pl", "headline": "Junior Front') == {
        "language": "pl",
        "headline": "Junior Front",
    }

    # Trailing backslash escape & escaped backslash
    assert parse_partial_json_object('{"headline": "Hello \\"world\\') == {
        "headline": 'Hello "world',
    }
    assert parse_partial_json_object('{"headline": "Path C:\\\\') == {
        "headline": "Path C:\\",
    }

    # Partial and complete unicode escapes
    assert parse_partial_json_object('{"summary": "Cze\\u') == {"summary": "Cze"}
    assert parse_partial_json_object('{"summary": "Cze\\u01') == {"summary": "Cze"}
    assert parse_partial_json_object('{"summary": "Cze\\u014') == {"summary": "Cze"}
    assert parse_partial_json_object('{"summary": "Cze\\u0142') == {"summary": "Czeł"}

    # Trailing commas & dangling object keys/colons
    assert parse_partial_json_object('{"headline": "Dev", ') == {"headline": "Dev"}
    assert parse_partial_json_object('{"headline": "Dev", "summ') == {"headline": "Dev"}
    assert parse_partial_json_object('{"headline": "Dev", "summary"') == {"headline": "Dev"}
    assert parse_partial_json_object('{"headline": "Dev", "summary": ') == {"headline": "Dev"}

    # Nested arrays/objects mid-stream
    assert parse_partial_json_object(
        '{"skills": [{"name": "Core", "skills": ["Python", "FastA'
    ) == {"skills": [{"name": "Core", "skills": ["Python", "FastA"]}]}
    assert parse_partial_json_object(
        '{"skills": [{"name": "Core", "skills": ["Python", '
    ) == {"skills": [{"name": "Core", "skills": ["Python"]}]}

    # Incomplete vs complete primitive tokens
    assert parse_partial_json_object('{"headline": "Dev", "consent": nu') == {"headline": "Dev"}
    assert parse_partial_json_object('{"headline": "Dev", "flag": tr') == {"headline": "Dev"}
    assert parse_partial_json_object('{"headline": "Dev", "n": 12.') == {"headline": "Dev"}
    assert parse_partial_json_object('{"headline": "Dev", "consent": null') == {
        "headline": "Dev",
        "consent": None,
    }

    # Markdown code fence tolerance
    assert parse_partial_json_object('```json\n{"headline": "Python Dev') == {
        "headline": "Python Dev",
    }


def test_parse_partial_json_object_every_character_prefix_fuzz() -> None:
    """Every single byte prefix of a full TailoredCvDraft JSON must parse cleanly without raising."""
    full_json = _valid_draft_json()
    for i in range(1, len(full_json) + 1):
        prefix = full_json[:i]
        res = parse_partial_json_object(prefix)
        assert isinstance(res, dict), f"Failed on prefix index {i}: {prefix[-30:]!r}"

    final = parse_partial_json_object(full_json)
    assert final == json.loads(full_json)


def test_build_partial_cv_preview_merges_canonical_profile_and_detects_active_field() -> None:
    profile = get_demo_profile()
    offer_pl = _sample_offer("pl")

    # Stage 1: headline streaming
    cv1, active1 = build_partial_cv_preview(
        {"language": "pl", "headline": "Junior Python Dev"},
        profile,
        offer_pl,
    )
    assert active1 == "headline"
    assert cv1["basics"]["name"] == profile.name
    assert cv1["basics"]["email"] == profile.email
    assert cv1["headline"] == "Junior Python Dev"
    assert cv1["experience"] == []
    assert cv1["education"] == []

    # Stage 2: summary streaming
    cv2, active2 = build_partial_cv_preview(
        {"language": "pl", "headline": "Junior Python Dev", "summary": "Programista Python"},
        profile,
        offer_pl,
    )
    assert active2 == "summary"
    assert cv2["summary"] == "Programista Python"

    # Stage 3: skills streaming (canonical spelling preserved + live partial skill kept)
    cv3, active3 = build_partial_cv_preview(
        {
            "language": "pl",
            "headline": "Junior Python Dev",
            "summary": "Programista Python",
            "skills": [{"name": "Dopasowane", "skills": ["python", "FastA"]}],
        },
        profile,
        offer_pl,
    )
    assert active3 == "skills"
    assert cv3["skills"] == [{"name": "Dopasowane", "skills": ["Python", "FastA"]}]

    # Stage 4: experience streaming (skips partial unknown ID, attaches canonical company/role/dates once matched)
    cv4_partial_id, active4_id = build_partial_cv_preview(
        {
            "language": "pl",
            "headline": "Dev",
            "summary": "Sum",
            "skills": [],
            "experience": [{"id": "exp-stu"}],
        },
        profile,
        offer_pl,
    )
    assert active4_id == "experience"
    assert cv4_partial_id["experience"] == []

    cv4, active4 = build_partial_cv_preview(
        {
            "language": "pl",
            "headline": "Dev",
            "summary": "Sum",
            "skills": [],
            "experience": [{"id": "exp-studio-cyfrowe", "highlights": ["Budowa komponentów UI"]}],
        },
        profile,
        offer_pl,
    )
    assert active4 == "experience"
    assert len(cv4["experience"]) == 1
    assert cv4["experience"][0]["company"] == "Studio Cyfrowe"
    assert cv4["experience"][0]["role"] == "Frontend Developer Intern"
    assert cv4["experience"][0]["dates_display"] == "06.2025 – 09.2025"
    assert cv4["experience"][0]["highlights"] == ["Budowa komponentów UI"]

    # Stage 5: projects + EN education/languages + consent
    offer_en = _sample_offer("en")
    cv5, active5 = build_partial_cv_preview(
        {
            "language": "en",
            "headline": "Python Engineer",
            "summary": "Developer",
            "skills": [{"name": "Core", "skills": ["Python"]}],
            "experience": [{"id": "exp-studio-cyfrowe", "highlights": ["Built UI"]}],
            "projects": [{"id": "proj-jobnow", "highlights": ["Built MCP server"]}],
            "education": None,
            "languages": None,
            "consent": "I hereby give consent",
        },
        profile,
        offer_en,
    )
    assert active5 == "consent"
    assert cv5["projects"][0]["name"] == "JobNow"
    assert cv5["projects"][0]["url"] == "https://github.com/patryk-kowalski/jobnow"
    assert cv5["education"][0]["institution"] == "Warsaw University of Technology"
    assert cv5["languages"][0]["name"] == "Polish"
    assert cv5["consent"] == "I hereby give consent"

    # Stage 6: consent is None -> active field stays on projects
    _, active6 = build_partial_cv_preview(
        {
            "language": "en",
            "headline": "Python Engineer",
            "summary": "Developer",
            "projects": [{"id": "proj-jobnow", "highlights": ["Built MCP server"]}],
            "education": None,
            "languages": None,
            "consent": None,
        },
        profile,
        offer_en,
    )
    assert active6 == "projects"


def _make_fake_genai_client(
    chunks_by_model: dict[str, list[str | None | Exception]],
    called_models: list[str],
):
    """Build a fake `google.genai.Client` class supporting `aio.models.generate_content_stream`."""

    class _FakeAsyncModels:
        async def generate_content_stream(
            self, *, model: str, contents: Any, config: Any = None
        ) -> AsyncIterator[Any]:
            called_models.append(model)
            seq = list(chunks_by_model.get(model, []))

            async def _gen() -> AsyncIterator[Any]:
                for item in seq:
                    await asyncio.sleep(0)
                    if isinstance(item, Exception):
                        raise item
                    yield SimpleNamespace(text=item)

            return _gen()

    class _FakeAio:
        def __init__(self) -> None:
            self.models = _FakeAsyncModels()

        async def aclose(self) -> None:
            return None

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.aio = _FakeAio()

    return _FakeClient


@pytest.mark.asyncio
async def test_gemini_streaming_emits_partials_and_falls_back_mid_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_json = _valid_draft_json()
    # Split full JSON into 6 realistic chunks
    step = max(1, len(full_json) // 6)
    good_chunks: list[str | None | Exception] = [
        None,  # simulate empty / thought-only chunk safely ignored
        *[full_json[i : i + step] for i in range(0, len(full_json), step)],
    ]
    failing_chunks: list[str | None | Exception] = [
        full_json[:80],
        RuntimeError("503 stream reset mid-response"),
    ]

    called_models: list[str] = []
    fake_client_cls = _make_fake_genai_client(
        {
            "gemini-4-hydrogen": failing_chunks,
            "gemini-3.8-flash": good_chunks,
        },
        called_models,
    )
    monkeypatch.setattr(genai, "Client", fake_client_cls)

    provider = GeminiLlmProvider(
        api_key="test-key",
        model="gemini-4-hydrogen",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        timeout_seconds=10.0,
    )

    received: list[dict[str, Any]] = []

    async def on_partial(event: dict[str, Any]) -> None:
        received.append(event)

    with draft_stream_context(on_partial):
        draft = await provider.draft_cv(
            profile=get_demo_profile(),
            offer=_sample_offer("pl"),
            evidence=_sample_evidence(),
            feedback=[],
            attempt=1,
        )

    assert called_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert provider.provider_name == "gemini:gemini-3.8-flash"
    assert draft.headline.startswith("Junior Python & Full-Stack Developer")
    # Both initial failing model chunk and multiple fallback model chunks were emitted
    second_model_events = [e for e in received if e["model"] == "gemini-3.8-flash"]
    assert len(second_model_events) >= 3
    assert second_model_events[-1]["partial"]["headline"] == draft.headline


@pytest.mark.asyncio
async def test_sse_endpoint_streams_real_partial_frames_before_complete(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full_json = _valid_draft_json()
    chunk_size = max(1, len(full_json) // 7)
    chunks: list[str | None | Exception] = [
        full_json[i : i + chunk_size] for i in range(0, len(full_json), chunk_size)
    ]

    called_models: list[str] = []
    fake_client_cls = _make_fake_genai_client({"gemini-4-hydrogen": chunks}, called_models)
    monkeypatch.setattr(genai, "Client", fake_client_cls)

    streaming_provider = GeminiLlmProvider(
        api_key="test-key",
        model="gemini-4-hydrogen",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        timeout_seconds=10.0,
    )
    monkeypatch.setattr(routes, "get_llm_provider", lambda _settings=None: streaming_provider)

    profile = get_demo_profile()
    resp = await client.post(
        "/api/cv/generate/stream",
        json={
            "profile": profile.model_dump(),
            "offer_text": "Junior Python AI Engineer — Python, FastAPI, PostgreSQL, MCP.",
            "language": "pl",
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")

    events: list[tuple[str, dict[str, Any]]] = []
    for raw_frame in resp.text.split("\n\n"):
        frame = raw_frame.strip()
        if not frame or frame.startswith(":"):
            continue
        ev_type = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_type, json.loads("\n".join(data_lines))))

    event_types = [t for t, _ in events]
    assert "partial" in event_types
    assert "complete" in event_types

    partial_indices = [idx for idx, t in enumerate(event_types) if t == "partial"]
    complete_idx = event_types.index("complete")
    assert len(partial_indices) >= 3
    assert all(p_idx < complete_idx for p_idx in partial_indices)

    partial_payloads = [events[idx][1] for idx in partial_indices]
    assert all(p["cv"]["basics"]["name"] == profile.name for p in partial_payloads)
    assert all(p["model"] == "gemini-4-hydrogen" for p in partial_payloads)
    active_fields = [p["activeField"] for p in partial_payloads]
    assert "headline" in active_fields or "summary" in active_fields
    assert any(p["cv"]["experience"] and p["cv"]["experience"][0]["company"] == "Studio Cyfrowe" for p in partial_payloads)

    complete_payload = events[complete_idx][1]
    assert complete_payload["verified"] is True
    assert complete_payload["fitsOnePage"] is True
    assert complete_payload["provider"] == "gemini:gemini-4-hydrogen"
    assert complete_payload["runId"]
    assert complete_payload["cv"]["headline"].startswith("Junior Python & Full-Stack Developer")


def test_index_html_all_els_references_and_dom_ids_exist() -> None:
    """Guard against undefined els.<key> runtime errors like missing cvSummaryBlock."""
    import re
    from pathlib import Path

    html_path = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    html = html_path.read_text(encoding="utf-8")
    script_match = re.search(r"<script>([\s\S]*?)</script>", html)
    assert script_match is not None
    js = script_match.group(1)

    els_match = re.search(r"const els = \{([\s\S]*?)\};", js)
    assert els_match is not None

    defined_keys = set(re.findall(r"^\s*([A-Za-z0-9_]+)\s*:", els_match.group(1), flags=re.M))
    used_keys = set(re.findall(r"\bels\.([A-Za-z0-9_]+)", js))
    missing_keys = sorted(used_keys - defined_keys)
    assert missing_keys == [], f"Undefined els.* references: {missing_keys}"

    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    js_dom_ids = set(re.findall(r"getElementById\('([^']+)'\)", js))
    missing_dom_ids = sorted(js_dom_ids - html_ids)
    assert missing_dom_ids == [], f"Missing HTML IDs referenced in JS: {missing_dom_ids}"
