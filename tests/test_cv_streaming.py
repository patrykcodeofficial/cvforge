"""Tests for SSE workflow step events and frontend Studio waiting/typewriter DOM integrity."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest


@pytest.mark.asyncio
async def test_sse_generate_stream_emits_steps_and_verified_complete(
    client: httpx.AsyncClient,
) -> None:
    demo = (await client.get("/api/profile/demo")).json()
    resp = await client.post(
        "/api/cv/generate/stream",
        json={
            "profile": demo,
            "offer_text": "Junior Python Developer — FastAPI, PostgreSQL, Docker, Git.",
            "language": "pl",
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events: list[tuple[str, dict[str, object]]] = []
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

    step_nodes = [payload["node"] for ev, payload in events if ev == "step"]
    assert step_nodes[:4] == ["parse_offer", "match_evidence", "draft_cv", "verify_and_fit"]
    assert not any(ev == "partial" for ev, _ in events)

    complete_events = [payload for ev, payload in events if ev == "complete"]
    assert len(complete_events) == 1
    complete = complete_events[0]
    assert complete["verified"] is True
    assert complete["fitsOnePage"] is True
    assert complete["runId"]


def test_index_html_all_els_references_and_dom_ids_exist() -> None:
    """Guard against undefined els.<key> runtime errors and missing DOM IDs."""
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

    html_ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(html_ids) == len(set(html_ids)), "Duplicate HTML IDs found in index.html"

    html_id_set = set(html_ids)
    js_dom_ids = set(re.findall(r"getElementById\('([^']+)'\)", js))
    missing_dom_ids = sorted(js_dom_ids - html_id_set)
    assert missing_dom_ids == [], f"Missing HTML IDs referenced in JS: {missing_dom_ids}"

    # Verify waiting animation & post-generation typewriter reveal markers
    assert "cvf-sheet-sheen" in html
    assert "startGenWaitAnimation" in js
    assert "startCvTypewriterReveal" in js
