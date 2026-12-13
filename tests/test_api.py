"""End-to-end FastAPI tests covering health, demo profile, PDF upload, matching, sync & SSE CV generation."""

from __future__ import annotations

import json

from httpx import AsyncClient


def _build_minimal_valid_pdf(lines: list[str]) -> bytes:
    """Generate a real valid PDF 1.4 binary with extractable text lines for pypdf."""

    def _pdf_escape(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    stream_cmds = ["BT", "/F1 11 Tf", "50 760 Td", "15 TL"]
    for idx, line in enumerate(lines):
        escaped = _pdf_escape(line)
        stream_cmds.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
    stream_cmds.append("ET")
    content_bytes = "\n".join(stream_cmds).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(b"".join(xref_lines))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    body.extend(trailer)
    return bytes(body)


async def test_health_and_ui_index(client: AsyncClient) -> None:
    health = await client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["database"] == "sqlite"
    assert body["offers_count"] == 16
    assert body["llm_provider"] == "local"

    index = await client.get("/")
    assert index.status_code == 200
    assert "text/html" in index.headers["content-type"]
    assert "Dopasuj CV do oferty pracy" in index.text
    assert "/api/cv/generate/stream" in index.text


async def test_demo_profile_endpoint(client: AsyncClient) -> None:
    resp = await client.get("/api/profile/demo")
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Patryk Mikołajczak"
    assert data["email"] == "patrykcodegh@gmail.com"
    assert data["phone"] is None
    assert data["location"] == "Biała Podlaska"
    assert data["location_en"] == "Biała Podlaska, Poland"
    assert "React" in data["skills"]
    assert "Python" in data["skills"]
    assert "PostgreSQL" in data["skills"]
    assert "MCP" in data["skills"]
    assert "LangChain" in data["skills"]
    assert "LangGraph" in data["skills"]
    assert "Xano" not in data["skills"]
    assert data["experience"][0]["company"] == "Qasttor"
    assert data["experience"][0]["role"] == "Full-Stack Low-Code Developer (React + Xano)"
    assert data["experience"][0]["location_en"] == "Remote"
    assert data["projects"][0]["name"] == "JobNow"
    assert len(data["projects"][0]["highlights"]) == 3
    assert data["education"][0]["degree_en"] == "Bachelor's studies (canceled, 5 semesters)"


async def test_offer_matching_seniority_multi_select_filter(client: AsyncClient) -> None:
    jm_resp = await client.post(
        "/api/offers/match",
        json={
            "skills": ["React", "TypeScript", "Python", "FastAPI", "MCP"],
            "role": "Fullstack Developer",
            "seniorities": ["junior", "mid"],
            "limit": 20,
        },
    )
    assert jm_resp.status_code == 200
    jm = jm_resp.json()
    assert len(jm["matches"]) > 0
    assert all(m["offer"]["seniority"] in ("junior", "mid") for m in jm["matches"])

    sen_resp = await client.post(
        "/api/offers/match",
        json={
            "skills": ["React", "TypeScript", "Python", "FastAPI", "MCP"],
            "role": "Fullstack Developer",
            "seniorities": ["senior"],
            "limit": 20,
        },
    )
    assert sen_resp.status_code == 200
    sen = sen_resp.json()
    assert len(sen["matches"]) > 0
    assert all(m["offer"]["seniority"] == "senior" for m in sen["matches"])
    assert jm["total_offers"] + sen["total_offers"] == 16


async def test_parse_real_uploaded_pdf_via_pypdf(client: AsyncClient) -> None:
    pdf_bytes = _build_minimal_valid_pdf(
        [
            "Jan Nowak",
            "Junior Python Backend Developer",
            "Warsaw | jan.nowak@example.com | github.com/jan-nowak",
            "Skills",
            "Python, FastAPI, PostgreSQL, Docker, Pytest, Git",
            "Experience",
            "Python Intern - Acme Tech, Warsaw (01.2025 - 06.2025)",
            "- Built FastAPI REST endpoints backed by PostgreSQL and Docker.",
            "Projects",
            "TaskFlow - async job queue (github.com/jan-nowak/taskflow)",
            "- Implemented worker pool in Python with Pytest unit tests.",
            "Education",
            "Warsaw University of Technology - B.Eng., Computer Science (10.2022 - 06.2026)",
            "Languages",
            "Polish (native), English (C1)",
        ]
    )

    resp = await client.post(
        "/api/profile/parse-pdf",
        files={"file": ("Jan_Nowak_CV.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    profile = resp.json()
    assert profile["name"] == "Jan Nowak"
    assert profile["email"] == "jan.nowak@example.com"
    assert "Python" in profile["skills"]
    assert "FastAPI" in profile["skills"]
    assert "PostgreSQL" in profile["skills"]
    assert "Docker" in profile["skills"]
    assert len(profile["experience"]) >= 1
    assert len(profile["projects"]) >= 1

    # Invalid file must return HTTP 400 cleanly
    bad = await client.post(
        "/api/profile/parse-pdf",
        files={"file": ("not_a_pdf.pdf", b"plain text bytes", "application/pdf")},
    )
    assert bad.status_code == 400


async def test_hybrid_offer_matching_with_aliases(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/offers/match",
        json={
            "skills": ["React.js", "ts", "Python", "FastAPI", "postgres", "Docker"],
            "role": "Full-Stack Developer",
            "limit": 6,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_offers"] == 16
    assert data["offset"] == 0
    assert data["limit"] == 6
    assert data["max_results"] == 50
    assert data["has_more"] is True
    assert len(data["matches"]) == 6
    top = data["matches"][0]
    assert top["offer"]["slug"] == "klara-health-fullstack-react-python"
    assert top["match_pct"] == 100
    assert set(top["matched_skills"]) == {"React", "TypeScript", "Python", "FastAPI", "PostgreSQL", "Docker"}
    assert top["missing_skills"] == []


async def test_offer_matching_pagination_offset_and_has_more(client: AsyncClient) -> None:
    payload = {
        "skills": ["React", "TypeScript", "Python", "FastAPI", "PostgreSQL"],
        "role": "Junior Full-Stack Developer",
        "limit": 10,
        "offset": 0,
    }
    page1 = (await client.post("/api/offers/match", json=payload)).json()
    assert page1["total_offers"] == 16
    assert page1["offset"] == 0
    assert page1["limit"] == 10
    assert page1["max_results"] == 50
    assert page1["has_more"] is True
    assert len(page1["matches"]) == 10

    page2 = (
        await client.post("/api/offers/match", json={**payload, "offset": 10})
    ).json()
    assert page2["total_offers"] == 16
    assert page2["offset"] == 10
    assert page2["has_more"] is False
    assert len(page2["matches"]) == 6

    ids1 = {m["offer"]["id"] for m in page1["matches"]}
    ids2 = {m["offer"]["id"] for m in page2["matches"]}
    assert ids1.isdisjoint(ids2)
    pcts = [m["match_pct"] for m in page1["matches"] + page2["matches"]]
    assert pcts == sorted(pcts, reverse=True)


async def test_sync_cv_generation_and_html_and_pdf_endpoints(client: AsyncClient) -> None:
    demo = (await client.get("/api/profile/demo")).json()
    matches = (
        await client.post(
            "/api/offers/match",
            json={"skills": demo["skills"], "role": demo["role"], "limit": 3},
        )
    ).json()
    first_offer_id = matches["matches"][0]["offer"]["id"]

    gen_resp = await client.post(
        "/api/cv/generate",
        json={
            "profile": demo,
            "offer_id": first_offer_id,
            "language": "auto",
        },
    )
    assert gen_resp.status_code == 200
    gen = gen_resp.json()
    assert gen["verified"] is True
    assert gen["fits_one_page"] is True
    assert gen["attempts"] >= 1
    assert gen["validation_errors"] == []
    assert "@page { size: A4; margin: 15mm; }" in gen["html"]
    assert "Patryk Mikołajczak" in gen["html"]
    assert gen["cv"]["application_message"]
    assert gen["cv"]["application_message"] not in gen["html"]  # recruiter message stays off the A4 CV sheet

    run_id = gen["run_id"]
    html_resp = await client.get(f"/api/cv/{run_id}/html")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    assert "<!DOCTYPE html>" in html_resp.text

    pdf_resp = await client.get(f"/api/cv/{run_id}/pdf")
    # 200 when WeasyPrint + GTK is installed (Docker/Linux), 501 clean fallback on bare Windows
    assert pdf_resp.status_code in (200, 501)
    if pdf_resp.status_code == 200:
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF")
        assert "_A4.pdf" not in pdf_resp.headers.get("content-disposition", "")
    else:
        assert pdf_resp.json()["fallback"] == "window.print"


async def test_sse_stream_cv_generation_emits_all_4_nodes_and_complete(client: AsyncClient) -> None:
    demo = (await client.get("/api/profile/demo")).json()

    resp = await client.post(
        "/api/cv/generate/stream",
        json={
            "profile": demo,
            "offer_text": (
                "Junior Python AI Engineer (MCP) — Veridian Labs (Remote)\n"
                "Requirements: Python, FastAPI, PostgreSQL, MCP, LangGraph, Docker, Kubernetes."
            ),
            "language": "auto",
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events: list[tuple[str, dict[str, object]]] = []
    for raw_frame in resp.text.strip().split("\n\n"):
        ev_type = ""
        data_str = ""
        for line in raw_frame.splitlines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("data:"):
                data_str += line[5:].strip()
        if ev_type and data_str:
            events.append((ev_type, json.loads(data_str)))

    step_nodes = [payload["node"] for ev, payload in events if ev == "step"]
    assert step_nodes == ["parse_offer", "match_evidence", "draft_cv", "verify_and_fit"]

    complete_events = [payload for ev, payload in events if ev == "complete"]
    assert len(complete_events) == 1
    final = complete_events[0]
    assert final["verified"] is True
    assert final["fitsOnePage"] is True
    assert final["language"] == "en"
    assert "runId" in final
    assert "Docker" not in str(final["html"])
    assert "Kubernetes" not in str(final["html"])
    assert "LangGraph" in str(final["html"])


async def test_offer_match_api_supports_exclude_offer_ids_and_companies(client: AsyncClient) -> None:
    demo = (await client.get("/api/profile/demo")).json()
    first_resp = await client.post(
        "/api/offers/match",
        json={"skills": demo["skills"], "role": demo["role"], "limit": 5},
    )
    assert first_resp.status_code == 200
    first_matches = first_resp.json()["matches"]
    assert len(first_matches) >= 3

    excl_id = first_matches[0]["offer"]["id"]
    excl_company = first_matches[1]["offer"]["company"]

    filtered_resp = await client.post(
        "/api/offers/match",
        json={
            "skills": demo["skills"],
            "role": demo["role"],
            "limit": 5,
            "exclude_offer_ids": [excl_id],
            "exclude_companies": [excl_company],
        },
    )
    assert filtered_resp.status_code == 200
    filtered_matches = filtered_resp.json()["matches"]
    returned_ids = {m["offer"]["id"] for m in filtered_matches}
    returned_companies = {m["offer"]["company"] for m in filtered_matches}
    assert excl_id not in returned_ids
    assert excl_company not in returned_companies


async def test_offer_match_api_supports_remote_only(client: AsyncClient) -> None:
    demo = (await client.get("/api/profile/demo")).json()
    resp = await client.post(
        "/api/offers/match",
        json={"skills": demo["skills"], "role": demo["role"], "remote_only": True, "limit": 20},
    )
    assert resp.status_code == 200
    matches = resp.json()["matches"]
    assert len(matches) >= 1
    assert all(m["offer"]["work_mode"].lower() in {"zdalnie", "remote"} for m in matches)


async def test_get_single_offer_endpoint(client: AsyncClient) -> None:
    demo = (await client.get("/api/profile/demo")).json()
    matches = (
        await client.post(
            "/api/offers/match",
            json={"skills": demo["skills"], "role": demo["role"], "limit": 2},
        )
    ).json()["matches"]
    first_id = matches[0]["offer"]["id"]

    ok_resp = await client.get(f"/api/offers/{first_id}")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["id"] == first_id
    assert ok_resp.json()["title"] == matches[0]["offer"]["title"]

    missing_resp = await client.get("/api/offers/999999999")
    assert missing_resp.status_code == 404
