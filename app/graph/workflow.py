"""Compiled LangGraph `StateGraph` for deterministic zero-hallucination CV generation."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    make_draft_cv_node,
    make_match_evidence_node,
    make_parse_offer_node,
    make_verify_and_fit_node,
)
from app.graph.state import CvGraphState
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.llm import LlmProvider, get_llm_provider


def should_retry_draft(state: CvGraphState) -> Literal["retry", "done"]:
    """Conditional edge: retry drafting with explicit error feedback until verified & 1-page."""
    errors = state.get("validation_errors") or []
    fits_one_page = bool(state.get("fits_one_page", True))
    attempt = int(state.get("attempt", 1))
    max_attempts = int(state.get("max_attempts", 3))

    if (errors or not fits_one_page) and attempt < max_attempts:
        return "retry"
    return "done"


def build_cv_graph(
    llm: LlmProvider | None = None,
    embedder: EmbeddingProvider | None = None,
) -> Any:
    """Compile and return the 4-node LangGraph StateGraph with verification retry loop."""
    llm_provider = llm or get_llm_provider()
    embed_provider = embedder or get_embedding_provider()

    builder = StateGraph(CvGraphState)
    builder.add_node("parse_offer", make_parse_offer_node())
    builder.add_node("match_evidence", make_match_evidence_node(embed_provider))
    builder.add_node("draft_cv", make_draft_cv_node(llm_provider))
    builder.add_node("verify_and_fit", make_verify_and_fit_node())

    builder.add_edge(START, "parse_offer")
    builder.add_edge("parse_offer", "match_evidence")
    builder.add_edge("match_evidence", "draft_cv")
    builder.add_edge("draft_cv", "verify_and_fit")
    builder.add_conditional_edges(
        "verify_and_fit",
        should_retry_draft,
        {
            "retry": "draft_cv",
            "done": END,
        },
    )

    return builder.compile()
