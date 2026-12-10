"""Tests for Pydantic request/response schemas and Vercel path config."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.chat import AssistantResponse, ChatRequest, Citation, SearchPlan


def test_chat_request_validation():
    req = ChatRequest(thread_id="t1", message="What is LangGraph?")
    assert req.thread_id == "t1"
    assert req.message == "What is LangGraph?"

    with pytest.raises(ValidationError):
        ChatRequest(thread_id="t1", message="")


def test_citation_and_assistant_response():
    cit = Citation(index=1, title="LangGraph Docs", url="https://langchain.com", snippet="Stateful agents")
    resp = AssistantResponse(
        thread_id="t1",
        answer="LangGraph builds stateful agents [1].",
        citations=[cit],
        search_queries=["LangGraph stateful agents"],
        used_web_search=True,
    )
    assert resp.citations[0].index == 1
    assert resp.used_web_search is True


def test_search_plan_max_queries():
    plan = SearchPlan(needs_search=True, search_queries=["q1", "q2", "q3"])
    assert len(plan.search_queries) == 3

    with pytest.raises(ValidationError):
        SearchPlan(needs_search=True, search_queries=["q1", "q2", "q3", "q4"])


def test_vercel_sqlite_path_resolution(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    settings = Settings(SQLITE_DB_PATH="")
    assert str(settings.resolved_sqlite_path) == "/tmp/rudra_memory.sqlite"
