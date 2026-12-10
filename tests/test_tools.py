"""Tests for free DuckDuckGo web search tool and citation formatting."""

from app.schemas.chat import Citation
from app.tools import web_search


def test_search_web_sources_deduplicates_urls(monkeypatch):
    def fake_ddg(query: str, max_results: int, region: str, timeout: int):
        return [
            {"title": "Doc A", "href": "https://example.com/a", "body": "Snippet A"},
            {"title": "Doc A Duplicate", "href": "https://example.com/a", "body": "Dup"},
            {"title": "Doc B", "href": "https://example.com/b", "body": "Snippet B"},
        ]

    monkeypatch.setattr(web_search, "_run_ddg_query", fake_ddg)
    results = web_search.search_web_sources(["langgraph"], max_results=5)

    assert len(results) == 2
    assert results[0].index == 1
    assert results[0].url == "https://example.com/a"
    assert results[1].index == 2
    assert results[1].url == "https://example.com/b"


def test_search_web_sources_handles_exception(monkeypatch):
    def failing_ddg(**kwargs):
        raise RuntimeError("network error")

    monkeypatch.setattr(web_search, "_run_ddg_query", failing_ddg)
    results = web_search.search_web_sources(["anything"])
    assert results == []


def test_format_citations_for_prompt():
    formatted = web_search.format_citations_for_prompt(
        [Citation(index=1, title="Test", url="https://test.dev", snippet="Hello")]
    )
    assert "[1] Test" in formatted
    assert "URL: https://test.dev" in formatted
