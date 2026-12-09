"""Free real-time web search tool powered by DuckDuckGo (no API key required)."""

from __future__ import annotations

from typing import Any

from ddgs import DDGS

from app.core.config import get_settings
from app.core.logging import logger
from app.schemas.chat import Citation


def search_web_sources(
    queries: list[str],
    max_results: int | None = None,
) -> list[Citation]:
    """Execute free DuckDuckGo web searches and return deduplicated Citation objects."""
    settings = get_settings()
    limit = max_results or settings.MAX_SEARCH_RESULTS

    seen_urls: set[str] = set()
    citations: list[Citation] = []

    for query in queries:
        clean_query = query.strip()
        if not clean_query:
            continue

        try:
            raw_results = _run_ddg_query(
                query=clean_query,
                max_results=limit,
                region=settings.SEARCH_REGION,
                timeout=settings.SEARCH_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for query=%r: %s", clean_query, exc)
            continue

        for item in raw_results:
            url = (item.get("href") or item.get("url") or "").strip()
            title = (item.get("title") or "").strip() or url
            snippet = (item.get("body") or item.get("snippet") or "").strip()

            if not url or url in seen_urls:
                continue

            seen_urls.add(url)
            citations.append(
                Citation(
                    index=len(citations) + 1,
                    title=title,
                    url=url,
                    snippet=snippet,
                )
            )
            if len(citations) >= limit:
                return citations

    return citations


def _run_ddg_query(
    query: str,
    max_results: int,
    region: str,
    timeout: int,
) -> list[dict[str, Any]]:
    """Run a single DuckDuckGo text search."""
    with DDGS(timeout=timeout) as ddgs:
        results = ddgs.text(
            query,
            region=region,
            backend="duckduckgo",
            max_results=max_results,
        )
        return list(results) if results else []


def format_citations_for_prompt(citations: list[Citation]) -> str:
    """Format Citation objects into numbered context blocks for the synthesizer prompt."""
    if not citations:
        return "No web sources retrieved."

    blocks: list[str] = []
    for c in citations:
        blocks.append(f"[{c.index}] {c.title}\nURL: {c.url}\nSnippet: {c.snippet}")
    return "\n\n".join(blocks)
