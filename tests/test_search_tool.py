from types import SimpleNamespace

import pytest

from cf_agent.config import Settings
from cf_agent.schemas import ToolCall
from cf_agent.tools.registry import ToolError, ToolRegistry
from cf_agent.tools.search import (
    DuckDuckGoBackend,
    FallbackSearchBackend,
    SerperSearchBackend,
    TavilySearchBackend,
    build_search_backend,
    build_search_tool,
)


class FakeSearchBackend:
    def __init__(self, items=None, fail=False):
        self.queries: list[tuple[str, int]] = []
        self._items = items or []
        self._fail = fail

    def search(self, query: str, max_results: int):
        self.queries.append((query, max_results))
        if self._fail:
            raise ToolError("Web search failed: rate limit")
        return self._items[:max_results]


def test_search_tool_enriches_platform_query_and_normalizes_results():
    backend = FakeSearchBackend(
        items=[
            {"title": "B2B LinkedIn Ad Benchmarks", "href": "https://example.com/1", "body": "Carousel ads lead CTR."},
            {"title": "SaaS Copy Trends", "href": "https://example.com/2", "body": "Short hooks work best."},
        ]
    )
    reg = ToolRegistry()
    reg.register(build_search_tool(backend=backend))

    res = reg.execute(
        ToolCall(
            name="search_competitors_and_trends",
            args={"query": "B2B workflow SaaS", "platform": "linkedin", "max_results": 2},
        )
    )
    assert res.ok
    assert "linkedin" in res.data["query"]
    assert res.data["count"] == 2
    assert res.data["results"][0]["url"] == "https://example.com/1"


def test_search_tool_surfaces_backend_tool_error():
    reg = ToolRegistry()
    reg.register(build_search_tool(backend=FakeSearchBackend(fail=True)))

    res = reg.execute(
        ToolCall(
            name="search_competitors_and_trends",
            args={"query": "B2B SaaS trends"},
        )
    )
    assert not res.ok
    assert "rate limit" in (res.error or "")


def test_search_tool_rejects_whitespace_query_and_handles_empty_results():
    reg = ToolRegistry()
    reg.register(build_search_tool(backend=FakeSearchBackend(items=[])))

    bad = reg.execute(
        ToolCall(
            name="search_competitors_and_trends",
            args={"query": "    "},
        )
    )
    assert not bad.ok

    empty = reg.execute(
        ToolCall(
            name="search_competitors_and_trends",
            args={"query": "niche enterprise telemetry"},
        )
    )
    assert empty.ok
    assert empty.data["count"] == 0
    assert empty.data["results"] == []


def test_tavily_and_serper_backends_normalize_results():
    tavily_session = SimpleNamespace(
        post=lambda url, json=None, timeout=None: SimpleNamespace(
            status_code=200,
            json=lambda: {
                "results": [
                    {"title": "Tavily Trend", "url": "https://tavily.dev/1", "content": "B2B video hooks."}
                ]
            },
        )
    )
    tavily = TavilySearchBackend("tv_key", session=tavily_session)
    assert tavily.search("B2B SaaS", 3)[0]["snippet"] == "B2B video hooks."

    serper_session = SimpleNamespace(
        post=lambda url, headers=None, json=None, timeout=None: SimpleNamespace(
            status_code=200,
            json=lambda: {
                "organic": [
                    {"title": "Serper Trend", "link": "https://serper.dev/1", "snippet": "LinkedIn carousels."}
                ]
            },
        )
    )
    serper = SerperSearchBackend("sp_key", session=serper_session)
    assert serper.search("B2B SaaS", 3)[0]["url"] == "https://serper.dev/1"


def test_fallback_search_backend_and_auto_priority():
    failing = FakeSearchBackend(fail=True)
    backup = FakeSearchBackend(items=[{"title": "Backup Hit", "href": "https://ddg.gg", "body": "ok"}])
    fb = FallbackSearchBackend([failing, backup])

    reg = ToolRegistry()
    reg.register(build_search_tool(backend=fb))
    res = reg.execute(ToolCall(name="search_competitors_and_trends", args={"query": "B2B workflow"}))
    assert res.ok
    assert res.data["results"][0]["title"] == "Backup Hit"

    assert isinstance(build_search_backend(Settings(search_provider="ddgs")), DuckDuckGoBackend)
    assert isinstance(build_search_backend(Settings(tavily_api_key="tv_1")), FallbackSearchBackend)
    with pytest.raises(ToolError, match="TAVILY_API_KEY"):
        build_search_backend(Settings(search_provider="tavily"))
