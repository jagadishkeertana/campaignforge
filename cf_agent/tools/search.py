"""Tool 2: Competitor & Social Trend Search (Tavily, Serper, or DuckDuckGo)."""
from typing import Any, Literal, Protocol

import requests
from pydantic import Field

from cf_agent.config import Settings
from cf_agent.tools.registry import Tool, ToolArgs, ToolError


class SearchBackend(Protocol):
    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        ...


class DuckDuckGoBackend:
    """Zero-key live web search backed by `ddgs`."""

    name = "ddgs"

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        from ddgs import DDGS

        try:
            return list(DDGS().text(query, max_results=max_results) or [])
        except Exception as exc:
            raise ToolError(f"DuckDuckGo search failed: {exc}") from exc


class TavilySearchBackend:
    """Reliable agentic search via Tavily REST API (free developer tier + paid plans)."""

    name = "tavily"

    def __init__(
        self, api_key: str, timeout_s: float = 20.0, session: Any | None = None
    ) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._session = session or requests

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        try:
            resp = self._session.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self._api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
                timeout=self._timeout_s,
            )
        except Exception as exc:
            raise ToolError(f"Tavily request failed: {exc}") from exc

        if resp.status_code != 200:
            raise ToolError(f"Tavily API error {resp.status_code}: {(resp.text or '')[:200]}")

        data = resp.json()
        return [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": item.get("content", ""),
            }
            for item in (data.get("results") or [])[:max_results]
        ]


class SerperSearchBackend:
    """Google SERP search via Serper.dev REST API."""

    name = "serper"

    def __init__(
        self, api_key: str, timeout_s: float = 20.0, session: Any | None = None
    ) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._session = session or requests

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        try:
            resp = self._session.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": self._api_key, "Content-Type": "application/json"},
                json={"q": query, "num": max_results},
                timeout=self._timeout_s,
            )
        except Exception as exc:
            raise ToolError(f"Serper request failed: {exc}") from exc

        if resp.status_code != 200:
            raise ToolError(f"Serper API error {resp.status_code}: {(resp.text or '')[:200]}")

        data = resp.json()
        return [
            {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            }
            for item in (data.get("organic") or [])[:max_results]
        ]


class FallbackSearchBackend:
    """Tries configured backends in priority order, falling back on ToolError."""

    def __init__(self, backends: list[SearchBackend]) -> None:
        if not backends:
            raise ValueError("at least one search backend is required")
        self._backends = backends
        self.last_provider: str = getattr(backends[0], "name", type(backends[0]).__name__)

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        errors: list[str] = []
        for backend in self._backends:
            try:
                results = backend.search(query, max_results)
                self.last_provider = getattr(backend, "name", type(backend).__name__)
                return results
            except ToolError as exc:
                errors.append(str(exc))
        raise ToolError("All search backends failed: " + " | ".join(errors))


def build_search_backend(settings: Settings) -> SearchBackend:
    """Build search backend from settings (`auto`, `tavily`, `serper`, `ddgs`)."""
    tavily_key = settings.secret_value("tavily_api_key")
    serper_key = settings.secret_value("serper_api_key")

    if settings.search_provider == "tavily":
        if not tavily_key:
            raise ToolError("SEARCH_PROVIDER=tavily requires TAVILY_API_KEY in .env.")
        return TavilySearchBackend(tavily_key, timeout_s=min(settings.request_timeout_s, 30.0))
    if settings.search_provider == "serper":
        if not serper_key:
            raise ToolError("SEARCH_PROVIDER=serper requires SERPER_API_KEY in .env.")
        return SerperSearchBackend(serper_key, timeout_s=min(settings.request_timeout_s, 30.0))
    if settings.search_provider == "ddgs":
        return DuckDuckGoBackend()

    chain: list[SearchBackend] = []
    if tavily_key:
        chain.append(TavilySearchBackend(tavily_key))
    if serper_key:
        chain.append(SerperSearchBackend(serper_key))
    chain.append(DuckDuckGoBackend())
    return chain[0] if len(chain) == 1 else FallbackSearchBackend(chain)


class SearchArgs(ToolArgs):
    query: str = Field(
        min_length=3,
        max_length=200,
        description="Competitor, product category, hashtag, or trend query.",
    )
    platform: Literal["linkedin", "instagram", "youtube", "all"] = Field(
        default="all",
        description="Optional social platform focus for trend lookup.",
    )
    max_results: int = Field(default=5, ge=1, le=10)


def build_search_tool(backend: SearchBackend | None = None) -> Tool[SearchArgs]:
    searcher = backend or DuckDuckGoBackend()

    def handler(args: SearchArgs) -> dict[str, Any]:
        enriched_query = (
            args.query
            if args.platform == "all"
            else f"{args.query} {args.platform} ad trends hashtags"
        )
        raw = searcher.search(enriched_query, max_results=args.max_results)
        results = [
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("href") or item.get("url") or "").strip(),
                "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
            }
            for item in raw
        ]
        provider = getattr(searcher, "last_provider", None) or getattr(
            searcher, "name", type(searcher).__name__
        )
        return {
            "provider": provider,
            "query": enriched_query,
            "platform": args.platform,
            "count": len(results),
            "results": results,
        }

    return Tool(
        name="search_competitors_and_trends",
        description=(
            "Search the web for competitor ads, hashtags, and current social media "
            "trends on YouTube, Instagram, and LinkedIn."
        ),
        args_model=SearchArgs,
        handler=handler,
    )
