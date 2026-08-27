"""Web tools: search and page fetch.

`web_search` prefers a local SearXNG instance so queries never leave your
network. DuckDuckGo's HTML endpoint is available as a fallback for people who
haven't stood up SearXNG yet -- that one does leave the machine, so it is opt-in
via `tools.search_backend`.
"""

from __future__ import annotations

import html
import re
from urllib.parse import urlparse

import httpx

from .base import ToolContext, ToolResult, obj, registry, required

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) Vesti/0.1 (local assistant)"


@registry.register(
    "web_search",
    "Search the web for current information. Use this whenever the answer depends "
    "on recent events, prices, versions, or anything you might be out of date on.",
    required(
        obj(
            query={"type": "string", "description": "Search query"},
            max_results={"type": "integer", "description": "How many hits (default 6)"},
        ),
        "query",
    ),
    dangerous=True,
)
async def web_search(ctx: ToolContext, query: str, max_results: int = 6) -> ToolResult:
    backend = ctx.settings.tools.search_backend
    if backend == "none":
        return ToolResult.error("web search is disabled (tools.search_backend = \"none\")")
    max_results = max(1, min(int(max_results), 15))
    try:
        if backend == "searxng":
            hits = await _searxng(ctx, query, max_results)
        else:
            hits = await _duckduckgo(query, max_results)
    except httpx.HTTPError as exc:
        if backend == "searxng":
            return ToolResult.error(
                f"SearXNG at {ctx.settings.tools.searxng_url} is unreachable ({exc}). "
                "Start it, or set tools.search_backend = \"duckduckgo\" in vesti.toml."
            )
        return ToolResult.error(f"search failed: {exc}")

    if not hits:
        return ToolResult(content=f"No results for {query!r}.", data={"results": []})

    lines = [f"Search results for {query!r}:"]
    for hit in hits:
        # The number is the citation index, so the model can write [1] and the
        # UI can resolve it to the same source.
        number = ctx.cite(hit["url"], hit["title"], kind="web")
        lines.append(f"[{number}] {hit['title']}\n   {hit['url']}\n   {hit['snippet']}")
    lines.append(
        "\nCite these with their bracketed numbers when you use them, e.g. [1]."
    )
    return ToolResult(content="\n".join(lines), data={"results": hits})


async def _searxng(ctx: ToolContext, query: str, limit: int) -> list[dict[str, str]]:
    url = f"{ctx.settings.tools.searxng_url.rstrip('/')}/search"
    params = {"q": query, "format": "json", "language": "en"}
    async with httpx.AsyncClient(timeout=30.0, headers={"User-Agent": USER_AGENT}) as client:
        response = await client.get(url, params=params)
        response.raise_for_status()
        payload = response.json()
    return [
        {
            "title": item.get("title", "").strip(),
            "url": item.get("url", ""),
            "snippet": _clean(item.get("content", "")),
        }
        for item in payload.get("results", [])[:limit]
    ]


async def _duckduckgo(query: str, limit: int) -> list[dict[str, str]]:
    async with httpx.AsyncClient(
        timeout=30.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    ) as client:
        response = await client.post(
            "https://html.duckduckgo.com/html/", data={"q": query}
        )
        response.raise_for_status()
    return _parse_ddg(response.text, limit)


def _parse_ddg(markup: str, limit: int) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    blocks = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
        r'.*?class="result__snippet"[^>]*>(.*?)</a>',
        markup,
        re.DOTALL,
    )
    for href, title, snippet in blocks[:limit]:
        hits.append(
            {"title": _clean(title), "url": html.unescape(href), "snippet": _clean(snippet)}
        )
    return hits


@registry.register(
    "fetch_url",
    "Fetch a web page and return its readable text. Follow up on a search hit "
    "with this when you need the actual content rather than a snippet.",
    required(
        obj(
            url={"type": "string", "description": "Absolute http(s) URL"},
            max_chars={"type": "integer", "description": "Truncate to this many characters"},
        ),
        "url",
    ),
    dangerous=True,
)
async def fetch_url(ctx: ToolContext, url: str, max_chars: int = 8000) -> ToolResult:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return ToolResult.error(f"only http(s) URLs are supported, got {parsed.scheme!r}")
    limit = ctx.settings.tools.max_fetch_bytes
    try:
        async with httpx.AsyncClient(
            timeout=45.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        ) as client, client.stream("GET", url) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            body = bytearray()
            async for piece in response.aiter_bytes():
                body.extend(piece)
                if len(body) >= limit:
                    break
    except httpx.HTTPError as exc:
        return ToolResult.error(f"could not fetch {url}: {exc}")

    raw = bytes(body).decode("utf-8", "replace")
    text = raw if "text/plain" in content_type or "json" in content_type else extract_text(raw)
    truncated = text[: max(500, int(max_chars))]
    suffix = "\n\n[truncated]" if len(text) > len(truncated) else ""
    number = ctx.cite(url, _page_title(raw) or url, kind="web")
    return ToolResult(
        content=f"[{number}] Content of {url}:\n\n{truncated}{suffix}",
        data={"url": url, "chars": len(text), "content_type": content_type,
              "citation": number},
    )


_DROP = re.compile(r"<(script|style|noscript|svg|head)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_BLANKS = re.compile(r"\n{3,}")


def extract_text(markup: str) -> str:
    """Strip a page down to readable text. Deliberately dependency-free."""
    text = _DROP.sub(" ", markup)
    text = re.sub(r"<br\s*/?>|</(p|div|li|h[1-6]|tr)>", "\n", text, flags=re.IGNORECASE)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return _BLANKS.sub("\n\n", "\n".join(line for line in lines if line)).strip()


_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.DOTALL | re.IGNORECASE)


def _page_title(markup: str) -> str:
    match = _TITLE.search(markup)
    return _clean(match.group(1))[:150] if match else ""


def _clean(value: str) -> str:
    return html.unescape(_TAG.sub("", value)).strip()
