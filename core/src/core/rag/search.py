"""Multi-backend web search client with URL hygiene and pre-crawl relevance ranking."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from core.rag.crawler import DEFAULT_USER_AGENT
from core.rag.extractor import is_boilerplate_snippet, normalize_domain
from core.rag.sources import normalize_source_url, strip_url_query_params

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_LOW_VALUE_DOMAINS = {
    "mapquest.com",
    "mapcarta.com",
    "yellowpages.com",
}
# Media/audio/video players return JS shells or copyright footers instead of readable text;
# deprioritize them below real text/article/lyrics pages before crawling!
NON_TEXT_MEDIA_DOMAINS = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "open.spotify.com",
        "spotify.com",
        "music.apple.com",
        "jiosaavn.com",
        "soundcloud.com",
        "shazam.com",
        "deezer.com",
        "tidal.com",
    }
)


def is_non_text_media_url(url: str) -> bool:
    """Return True if URL belongs to a video/music streaming player with no crawlable body text."""
    domain = normalize_domain(url)
    return any(domain == d or domain.endswith(f".{d}") for d in NON_TEXT_MEDIA_DOMAINS)


_LOW_VALUE_PATH_RE = re.compile(
    r"(/login|/signin|/sign-in|/signup|/sign-up|/register|/premium_login|"
    r"/account|/cart|/checkout|/privacy|/terms|/cookie|/auth/)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    snippet: str
    published_at: str | None = None
    engine: str = "web"
    engines_count: int = 1


def _normalize_searxng_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    qs = parse_qs(parsed.query)
    if "q" not in qs:
        qs["q"] = ["<query>"]
    qs["format"] = ["json"]
    reconstructed = "&".join(f"{k}={v[0]}" for k, v in qs.items())
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}?{reconstructed}"


def _unwrap_ddg_url(href: str) -> str:
    """Extract the real destination URL from DuckDuckGo's redirect wrapper."""
    href = href.strip()
    if href.startswith("//"):
        href = f"https:{href}"
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return href


def _rank_search_hits(hits: list[SearchHit], query: str) -> list[SearchHit]:
    """Rank search hits BEFORE crawling so the crawler opens the highest-signal pages first."""
    terms = [t.lower() for t in _TOKEN_RE.findall(query) if len(t) > 2]
    if not terms:
        return hits

    def _score(item: tuple[int, SearchHit]) -> float:
        idx, hit = item
        parsed = urlparse(hit.url)
        title_lower = hit.title.lower()
        path_lower = parsed.path.lower()
        snippet_lower = hit.snippet.lower()

        title_matches = sum(1 for t in terms if t in title_lower)
        path_matches = sum(1 for t in terms if t in path_lower)
        snippet_matches = sum(1 for t in terms if t in snippet_lower)

        # Prefer specific deep text pages over bare homepages and video/audio player shells
        homepage_penalty = -1.5 if parsed.path.strip("/") == "" else 0.0
        media_shell_penalty = -4.5 if is_non_text_media_url(hit.url) else 0.0
        consensus_bonus = min(hit.engines_count - 1, 3) * 1.2
        position_bonus = max(0.0, 1.5 - (idx * 0.12))

        return (
            (title_matches * 2.5)
            + (path_matches * 1.8)
            + (snippet_matches * 1.2)
            + consensus_bonus
            + position_bonus
            + homepage_penalty
            + media_shell_penalty
        )

    ranked = sorted(enumerate(hits), key=_score, reverse=True)
    return [hit for _, hit in ranked]


class WebSearchClient:
    """Searches SearXNG (when configured) and/or zero-config DuckDuckGo + Wikipedia."""

    def __init__(
        self,
        *,
        searxng_url: str | None = None,
        searxng_api_token: str | None = None,
        searxng_method: str = "GET",
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        exclude_domains: list[str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned_searxng = searxng_url.strip() if searxng_url else ""
        self._searxng_url = _normalize_searxng_url(cleaned_searxng) if cleaned_searxng else None
        self._searxng_token = searxng_api_token or ""
        self._searxng_method = searxng_method.upper()
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._exclude_domains = {
            d.lower().removeprefix("www.") for d in (exclude_domains or [])
        } | _LOW_VALUE_DOMAINS
        self._http_client = http_client

    def _is_excluded(self, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return True
        if _LOW_VALUE_PATH_RE.search(parsed.path):
            return True
        domain = normalize_domain(url)
        if not domain:
            return True
        return any(domain == ex or domain.endswith(f".{ex}") for ex in self._exclude_domains)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 8,
        safesearch: int | None = None,
    ) -> list[SearchHit]:
        """Run web search across configured backends and return ranked, deduplicated hits."""
        hits: list[SearchHit] = []
        seen_urls: set[str] = set()
        pool_limit = max(max_results * 2, 12)

        def _add_hits(new_hits: list[SearchHit]) -> None:
            for hit in new_hits:
                url = hit.url.strip()
                if self._is_excluded(url):
                    continue
                if is_boilerplate_snippet(hit.title):
                    continue
                clean_snippet = (
                    ""
                    if (hit.snippet.strip() and is_boilerplate_snippet(hit.snippet))
                    else hit.snippet
                )
                if hit.snippet.strip() and not clean_snippet and len(hit.title.split()) <= 6:
                    # Drop obvious login-wall / account-verification search results outright
                    continue
                canonical = normalize_source_url(url)
                if not canonical or canonical in seen_urls:
                    continue
                seen_urls.add(canonical)
                cleaned_url = strip_url_query_params(url)
                hits.append(
                    SearchHit(
                        url=cleaned_url,
                        title=hit.title,
                        snippet=clean_snippet,
                        published_at=hit.published_at,
                        engine=hit.engine,
                        engines_count=hit.engines_count,
                    )
                )
                if len(hits) >= pool_limit:
                    return

        if self._searxng_url:
            searx_hits = await self._search_searxng(
                query, max_results=pool_limit, safesearch=safesearch
            )
            _add_hits(searx_hits)

        if len(hits) < max_results:
            ddg_hits = await self._search_duckduckgo(
                query, max_results=pool_limit, safesearch=safesearch
            )
            _add_hits(ddg_hits)

        if not hits:
            wiki_hits = await self._search_wikipedia(query, max_results=min(4, max_results))
            _add_hits(wiki_hits)

        ranked = _rank_search_hits(hits, query)
        return ranked[:max_results]

    async def _search_searxng(
        self,
        query: str,
        *,
        max_results: int,
        safesearch: int | None = None,
    ) -> list[SearchHit]:
        assert self._searxng_url is not None
        url = self._searxng_url.replace("<query>", quote(query))
        if safesearch is not None and self._searxng_method != "POST" and "safesearch=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}safesearch={int(safesearch)}"
        headers = {
            "Accept": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
        }
        if self._searxng_token:
            headers["Authorization"] = f"Bearer {self._searxng_token}"

        is_local = urlparse(self._searxng_url).hostname in {"127.0.0.1", "localhost", "::1"}
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            trust_env=not is_local,
            timeout=httpx.Timeout(self._timeout),
        )
        try:
            data = None
            for attempt in range(self._max_retries + 1):
                try:
                    if self._searxng_method == "POST":
                        post_data: dict[str, str] = {"q": query, "format": "json"}
                        if safesearch is not None:
                            post_data["safesearch"] = str(int(safesearch))
                        resp = await client.post(
                            url,
                            data=post_data,
                            headers=headers,
                        )
                    else:
                        resp = await client.get(url, headers=headers)
                    if 400 <= resp.status_code < 500:
                        logger.warning("SearXNG returned HTTP %d", resp.status_code)
                        return []
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                    if attempt < self._max_retries:
                        await asyncio.sleep(0.5 * (2**attempt))
                    else:
                        logger.warning("SearXNG search failed: %s", type(exc).__name__)
                        return []
            if not isinstance(data, dict):
                return []
        except Exception as exc:
            logger.warning("SearXNG search failed: %s", type(exc).__name__)
            return []
        finally:
            if owns_client:
                await client.aclose()

        results: list[SearchHit] = []
        for item in data.get("results", [])[: max_results * 2]:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            raw_url = str(item["url"]).strip()
            engines = item.get("engines")
            engines_count = len(engines) if isinstance(engines, list) and engines else 1
            results.append(
                SearchHit(
                    url=raw_url,
                    title=str(item.get("title") or raw_url).strip(),
                    snippet=str(item.get("content") or item.get("snippet") or "").strip(),
                    published_at=(
                        str(item["publishedDate"])[:32] if item.get("publishedDate") else None
                    ),
                    engine="searxng",
                    engines_count=engines_count,
                )
            )
        return results

    async def _search_duckduckgo(
        self,
        query: str,
        *,
        max_results: int,
        safesearch: int | None = None,
    ) -> list[SearchHit]:
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(self._timeout),
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            ddg_post_data: dict[str, str] = {"q": query, "kl": ""}
            ddg_get_params: dict[str, str] = {"q": query}
            if safesearch == 0:
                ddg_post_data["kp"] = "-2"
                ddg_get_params["kp"] = "-2"
            resp = await client.post(
                "https://html.duckduckgo.com/html/",
                data=ddg_post_data,
            )
            if resp.status_code != 200 or "result" not in resp.text:
                resp = await client.get(
                    "https://lite.duckduckgo.com/lite/",
                    params=ddg_get_params,
                )
            resp.raise_for_status()
            html = resp.text
        except Exception as exc:
            logger.warning("DuckDuckGo search failed: %s", type(exc).__name__)
            return []
        finally:
            if owns_client:
                await client.aclose()

        soup = BeautifulSoup(html, "html.parser")
        hits: list[SearchHit] = []

        for block in soup.select(".result"):
            link_el = block.select_one("a.result__a")
            if link_el is None:
                continue
            href = _unwrap_ddg_url(str(link_el.get("href") or ""))
            title = link_el.get_text(" ", strip=True)
            snippet_el = block.select_one(".result__snippet")
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            if href.startswith(("http://", "https://")) and title:
                hits.append(SearchHit(url=href, title=title, snippet=snippet, engine="duckduckgo"))
            if len(hits) >= max_results * 2:
                break

        if not hits:
            for link_el in soup.select("a.result-link"):
                href = _unwrap_ddg_url(str(link_el.get("href") or ""))
                title = link_el.get_text(" ", strip=True)
                row = link_el.find_parent("tr")
                snippet = ""
                if row is not None:
                    next_tr = row.find_next_sibling("tr")
                    if next_tr is not None:
                        snip_td = next_tr.select_one(".result-snippet")
                        if snip_td is not None:
                            snippet = snip_td.get_text(" ", strip=True)
                if href.startswith(("http://", "https://")) and title:
                    hits.append(
                        SearchHit(url=href, title=title, snippet=snippet, engine="duckduckgo")
                    )
                if len(hits) >= max_results * 2:
                    break

        return hits

    async def _search_wikipedia(self, query: str, *, max_results: int) -> list[SearchHit]:
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            headers={"User-Agent": "LocalAgentCore/0.1 (local self-hosted assistant)"},
        )
        try:
            resp = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": max_results,
                    "format": "json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Wikipedia fallback search failed: %s", type(exc).__name__)
            return []
        finally:
            if owns_client:
                await client.aclose()

        hits: list[SearchHit] = []
        for item in data.get("query", {}).get("search", []):
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            raw_snippet = str(item.get("snippet") or "")
            clean_snippet = BeautifulSoup(raw_snippet, "html.parser").get_text(" ", strip=True)
            url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            hits.append(
                SearchHit(
                    url=url,
                    title=f"{title} — Wikipedia",
                    snippet=clean_snippet,
                    published_at=str(item.get("timestamp") or "")[:32] or None,
                    engine="wikipedia",
                )
            )
        return hits
