"""SSRF-safe async web crawler with Crawl4AI, optional Chromium JS render, and link-following."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import shutil
import socket
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import anyio
import httpx

from core.rag.extractor import (
    ExtractedPage,
    PageLink,
    extract_html,
    extract_markdown,
    is_boilerplate_snippet,
)
from core.rag.query_analyzer import extract_core_query_terms
from core.rag.sources import strip_url_query_params

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
)
MAX_RESPONSE_BYTES = 1_500_000
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_DEEP_SIGNAL_WORDS = {
    "tomorrow",
    "daily",
    "hourly",
    "forecast",
    "extended",
    "10-day",
    "14-day",
    "details",
    "docs",
    "documentation",
    "guide",
    "release",
    "changelog",
    "specs",
    "specifications",
    "pricing",
    "article",
}


@dataclass(frozen=True)
class CrawlOutcome:
    """Detailed outcome for a single URL crawl attempt."""

    url: str
    page: ExtractedPage | None = None
    status_code: int | None = None
    error_reason: str | None = None
    via_browser: bool = False

    @property
    def ok(self) -> bool:
        return self.page is not None and self.page.blocked_reason is None


def _is_non_public_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


async def validate_public_url(url: str) -> tuple[bool, str | None]:
    """Ensure a URL uses http(s) and resolves only to public IP addresses (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"Disallowed URL scheme: {parsed.scheme}"
    host = parsed.hostname
    if not host:
        return False, "Missing hostname"
    if host.lower() in {"localhost", "localhost.localdomain"} or host.lower().endswith(".local"):
        return False, "Localhost/internal hostnames are blocked"

    try:
        ipaddress.ip_address(host)
        if _is_non_public_ip(host):
            return False, f"Non-public IP address blocked: {host}"
        return True, None
    except ValueError:
        pass

    def _resolve() -> list[str]:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        return list({str(info[4][0]) for info in infos})

    try:
        addrs = await anyio.to_thread.run_sync(_resolve)
    except OSError:
        return True, None

    for addr in addrs:
        if _is_non_public_ip(addr):
            return False, f"URL resolves to non-public address ({addr})"
    return True, None


_GENERIC_LINK_TERMS = frozenset(
    {
        "details",
        "guide",
        "article",
        "review",
        "reviews",
        "latest",
        "current",
        "standard",
        "new",
        "compare",
        "comparison",
        "versus",
        "vs",
        "news",
        "update",
        "updates",
        "info",
        "information",
        "overview",
        "summary",
        "facts",
        "data",
    }
)

_LOW_VALUE_ANCHOR_RE = re.compile(
    r"\b(?:log\s*in|sign\s*in|sign\s*up|create\s+account|register|verify\s+your\s+email|"
    r"privacy\s+policy|terms\s+of\s+(?:use|service)|cookie\s+policy|skip\s+to\s+(?:main\s+)?content|"
    r"subscribe\s+now|forgot\s+password|help\s+center|contact\s+us)\b",
    re.IGNORECASE,
)


def select_relevant_links(
    pages: list[ExtractedPage],
    query: str,
    *,
    visited_urls: set[str],
    internal_only: bool = True,
    max_links: int = 3,
    require_entity_overlap: bool = True,
) -> list[PageLink]:
    """Rank discovered links on crawled pages by relevance and shared entities with the query."""
    query_terms = {t.lower() for t in _TOKEN_RE.findall(query) if len(t) > 2}
    if not query_terms:
        return []

    core_terms = [t for t in extract_core_query_terms(query) if t not in _GENERIC_LINK_TERMS]
    if not core_terms:
        core_terms = extract_core_query_terms(query)
    min_entity_hits = (
        min(2, len(core_terms))
        if (require_entity_overlap and not internal_only and core_terms)
        else 1
    )

    scored: list[tuple[float, PageLink]] = []
    seen: set[str] = set()

    for page in pages:
        for link in page.links:
            if internal_only and not link.is_internal:
                continue
            if _LOW_VALUE_ANCHOR_RE.search(link.text) or is_boilerplate_snippet(link.text):
                continue
            clean_href = strip_url_query_params(link.url)
            canonical = clean_href.rstrip("/")
            if not canonical or canonical in visited_urls or canonical in seen:
                continue
            seen.add(canonical)

            text_lower = link.text.lower()
            path_lower = urlparse(clean_href).path.lower()
            combined = f"{text_lower} {path_lower}"
            if require_entity_overlap and core_terms:
                entity_hits = sum(1 for t in core_terms if t in combined)
                if entity_hits < min_entity_hits:
                    continue

            text_hits = sum(1 for t in query_terms if t in text_lower)
            path_hits = sum(1 for t in query_terms if t in path_lower)
            deep_bonus = sum(
                0.6
                for w in _DEEP_SIGNAL_WORDS
                if w in query_terms and (w in text_lower or w in path_lower)
            )
            score = (text_hits * 2.0) + (path_hits * 1.5) + deep_bonus
            if score >= 2.0:
                scored.append(
                    (score, PageLink(url=clean_href, text=link.text, is_internal=link.is_internal))
                )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [link for _, link in scored[:max_links]]


class WebCrawler:
    """Fetches web pages via Crawl4AI, direct async httpx, and optional Chromium JS rendering."""

    def __init__(
        self,
        *,
        crawl4ai_url: str | None = None,
        crawl4ai_api_token: str | None = None,
        timeout_seconds: float = 6.0,
        max_concurrency: int = 6,
        http_client: httpx.AsyncClient | None = None,
        skip_ssrf_check: bool = False,
        enable_browser_render: bool = True,
        browser_binary: str | None = None,
    ) -> None:
        self._crawl4ai_url = crawl4ai_url.rstrip("/") if crawl4ai_url else None
        self._crawl4ai_api_token = crawl4ai_api_token or ""
        self._timeout = timeout_seconds
        self._max_concurrency = max_concurrency
        self._http_client = http_client
        self._skip_ssrf_check = skip_ssrf_check
        self._enable_browser_render = enable_browser_render
        self._browser_binary = (
            browser_binary or shutil.which("chromium") or shutil.which("google-chrome")
        )

    async def crawl_urls_detailed(self, urls: list[str]) -> list[CrawlOutcome]:
        """Crawl a batch of URLs and return detailed outcomes (including failure reasons)."""
        if not urls:
            return []

        outcomes: list[CrawlOutcome] = []
        safe_urls: list[str] = []
        for raw_url in urls:
            url = raw_url.strip()
            if not url.startswith(("http://", "https://")):
                url = f"https://{url}"
            if not self._skip_ssrf_check:
                ok, reason = await validate_public_url(url)
                if not ok:
                    logger.warning("Blocked URL crawl (%s)", reason)
                    outcomes.append(CrawlOutcome(url=url, error_reason=f"ssrf_blocked: {reason}"))
                    continue
            safe_urls.append(url)

        if not safe_urls:
            return outcomes

        if self._crawl4ai_url:
            c4_outcomes = await self._crawl_via_crawl4ai(safe_urls)
            if any(o.ok for o in c4_outcomes):
                outcomes.extend(c4_outcomes)
                return outcomes
            logger.info("Crawl4AI returned no usable pages; falling back to direct async crawler")

        direct_outcomes = await self._crawl_direct(safe_urls)
        outcomes.extend(direct_outcomes)
        return outcomes

    async def crawl_urls(self, urls: list[str]) -> list[ExtractedPage]:
        """Convenience wrapper returning only successfully extracted pages."""
        outcomes = await self.crawl_urls_detailed(urls)
        return [o.page for o in outcomes if o.ok and o.page is not None]

    async def _render_js_dom(self, url: str) -> str | None:
        """Render an HTTP-200 JS-only SPA via local headless Chromium (never used on 403/WAF)."""
        if not self._enable_browser_render or not self._browser_binary:
            return None
        cmd = [
            self._browser_binary,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--virtual-time-budget=4000",
            "--dump-dom",
            url,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=12.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()
                return None
            if proc.returncode != 0 or not stdout:
                return None
            return stdout.decode("utf-8", errors="replace")
        except Exception as exc:
            logger.debug("Headless Chromium render unavailable: %s", type(exc).__name__)
            return None

    async def _crawl_via_crawl4ai(self, urls: list[str]) -> list[CrawlOutcome]:
        assert self._crawl4ai_url is not None
        endpoint = f"{self._crawl4ai_url}/crawl"
        headers = {"Content-Type": "application/json"}
        if self._crawl4ai_api_token:
            headers["Authorization"] = f"Bearer {self._crawl4ai_api_token}"

        payload: dict[str, Any] = {
            "urls": urls,
            "browser_config": {
                "type": "BrowserConfig",
                "params": {
                    "headless": True,
                    "light_mode": True,
                    "headers": {"type": "dict", "value": {}},
                    "extra_args": ["--no-sandbox", "--disable-gpu"],
                },
            },
            "crawler_config": {
                "type": "CrawlerRunConfig",
                "params": {
                    "cache_mode": "bypass",
                    "page_timeout": int(self._timeout * 1000),
                    "only_text": True,
                    "word_count_threshold": 30,
                    "exclude_all_images": True,
                    "markdown_generator": {
                        "type": "DefaultMarkdownGenerator",
                        "params": {
                            "options": {
                                "type": "dict",
                                "value": {"ignore_links": True, "body_width": 0},
                            },
                            "content_filter": {
                                "type": "PruningContentFilter",
                                "params": {
                                    "threshold": 0.45,
                                    "threshold_type": "fixed",
                                    "min_word_threshold": 20,
                                },
                            },
                        },
                    },
                },
            },
        }

        is_local = urlparse(self._crawl4ai_url).hostname in {"127.0.0.1", "localhost", "::1"}
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            trust_env=not is_local,
            timeout=httpx.Timeout(self._timeout * len(urls) + 15.0),
        )
        try:
            resp = await client.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Crawl4AI request failed: %s", type(exc).__name__)
            return []
        finally:
            if owns_client:
                await client.aclose()

        outcomes: list[CrawlOutcome] = []
        for item in data.get("results", []):
            if not isinstance(item, dict):
                continue
            item_url = str(item.get("url") or "")
            if item.get("success") is not True:
                outcomes.append(
                    CrawlOutcome(
                        url=item_url,
                        status_code=item.get("status_code"),
                        error_reason=str(item.get("error_message") or "crawl4ai_failed"),
                    )
                )
                continue
            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            title = str(metadata.get("title") or "")
            markdown_obj = item.get("markdown")
            markdown_text = ""
            if isinstance(markdown_obj, dict):
                markdown_text = str(
                    markdown_obj.get("fit_markdown") or markdown_obj.get("raw_markdown") or ""
                )
            elif isinstance(markdown_obj, str):
                markdown_text = markdown_obj

            links: list[PageLink] = []
            if item.get("html"):
                html_page = extract_html(item_url, str(item["html"]))
                links = html_page.links

            if markdown_text.strip():
                page = extract_markdown(item_url, markdown_text, title=title, links=links)
                outcomes.append(CrawlOutcome(url=item_url, page=page, status_code=200))
            elif item.get("html"):
                page = extract_html(item_url, str(item["html"]))
                outcomes.append(
                    CrawlOutcome(
                        url=item_url,
                        page=page if not page.blocked_reason else None,
                        status_code=200,
                        error_reason=page.blocked_reason,
                    )
                )

        return outcomes

    async def _crawl_direct(self, urls: list[str]) -> list[CrawlOutcome]:
        sem = asyncio.Semaphore(self._max_concurrency)
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(connect=3.5, read=self._timeout, write=3.5, pool=3.5),
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )

        async def _fetch_one(url: str) -> CrawlOutcome:
            async with sem:
                try:
                    async with client.stream("GET", url) as resp:
                        if resp.status_code in (401, 403, 429, 451):
                            return CrawlOutcome(
                                url=url,
                                status_code=resp.status_code,
                                error_reason=(
                                    f"HTTP {resp.status_code} (site blocks automated requests)"
                                ),
                            )
                        if resp.status_code >= 400:
                            return CrawlOutcome(
                                url=url,
                                status_code=resp.status_code,
                                error_reason=f"HTTP {resp.status_code}",
                            )

                        final_url = str(resp.url)
                        if not self._skip_ssrf_check:
                            ok, reason = await validate_public_url(final_url)
                            if not ok:
                                return CrawlOutcome(
                                    url=url,
                                    status_code=resp.status_code,
                                    error_reason=f"ssrf_redirect_blocked: {reason}",
                                )

                        content_type = resp.headers.get("content-type", "").lower()
                        allowed_types = (
                            "text/html",
                            "application/xhtml",
                            "text/plain",
                            "text/markdown",
                        )
                        if not any(ct in content_type for ct in allowed_types):
                            return CrawlOutcome(
                                url=final_url,
                                status_code=resp.status_code,
                                error_reason=f"unsupported_content_type ({content_type[:40]})",
                            )

                        chunks: list[bytes] = []
                        total = 0
                        async for part in resp.aiter_bytes():
                            total += len(part)
                            if total > MAX_RESPONSE_BYTES:
                                chunks.append(part[: MAX_RESPONSE_BYTES - (total - len(part))])
                                break
                            chunks.append(part)

                        raw_text = b"".join(chunks).decode(
                            resp.encoding or "utf-8", errors="replace"
                        )
                        if "text/plain" in content_type or "text/markdown" in content_type:
                            page = extract_markdown(final_url, raw_text)
                            return CrawlOutcome(url=final_url, page=page, status_code=200)

                        page = extract_html(final_url, raw_text)
                        if page.blocked_reason:
                            return CrawlOutcome(
                                url=final_url,
                                status_code=200,
                                error_reason=page.blocked_reason,
                            )

                        # HTTP 200 JS-only SPA: render DOM with local Chromium when available
                        via_browser = False
                        if page.looks_like_js_shell and self._http_client is None:
                            rendered_html = await self._render_js_dom(final_url)
                            if rendered_html:
                                rendered_page = extract_html(final_url, rendered_html)
                                if (
                                    not rendered_page.blocked_reason
                                    and rendered_page.word_count > page.word_count
                                ):
                                    page = rendered_page
                                    via_browser = True

                        if page.word_count < 12:
                            return CrawlOutcome(
                                url=final_url,
                                status_code=200,
                                error_reason="page_requires_javascript_or_empty",
                            )
                        return CrawlOutcome(
                            url=final_url,
                            page=page,
                            status_code=200,
                            via_browser=via_browser,
                        )
                except httpx.TimeoutException:
                    return CrawlOutcome(url=url, error_reason="request_timeout")
                except Exception as exc:
                    return CrawlOutcome(
                        url=url, error_reason=f"network_error ({type(exc).__name__})"
                    )

        try:
            return list(await asyncio.gather(*(_fetch_one(u) for u in urls)))
        finally:
            if owns_client:
                await client.aclose()
