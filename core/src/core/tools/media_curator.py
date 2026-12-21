"""Local Media Curator client & Agent Skill tools (`/media`).

Plugs into Local Agent Core cleanly through the unified `Tool` interface (`ToolSource.SKILL`)
without hardcoding external APIs into the core agent loop (AGENTS.md Rule #6).

Supports:
- Movies & TV shows (`flixhq`) and Anime (`curd`) search, seasons, episodes, poster art
- Watch History & Continue Watching (`/api/history`) for taste-aware recommendations
- My List (`/api/mylist`) viewing and one-click save/remove
- Local YouTube feed, channels, and watch history (`/api/feed`, `/api/channels`, `/api/watch`)
- Editorial guide discovery (e.g. Rotten Tomatoes Essential Sci-Fi) cached offline via Memorilla
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import time
from typing import Any, Literal
from urllib.parse import urlencode, urlparse

import httpx

from core.agent.events import RunEvent
from core.config import Settings
from core.memory.store import MemoryStore
from core.rag.crawler import WebCrawler
from core.rag.extractor import ExtractedPage
from core.rag.search import WebSearchClient
from core.schemas import MediaItem
from core.tools.base import ToolContext, ToolResult, ToolSource
from core.tools.native import build_tool_from_callable
from core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# Curated editorial guides (mirrors skills/media-curator/references/curated-guides.md)
EDITORIAL_GUIDES: dict[str, tuple[str, str]] = {
    "sci-fi": (
        "Essential Sci-Fi Movies of All Time (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/essential-sci-fi-movies-of-all-time/",
    ),
    "thriller": (
        "Best Thriller Movies of All Time (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/best-thriller-movies-of-all-time/",
    ),
    "action": (
        "Essential Action Movies (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/140-essential-action-movies-to-watch-now/",
    ),
    "horror": (
        "Best Horror Movies of All Time (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/best-horror-movies-of-all-time/",
    ),
    "comedy": (
        "Essential Comedy Movies (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/essential-comedy-movies/",
    ),
    "anime": (
        "Best Anime Series of All Time (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/best-anime-series-of-all-time/",
    ),
    "tv": (
        "Best TV Shows of All Time (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/best-tv-shows-of-all-time/",
    ),
    "movies": (
        "Best Movies of All Time (Rotten Tomatoes)",
        "https://editorial.rottentomatoes.com/guide/best-movies-of-all-time/",
    ),
}

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_TITLE_YEAR_RE = re.compile(
    r"^(?:#\s*\d+\s*[\.\):-]?\s*|\d{1,3}\s*[\.\):-]\s*)?(.+?)\s*\((\d{4}(?:[-–]\d{4})?)\)\s*(?:\d{1,3}%)?$"
)
_PERCENT_SUFFIX_RE = re.compile(r"\s+\d{1,3}%\s*$")
_BOLD_TITLE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]|\d{1,2}[\.\)])\s*\*{1,2}([^*\n]{2,68}?)\*{1,2}"
    r"(?:\s*\((\d{4}(?:[-–]\d{4})?)\))?(?:\s*[-–—:]\s*(.+))?$"
)
_PLAIN_NUM_TITLE_LINE_RE = re.compile(
    r"^\s*\d{1,2}[\.\)]\s*([A-Z0-9][^\n\-–—:|]{1,60}?)\s*\((\d{4}(?:[-–]\d{4})?)\)"
    r"(?:\s*[-–—:]\s*(.+))?$"
)
_HEADING_TITLE_RE = re.compile(
    r"^\s*#{2,4}\s*(?:\d{1,2}[\.\)]\s*)?\*{0,2}([^*\n]{2,68}?)\*{0,2}"
    r"(?:\s*\((\d{4}(?:[-–]\d{4})?)\))?\s*$"
)
_INLINE_BOLD_YEAR_RE = re.compile(r"\*\*([^*\n]{2,60}?)\*\*\s*\((\d{4}(?:[-–]\d{4})?)\)")
_SKIP_PROSE_TITLE_SUBSTRS = (
    "why watch",
    "summary",
    "recommendation",
    "verdict",
    "bonus",
    "note:",
    "source",
    "watch history",
    "my list",
    "continue watching",
    "youtube feed",
    "how to watch",
    "overview",
    "limitation",
)


def _clean_extracted_title(raw: str) -> str:
    cleaned = raw.strip(" -–—:|\"'()*#")
    cleaned = re.sub(r"^\d{1,2}[\.\)]\s*", "", cleaned).strip()
    cleaned = re.sub(r"\s*\(\d{4}(?:[-–]\d{4})?\)\s*$", "", cleaned).strip()
    return cleaned


def extract_recommended_entries_from_prose(
    text: str, *, max_titles: int = 8
) -> list[tuple[str, str | None, str]]:
    """Extract `(title, year, description)` entries from model Markdown lists/headings/tables."""
    found: list[tuple[str, str | None, str]] = []
    seen: set[str] = set()

    def _try_add(raw_title: str, year: str | None, desc: str = "") -> None:
        title = _clean_extracted_title(raw_title)
        if len(title) < 2 or len(title) > 65:
            return
        lower = title.lower()
        if any(skip in lower for skip in _SKIP_PROSE_TITLE_SUBSTRS):
            return
        key = _norm_title_key(title)
        if not key or key in seen:
            return
        seen.add(key)
        clean_desc = re.sub(r"\[(\d+)\]", "", desc).replace("**", "").strip(" -–—:")
        if len(clean_desc) > 200:
            clean_desc = clean_desc[:197].rstrip() + "..."
        found.append((title, year, clean_desc))

    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if len(found) >= max_titles:
            break
        s = line.strip()
        if not s:
            continue

        m = _BOLD_TITLE_LINE_RE.match(s)
        if m:
            _try_add(m.group(1), m.group(2), m.group(3) or "")
            continue

        m2 = _PLAIN_NUM_TITLE_LINE_RE.match(s)
        if m2:
            _try_add(m2.group(1), m2.group(2), m2.group(3) or "")
            continue

        m3 = _HEADING_TITLE_RE.match(s)
        if m3 and (m3.group(2) or re.match(r"^\s*#{2,4}\s*\d{1,2}[\.\)]", s)):
            next_desc = ""
            if idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if nxt and not nxt.startswith(("#", "|", "-", "*")):
                    next_desc = nxt
            _try_add(m3.group(1), m3.group(2), next_desc)
            continue

        # Markdown table row: | **Title** | 2017 | Description |
        if s.startswith("|") and s.endswith("|") and "---" not in s:
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) >= 2 and cells[0].lower() not in ("title", "movie", "show", "anime", "#"):
                first = cells[1] if (cells[0].isdigit() and len(cells) >= 3) else cells[0]
                rest = cells[2:] if (cells[0].isdigit() and len(cells) >= 3) else cells[1:]
                yr_m = re.search(r"\b((?:19|20)\d{2})\b", " ".join(rest[:2]))
                desc_cell = next(
                    (c for c in rest if len(c) >= 12 and not re.fullmatch(r"\d{4}", c)), ""
                )
                if "**" in first or yr_m:
                    _try_add(first, yr_m.group(1) if yr_m else None, desc_cell)

    # Fallback: inline bold titles with years (e.g. "start with **Blade Runner 2049** (2017)")
    if not found:
        for m4 in _INLINE_BOLD_YEAR_RE.finditer(text):
            _try_add(m4.group(1), m4.group(2), "")
            if len(found) >= max_titles:
                break

    return found


def extract_recommended_titles_from_prose(text: str, *, max_titles: int = 6) -> list[str]:
    """Extract clean recommended movie/show/anime titles from Markdown prose."""
    return [t for t, _, _ in extract_recommended_entries_from_prose(text, max_titles=max_titles)]


def _format_duration_label(seconds: int | float | None) -> str | None:
    if not seconds or seconds <= 0:
        return None
    total = int(seconds)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def _norm_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _extract_candidate_titles_from_text(
    *,
    outline: list[str],
    text: str,
    max_titles: int = 18,
) -> list[tuple[str, str | None]]:
    """Extract clean `(title, year)` pairs from Rotten Tomatoes / editorial movie & anime guides."""
    found: list[tuple[str, str | None]] = []
    seen: set[str] = set()

    def _try_add(raw_title: str, year: str | None) -> None:
        cleaned = _PERCENT_SUFFIX_RE.sub("", raw_title).strip(" -–—:|•*#\"'")
        cleaned = re.sub(r"^\d{1,3}\s*[\.\):-]\s*", "", cleaned).strip()
        if len(cleaned) < 2 or len(cleaned) > 75:
            return
        lower = cleaned.lower()
        if any(
            skip in lower
            for skip in (
                "rotten tomatoes",
                "essential",
                "best movies",
                "best tv",
                "best anime",
                "guide",
                "critics consensus",
                "starring:",
                "directed by:",
                "synopsis",
                "where to watch",
                "outline",
                "key links",
            )
        ):
            return
        key = _norm_title_key(cleaned)
        if not key or key in seen:
            return
        seen.add(key)
        found.append((cleaned, year))

    # 1. Prefer structured section headings / outline first (e.g. "1. Arrival (2016) 94%")
    for heading in outline:
        m = _TITLE_YEAR_RE.match(heading.strip())
        if m:
            _try_add(m.group(1), m.group(2))
        elif len(heading.strip()) <= 65 and not heading.strip().endswith("?"):
            _try_add(heading.strip(), None)
        if len(found) >= max_titles:
            return found

    # 2. Scan lines for "Title (YYYY)" patterns (common on Rotten Tomatoes & listicles)
    for line in text.splitlines():
        s = line.strip()
        if not s or len(s) > 100:
            continue
        m = _TITLE_YEAR_RE.match(s)
        if m:
            _try_add(m.group(1), m.group(2))
            if len(found) >= max_titles:
                return found

    return found


def _pick_editorial_guide(query: str, media_type: str) -> tuple[str, str] | None:
    lower = query.lower()
    if any(
        k in lower for k in ("sci-fi", "scifi", "sci fi", "science fiction", "space", "cyberpunk")
    ):
        return EDITORIAL_GUIDES["sci-fi"]
    if media_type == "anime" or "anime" in lower:
        return EDITORIAL_GUIDES["anime"]
    if any(k in lower for k in ("thriller", "suspense", "mystery", "noir")):
        return EDITORIAL_GUIDES["thriller"]
    if any(k in lower for k in ("action", "heist", "martial arts", "spy")):
        return EDITORIAL_GUIDES["action"]
    if any(k in lower for k in ("horror", "scary", "slasher", "supernatural")):
        return EDITORIAL_GUIDES["horror"]
    if any(k in lower for k in ("comedy", "funny", "sitcom", "laugh")):
        return EDITORIAL_GUIDES["comedy"]
    if media_type == "tv" or any(k in lower for k in ("tv show", "tv series", "series", "shows")):
        return EDITORIAL_GUIDES["tv"]
    if any(
        k in lower
        for k in ("essential", "classic", "greatest", "top ", "best ", "recommend", "watch")
    ):
        return EDITORIAL_GUIDES["movies"]
    return None


_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


class MediaCuratorClient:
    """Async pooled HTTP client for the user's locally hosted Media Curator."""

    def __init__(
        self,
        base_url: str = "http://100.68.238.45:3000",
        *,
        timeout_seconds: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._http_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        # 5-minute in-memory TTL cache for fast repeat poster/catalog lookups
        self._search_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}

    @property
    def base_url(self) -> str:
        return self._base_url

    def _is_local(self) -> bool:
        host = (urlparse(self._base_url).hostname or "").lower()
        if host in {"127.0.0.1", "localhost", "::1"}:
            return True
        try:
            ip = ipaddress.ip_address(host)
            return bool(
                ip.is_loopback
                or ip.is_private
                or ip.is_link_local
                or (isinstance(ip, ipaddress.IPv4Address) and ip in _TAILSCALE_CGNAT)
            )
        except ValueError:
            return False

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is not None:
            return self._http_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                trust_env=not self._is_local(),
                timeout=httpx.Timeout(self._timeout),
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            )
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self._base_url}{path}"
        client = self._get_client()
        resp = await client.request(method, url, params=params, json=json_body)
        resp.raise_for_status()
        return resp.json()

    async def search(
        self, query: str, *, provider: Literal["flixhq", "curd"] = "flixhq"
    ) -> list[dict[str, Any]]:
        cache_key = (provider, query.strip().lower())
        cached = self._search_cache.get(cache_key)
        now = time.monotonic()
        if cached is not None and (now - cached[0]) < 300.0:
            return cached[1]
        data = await self._request_json(
            "GET", "/api/media/search", params={"q": query, "provider": provider}
        )
        results = data.get("results") if isinstance(data, dict) else None
        out = results if isinstance(results, list) else []
        if out:
            if len(self._search_cache) >= 256:
                self._search_cache.clear()
            self._search_cache[cache_key] = (now, out)
        return out

    async def seasons(self, url: str, *, provider: str = "flixhq") -> list[int]:
        data = await self._request_json(
            "GET", "/api/media/seasons", params={"url": url, "provider": provider}
        )
        seasons = data.get("seasons") if isinstance(data, dict) else None
        return [int(s) for s in seasons] if isinstance(seasons, list) else []

    async def episodes(
        self, url: str, *, season: int = 1, provider: str = "flixhq"
    ) -> list[dict[str, Any]]:
        data = await self._request_json(
            "GET",
            "/api/media/episodes",
            params={"url": url, "season": season, "provider": provider},
        )
        eps = data.get("episodes") if isinstance(data, dict) else None
        return eps if isinstance(eps, list) else []

    async def history(self, *, media_type: str = "all", limit: int = 40) -> dict[str, Any]:
        data = await self._request_json(
            "GET",
            "/api/history",
            params={"type": media_type, "limit": min(max(limit, 1), 100)},
        )
        return data if isinstance(data, dict) else {}

    async def title_history(self, url: str, *, provider: str = "flixhq") -> dict[str, Any]:
        data = await self._request_json(
            "GET", "/api/history", params={"url": url, "provider": provider}
        )
        return data if isinstance(data, dict) else {}

    async def mylist(self, *, media_type: str = "all") -> list[dict[str, Any]]:
        data = await self._request_json("GET", "/api/mylist", params={"type": media_type})
        items = data.get("items") if isinstance(data, dict) else None
        return items if isinstance(items, list) else []

    async def add_to_mylist(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = await self._request_json("POST", "/api/mylist", json_body=payload)
        return data if isinstance(data, dict) else {"inMyList": True}

    async def remove_from_mylist(
        self, *, media_id: str | None = None, url: str | None = None, provider: str = "flixhq"
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if media_id:
            params["mediaId"] = media_id
        elif url:
            params["url"] = url
            params["provider"] = provider
        data = await self._request_json("DELETE", "/api/mylist", params=params)
        return data if isinstance(data, dict) else {"inMyList": False}

    async def youtube_feed(self) -> list[dict[str, Any]]:
        data = await self._request_json("GET", "/api/feed")
        return data if isinstance(data, list) else []

    async def youtube_channels(self) -> list[dict[str, Any]]:
        data = await self._request_json("GET", "/api/channels")
        return data if isinstance(data, list) else []

    async def youtube_watch_history(self) -> list[dict[str, Any]]:
        data = await self._request_json("GET", "/api/watch")
        return data if isinstance(data, list) else []


def build_media_watch_url(
    base_url: str,
    *,
    media_url: str,
    title: str,
    media_type: str,
    provider: str,
    image: str | None = None,
    year: str | None = None,
    quality: str | None = None,
) -> str:
    """Build a direct local Media Curator `/watch/media?...` deep link for a title."""
    root = base_url.rstrip("/")
    cleaned_url = media_url.strip()
    if not cleaned_url:
        return root
    params: list[tuple[str, str]] = [
        ("url", cleaned_url),
        ("title", title.strip()),
        ("type", media_type),
        ("provider", provider),
    ]
    if image:
        params.append(("image", str(image).strip()))
    if year:
        params.append(("year", str(year).strip()))
    if quality:
        params.append(("quality", str(quality).strip()))
    return f"{root}/watch/media?{urlencode(params)}"


def _to_media_item_from_search(
    raw: dict[str, Any],
    *,
    provider: str,
    base_url: str,
    watched_keys: set[str],
    mylist_keys: set[str],
) -> MediaItem:
    title = str(raw.get("title") or "Untitled").strip()
    mtype_raw = str(
        raw.get("mediaType") or raw.get("type") or ("anime" if provider == "curd" else "movie")
    ).lower()
    mtype: Literal["movie", "tv", "anime", "video"] = (
        mtype_raw if mtype_raw in ("movie", "tv", "anime", "video") else "movie"  # type: ignore[assignment]
    )
    year = str(raw["year"]) if raw.get("year") else None
    quality = str(raw["quality"]) if raw.get("quality") else None
    url = str(raw.get("url") or "").strip()
    image_str = str(raw["image"]) if raw.get("image") else None
    key = _norm_title_key(title)
    is_watched = key in watched_keys
    in_list = key in mylist_keys

    badge: str | None = (
        "WATCHED" if is_watched else (quality or ("ANIME" if mtype == "anime" else None))
    )
    secondary: str | None = "MY LIST" if in_list else None
    type_label = {"movie": "Movie", "tv": "TV Show", "anime": "Anime", "video": "Video"}[mtype]
    subtitle = f"{type_label} · {year}" if year else type_label
    open_url = build_media_watch_url(
        base_url,
        media_url=url,
        title=title,
        media_type=mtype,
        provider=provider,
        image=image_str,
        year=year,
        quality=quality,
    )

    return MediaItem(
        title=title,
        media_type=mtype,
        url=url,
        open_url=open_url,
        image=image_str,
        year=year,
        quality=quality,
        provider=provider,
        subtitle=subtitle,
        badge=badge,
        secondary_badge=secondary,
        watched=is_watched,
        in_my_list=in_list,
    )


def _to_media_item_from_history(raw: dict[str, Any], *, base_url: str) -> MediaItem:
    media = raw.get("media") if isinstance(raw.get("media"), dict) else raw
    title = str(media.get("title") or raw.get("title") or "Untitled").strip()
    mtype_raw = str(
        media.get("type") or media.get("mediaType") or raw.get("type") or "movie"
    ).lower()
    mtype: Literal["movie", "tv", "anime", "video"] = (
        mtype_raw if mtype_raw in ("movie", "tv", "anime", "video") else "movie"  # type: ignore[assignment]
    )
    year = str(media.get("year") or raw.get("year") or "") or None
    quality = str(media.get("quality") or raw.get("quality") or "") or None
    provider = str(
        media.get("provider") or raw.get("provider") or ("curd" if mtype == "anime" else "flixhq")
    )
    url = str(media.get("url") or raw.get("url") or "")
    image = media.get("image") or raw.get("image")
    completed = bool(raw.get("completed"))
    progress = raw.get("progress")
    duration = raw.get("duration")
    pct: int | None = None
    if isinstance(progress, (int, float)) and isinstance(duration, (int, float)) and duration > 0:
        pct = min(100, max(0, int(round((progress / duration) * 100))))
    elif completed:
        pct = 100

    ep = raw.get("episode") if isinstance(raw.get("episode"), dict) else None
    ep_badge: str | None = None
    subtitle = f"{ {'movie': 'Movie', 'tv': 'TV', 'anime': 'Anime', 'video': 'Video'}[mtype] }"
    if year:
        subtitle += f" · {year}"
    if ep:
        s_num = ep.get("season")
        e_num = ep.get("episode")
        if s_num is not None and e_num is not None:
            ep_badge = f"S{s_num} E{e_num}"
        ep_title = str(ep.get("title") or "").strip()
        if ep_title:
            subtitle = f"Eps {e_num}: {ep_title}" if e_num is not None else ep_title

    badge = "WATCHED" if completed else (ep_badge or quality)
    secondary = (
        ep_badge if (completed and ep_badge) else ("MY LIST" if raw.get("inMyList") else None)
    )

    image_str = str(image) if image else None
    open_url = build_media_watch_url(
        base_url,
        media_url=url,
        title=title,
        media_type=mtype,
        provider=provider,
        image=image_str,
        year=year,
        quality=quality,
    )

    return MediaItem(
        title=title,
        media_type=mtype,
        url=url,
        open_url=open_url,
        image=image_str,
        year=year,
        quality=quality,
        provider=provider,
        subtitle=subtitle,
        badge=badge,
        secondary_badge=secondary,
        watched=completed,
        in_my_list=bool(raw.get("inMyList")),
        progress_percent=pct,
        duration_label=_format_duration_label(duration),
        media_id=str(media.get("id") or raw.get("mediaId") or "") or None,
    )


def _to_media_item_from_youtube(raw: dict[str, Any]) -> MediaItem:
    video = raw.get("video") if isinstance(raw.get("video"), dict) else raw
    channel_obj = video.get("channel") if isinstance(video.get("channel"), dict) else {}
    channel_name = str(channel_obj.get("name") or video.get("channelName") or "YouTube").strip()
    title = str(video.get("title") or "Untitled Video").strip()
    vid = str(video.get("youtubeId") or video.get("videoId") or video.get("id") or "").strip()
    url = str(video.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")).strip()
    thumb = (
        video.get("thumbnail")
        or video.get("image")
        or (f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg" if vid and len(vid) == 11 else None)
    )
    pub = str(video.get("publishedAt") or "")[:10] or None
    subtitle = f"{channel_name} · {pub}" if pub else channel_name
    return MediaItem(
        title=title,
        media_type="video",
        url=url,
        open_url=url,
        image=str(thumb) if thumb else None,
        provider="youtube",
        subtitle=subtitle,
        badge="YOUTUBE",
        channel=channel_name,
        published_at=pub,
        watched=bool(raw.get("completed")),
    )


def register_media_curator_tools(
    registry: ToolRegistry,
    *,
    settings: Settings,
    memory_store: MemoryStore | None = None,
    crawler: WebCrawler | None = None,
    search_client: WebSearchClient | None = None,
    media_client: MediaCuratorClient | None = None,
) -> MediaCuratorClient:
    """Register the `media-curator` Agent Skill tools onto the unified ToolRegistry."""
    client = media_client or MediaCuratorClient(
        base_url=settings.media_curator_url,
        timeout_seconds=settings.media_curator_timeout_seconds,
    )
    web_crawler = crawler or WebCrawler(
        crawl4ai_url=settings.crawl4ai_url,
        crawl4ai_api_token=settings.crawl4ai_api_token,
        timeout_seconds=settings.web_fetch_timeout_seconds,
    )
    web_search_client = search_client or WebSearchClient(
        searxng_url=settings.searxng_url,
        searxng_api_token=settings.searxng_api_token,
        searxng_method=settings.searxng_method,
        timeout_seconds=settings.web_fetch_timeout_seconds,
        max_retries=settings.search_max_retries,
        exclude_domains=settings.web_exclude_domains,
    )

    async def _load_editorial_page(url: str, *, incognito: bool = False) -> ExtractedPage | None:
        # 1. Instant local Memorilla archive check (<3ms, skipped in Incognito)
        if not incognito and memory_store is not None and settings.memory_enabled:
            archived = await memory_store.get_offline_web_page(url)
            if archived is not None:
                doc, md_text = archived
                outline = [
                    line.lstrip("# ").strip()
                    for line in md_text.splitlines()
                    if line.startswith(("## ", "### "))
                ]
                return ExtractedPage(
                    url=doc.source_ref or url,
                    domain=str(doc.metadata.get("domain") or urlparse(url).hostname or ""),
                    title=doc.title,
                    published_at=doc.metadata.get("published_at"),
                    text=md_text,
                    outline=outline,
                    word_count=int(doc.metadata.get("word_count") or len(md_text.split())),
                )
        # 2. Live crawl (& archive to Memorilla only when not Incognito)
        outcomes = await web_crawler.crawl_urls_detailed([url])
        if outcomes and outcomes[0].ok and outcomes[0].page is not None:
            page = outcomes[0].page
            if (
                not incognito
                and memory_store is not None
                and settings.memory_enabled
                and page.word_count >= 25
            ):
                try:
                    await memory_store.archive_web_page(page)
                except Exception as exc:
                    logger.warning("Media editorial archive skipped (%s)", type(exc).__name__)
            return page
        return None

    async def _safe_user_library() -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool
    ]:
        """Fetch Watch History + My List concurrently; never crash if Media Curator is offline."""
        try:
            hist_res, mylist_res = await asyncio.gather(
                client.history(media_type="all", limit=40),
                client.mylist(media_type="all"),
            )
            cw = hist_res.get("continueWatching") or []
            hist = hist_res.get("history") or []
            return cw, hist, mylist_res, True
        except Exception as exc:
            logger.info(
                "Local Media Curator unreachable at %s (%s)", client.base_url, type(exc).__name__
            )
            return [], [], [], False

    async def media_curate(
        query: str,
        media_type: Literal["auto", "movie", "tv", "anime", "youtube"] = "auto",
        titles: list[str] | None = None,
        shelf_title: str | None = None,
        descriptions: dict[str, str] | None = None,
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Curate personalized movie, TV show, anime, or YouTube recommendations with poster cards
        via your local Media Curator (watch history, My List, flixhq/curd artwork, YouTube feed)
        and editorial guides like Rotten Tomatoes.
        :param query: Genre, mood, editorial URL, or 'continue watching' / 'youtube feed'
        :param media_type: Optional filter: auto, movie, tv, anime, or youtube
        :param titles: Optional list of 4-8 specific titles to fetch posters & availability for
        :param shelf_title: Optional custom heading for the rendered poster shelf
        :param descriptions: Optional mapping of title -> short why-watch hook for card list view
        """
        cleaned = query.strip() or "recommend what I should watch next"
        lower = cleaned.lower()
        call_id = ctx.valves.get("_call_id", "media_curate") if ctx else "media_curate"
        incognito = bool(ctx and ctx.valves.get("_incognito"))

        desc_by_key: dict[str, str] = {
            _norm_title_key(k): str(v).strip()[:200]
            for k, v in (descriptions or {}).items()
            if k and v
        }

        # Normalize explicit model-supplied recommendation titles (instant poster enrichment!)
        explicit_titles: list[tuple[str, str | None]] = []
        if titles:
            seen_t: set[str] = set()
            for raw_t in titles[:10]:
                t_str = str(raw_t or "").strip(" -–—:|•*#\"'")
                if not t_str:
                    continue
                # Support inline "Title (2017) — description" passed by model
                inline_desc = ""
                for sep in (" — ", " – ", " - "):
                    if sep in t_str:
                        left, right = t_str.split(sep, 1)
                        if len(left.strip()) >= 2 and len(right.strip()) >= 8:
                            t_str = left.strip()
                            inline_desc = right.strip()[:200]
                            break
                m_yr = _TITLE_YEAR_RE.match(t_str)
                t_name = m_yr.group(1).strip() if m_yr else t_str
                t_yr = m_yr.group(2) if m_yr else None
                key = _norm_title_key(t_name)
                if key and key not in seen_t:
                    seen_t.add(key)
                    explicit_titles.append((t_name, t_yr))
                    if inline_desc and key not in desc_by_key:
                        desc_by_key[key] = inline_desc

        if ctx:
            await ctx.emit(
                RunEvent.tool_status(
                    id=call_id,
                    description="Checking your local Media Curator & watch history...",
                    done=False,
                )
            )

        # Infer media_type if auto
        eff_type = media_type
        if eff_type == "auto":
            if any(k in lower for k in ("youtube", "video feed", "channels", "videos", "creator")):
                eff_type = "youtube"
            elif "anime" in lower:
                eff_type = "anime"
            elif any(k in lower for k in ("tv show", "tv series", "series", "shows", "episodes")):
                eff_type = "tv"
            elif any(
                k in lower for k in ("movie", "movies", "film", "films", "sci-fi", "thriller")
            ):
                eff_type = "movie"

        # 1. YouTube Feed & Channels mode
        if eff_type == "youtube":
            try:
                feed, channels, watch_ev = await asyncio.gather(
                    client.youtube_feed(),
                    client.youtube_channels(),
                    client.youtube_watch_history(),
                )
            except Exception as exc:
                return ToolResult(
                    ok=False,
                    content=(
                        f"Could not reach local Media Curator at {client.base_url} "
                        f"({type(exc).__name__}). Start your local Media Curator on port 3000."
                    ),
                    error="media_curator_unreachable",
                )

            yt_cards = [_to_media_item_from_youtube(v) for v in feed[:12]]
            if ctx and yt_cards:
                await ctx.emit(
                    RunEvent.media(shelf_title="YouTube Feed", items=yt_cards, layout="shelf")
                )
                await ctx.emit(
                    RunEvent.tool_status(
                        id=call_id,
                        description=(
                            f"Loaded {len(yt_cards)} YouTube video(s) from "
                            f"{len(channels)} channel(s)."
                        ),
                        done=True,
                    )
                )
            lines = [
                (
                    f"Local YouTube Feed ({len(feed)} videos across "
                    f"{len(channels)} subscribed channels):"
                ),
                "",
            ]
            if channels:
                ch_names = [str(c.get("name") or "") for c in channels[:15] if c.get("name")]
                lines.append("Subscribed Channels: " + ", ".join(ch_names))
                lines.append("")
            for idx, item in enumerate(yt_cards[:10], 1):
                lines.append(f"{idx}. **{item.title}** — {item.subtitle} ({item.url})")
            if watch_ev:
                recent_w = [
                    str((w.get("video") or {}).get("title") or "")
                    for w in watch_ev[:5]
                    if isinstance(w, dict)
                ]
                recent_w = [t for t in recent_w if t]
                if recent_w:
                    lines.append("")
                    lines.append("Recently Watched Videos: " + "; ".join(recent_w))
            return ToolResult(ok=True, content="\n".join(lines).strip())

        # 2. Decide editorial guide URL up front so library fetch & guide load run IN PARALLEL!
        wants_cw = any(
            k in lower
            for k in (
                "continue watching",
                "watch history",
                "what have i watched",
                "recently watched",
            )
        )
        wants_mylist = any(
            k in lower for k in ("my list", "watchlist", "saved movies", "saved shows")
        )
        explicit_urls = [u.rstrip(".,;:!?") for u in _URL_RE.findall(cleaned)]
        guide_url: str | None = explicit_urls[0] if explicit_urls else None
        guide_label: str | None = None
        if guide_url is None and not explicit_titles and not wants_cw and not wants_mylist:
            picked = _pick_editorial_guide(cleaned, eff_type)
            if picked is not None:
                guide_label, guide_url = picked

        editorial_page: ExtractedPage | None = None
        if guide_url and not explicit_titles:
            if ctx:
                await ctx.emit(
                    RunEvent.tool_status(
                        id=call_id,
                        description=(
                            f"Loading watch history & guide ({urlparse(guide_url).hostname})..."
                        ),
                        done=False,
                    )
                )
            (
                (continue_watching, watch_history, mylist_items, curator_online),
                editorial_page,
            ) = await asyncio.gather(
                _safe_user_library(), _load_editorial_page(guide_url, incognito=incognito)
            )
        else:
            (
                continue_watching,
                watch_history,
                mylist_items,
                curator_online,
            ) = await _safe_user_library()

        watched_keys = {
            _norm_title_key(str((h.get("media") or h).get("title") or ""))
            for h in (*continue_watching, *watch_history)
            if isinstance(h, dict)
        }
        completed_keys = {
            _norm_title_key(str((h.get("media") or h).get("title") or ""))
            for h in (*continue_watching, *watch_history)
            if isinstance(h, dict) and h.get("completed")
        }
        mylist_keys = {
            _norm_title_key(str((m.get("media") or m).get("title") or ""))
            for m in mylist_items
            if isinstance(m, dict)
        }

        if wants_cw and curator_online:
            cards = [
                _to_media_item_from_history(h, base_url=client.base_url)
                for h in (continue_watching or watch_history)[:12]
            ]
            if ctx and cards:
                await ctx.emit(
                    RunEvent.media(shelf_title="Continue Watching", items=cards, layout="shelf")
                )
                await ctx.emit(
                    RunEvent.tool_status(
                        id=call_id,
                        description=f"Loaded {len(cards)} item(s) from Continue Watching.",
                        done=True,
                    )
                )
            lines = ["Continue Watching & Watch History:", ""]
            for idx, c in enumerate(cards, 1):
                st = (
                    "WATCHED"
                    if c.watched
                    else (
                        f"{c.progress_percent}% watched"
                        if c.progress_percent is not None
                        else "In progress"
                    )
                )
                lines.append(f"{idx}. **{c.title}** ({c.subtitle}) — {st}")
            return ToolResult(ok=True, content="\n".join(lines))

        if (
            wants_mylist
            and not any(k in lower for k in ("add ", "remove ", "delete "))
            and curator_online
        ):
            cards = [
                _to_media_item_from_history({**m, "inMyList": True}, base_url=client.base_url)
                for m in mylist_items[:12]
            ]
            if ctx and cards:
                await ctx.emit(RunEvent.media(shelf_title="My List", items=cards, layout="shelf"))
                await ctx.emit(
                    RunEvent.tool_status(
                        id=call_id,
                        description=f"Loaded {len(cards)} saved title(s) from My List.",
                        done=True,
                    )
                )
            lines = [f"Your Saved My List ({len(mylist_items)} titles):", ""]
            for idx, c in enumerate(cards, 1):
                lines.append(f"{idx}. **{c.title}** ({c.subtitle})")
            return ToolResult(ok=True, content="\n".join(lines))

        # 3. Candidate title selection: model-supplied `titles` (fast path!) OR editorial guide
        candidate_titles: list[tuple[str, str | None]] = list(explicit_titles)
        if not candidate_titles and editorial_page is not None:
            candidate_titles = _extract_candidate_titles_from_text(
                outline=editorial_page.outline,
                text=editorial_page.text,
                max_titles=18,
            )
            if ctx:
                await ctx.emit(
                    RunEvent.citation(
                        title=editorial_page.title or guide_label or (guide_url or ""),
                        source=editorial_page.url,
                        snippet=editorial_page.text[:240],
                    )
                )

        provider: Literal["flixhq", "curd"] = "curd" if eff_type == "anime" else "flixhq"
        fallback_mtype: Literal["movie", "tv", "anime", "video"] = (
            "anime" if eff_type == "anime" else ("tv" if eff_type == "tv" else "movie")
        )

        # Fast direct Media Curator search path: when the user searches a specific title/keyword
        # (no editorial guide, no pasted URL, no explicit titles), query Media Curator directly
        # first (skipping slow SearXNG!) and return ALL matching options in a shelf!
        direct_search_cards: list[MediaItem] = []
        search_term_clean = ""
        if curator_online and not explicit_titles and not explicit_urls and editorial_page is None:
            search_term_clean = re.sub(
                r"\b(recommend|movies?|shows?|tv|anime|watch|find|search|like|similar\s+to)\b",
                " ",
                cleaned,
                flags=re.IGNORECASE,
            )
            search_term_clean = re.sub(r"\s+", " ", search_term_clean).strip() or cleaned
            try:
                direct_hits = await client.search(search_term_clean, provider=provider)
                direct_search_cards = [
                    _to_media_item_from_search(
                        r,
                        provider=provider,
                        base_url=client.base_url,
                        watched_keys=watched_keys,
                        mylist_keys=mylist_keys,
                    )
                    for r in direct_hits[:30]
                ]
            except Exception:
                direct_search_cards = []

        # Live web RAG supplement ONLY when neither direct Media Curator nor editorial guide hit
        rag_web_snippets: list[tuple[str, str, str]] = []
        if (
            not direct_search_cards
            and len(candidate_titles) < 4
            and not explicit_urls
            and not explicit_titles
        ):
            search_hits = await web_search_client.search(
                f"{cleaned} best list rotten tomatoes",
                max_results=5,
                safesearch=0 if incognito else None,
            )
            for sh in search_hits[:4]:
                rag_web_snippets.append((sh.title, sh.url, sh.snippet[:240]))
            if search_hits and ctx:
                for sh in search_hits[:2]:
                    await ctx.emit(
                        RunEvent.citation(title=sh.title, source=sh.url, snippet=sh.snippet[:220])
                    )

        # Filter out already completed titles unless user specifically asked for them
        unwatched_candidates = [
            (t, y) for (t, y) in candidate_titles if _norm_title_key(t) not in completed_keys
        ]
        if not unwatched_candidates:
            unwatched_candidates = candidate_titles

        fallback_open = (
            editorial_page.url
            if editorial_page is not None
            else (rag_web_snippets[0][1] if rag_web_snippets else client.base_url)
        )
        enriched_cards: list[MediaItem] = list(direct_search_cards)

        def _fallback_card(title: str, year: str | None) -> MediaItem:
            key = _norm_title_key(title)
            type_label = {"movie": "Movie", "tv": "TV Show", "anime": "Anime", "video": "Video"}[
                fallback_mtype
            ]
            sub = f"{type_label} · {year}" if year else type_label
            is_w = key in watched_keys
            in_ml = key in mylist_keys
            badge = "WATCHED" if is_w else type_label.upper()
            return MediaItem(
                title=title,
                media_type=fallback_mtype,
                url="",
                open_url=fallback_open,
                image=None,
                year=year,
                quality=None,
                provider=provider,
                subtitle=sub,
                description=desc_by_key.get(key, ""),
                badge=badge,
                secondary_badge="MY LIST" if in_ml else None,
                watched=is_w,
                in_my_list=in_ml,
            )

        if curator_online and not enriched_cards:
            if ctx:
                await ctx.emit(
                    RunEvent.tool_status(
                        id=call_id,
                        description=(
                            f"Fetching artwork & availability from local Media Curator "
                            f"({provider})..."
                        ),
                        done=False,
                    )
                )

            if unwatched_candidates:
                # Parallel search top 10 curated picks in local Media Curator for poster art!
                top_picks = unwatched_candidates[:10]

                async def _lookup_pick(title: str, year: str | None) -> MediaItem | None:
                    key = _norm_title_key(title)
                    try:
                        res = await client.search(title, provider=provider)
                        if not res:
                            return _fallback_card(title, year) if explicit_titles else None
                        # Prefer exact year match if available
                        chosen = res[0]
                        if year:
                            for r in res[:4]:
                                if str(r.get("year") or "") == year[:4]:
                                    chosen = r
                                    break
                        card = _to_media_item_from_search(
                            chosen,
                            provider=provider,
                            base_url=client.base_url,
                            watched_keys=watched_keys,
                            mylist_keys=mylist_keys,
                        )
                        desc = desc_by_key.get(key) or desc_by_key.get(_norm_title_key(card.title))
                        if desc:
                            card = card.model_copy(update={"description": desc})
                        return card
                    except Exception:
                        return _fallback_card(title, year) if explicit_titles else None

                lookup_results = await asyncio.gather(*(_lookup_pick(t, y) for t, y in top_picks))
                enriched_cards = [c for c in lookup_results if c is not None]

            # Fallback direct search if editorial lookups were empty -> return ALL options!
            if not enriched_cards:
                search_term = re.sub(
                    r"\b(recommend|movies?|shows?|tv|anime|watch|find|search|like|similar\s+to)\b",
                    " ",
                    cleaned,
                    flags=re.IGNORECASE,
                )
                search_term = re.sub(r"\s+", " ", search_term).strip() or cleaned
                try:
                    direct_res = await client.search(search_term, provider=provider)
                    enriched_cards = [
                        _to_media_item_from_search(
                            r,
                            provider=provider,
                            base_url=client.base_url,
                            watched_keys=watched_keys,
                            mylist_keys=mylist_keys,
                        )
                        for r in direct_res[:30]
                    ]
                except Exception:
                    pass
        elif not curator_online and unwatched_candidates:
            # Local Media Curator offline: still render guaranteed structured media cards!
            enriched_cards = [_fallback_card(t, y) for t, y in unwatched_candidates[:10]]

        resolved_shelf_title = (
            shelf_title.strip()
            if (shelf_title and shelf_title.strip())
            else (
                f"Results: {search_term_clean}"
                if direct_search_cards and search_term_clean
                else (
                    "Anime Picks For You"
                    if eff_type == "anime"
                    else ("TV Shows For You" if eff_type == "tv" else "Recommended For You")
                )
            )
        )
        if ctx and enriched_cards:
            await ctx.emit(
                RunEvent.media(
                    shelf_title=resolved_shelf_title,
                    items=enriched_cards,
                    layout="shelf",
                )
            )
        if ctx:
            status_desc = (
                f"Curated {len(enriched_cards)} title(s) with artwork from local Media Curator."
                if enriched_cards
                else "Prepared curated media recommendations."
            )
            await ctx.emit(RunEvent.tool_status(id=call_id, description=status_desc, done=True))

        # Build compact, rich grounded brief for the LLM
        brief: list[str] = [f"Media Curator Brief for: {cleaned}", ""]
        if curator_online:
            taste_titles = [
                str((h.get("media") or h).get("title") or "")
                for h in (*continue_watching, *watch_history)[:8]
                if isinstance(h, dict) and (h.get("media") or h).get("title")
            ]
            if taste_titles:
                brief.append(
                    "User's Watch History / Taste Profile (avoid re-recommending completed ones): "
                    + ", ".join(dict.fromkeys(taste_titles))
                )
            if mylist_items:
                ml_titles = [
                    str((m.get("media") or m).get("title") or "")
                    for m in mylist_items[:6]
                    if isinstance(m, dict) and (m.get("media") or m).get("title")
                ]
                if ml_titles:
                    brief.append("User's My List: " + ", ".join(ml_titles))
        else:
            brief.append(
                f"(Note: Local Media Curator at {client.base_url} was unreachable; "
                "using curated editorial sources only.)"
            )

        if editorial_page is not None:
            brief.append("")
            brief.append(f"Editorial Source [1]: {editorial_page.title} ({editorial_page.url})")
            if unwatched_candidates:
                brief.append(
                    "Top Unwatched Curated Picks from [1]: "
                    + ", ".join(f"{t} ({y})" if y else t for t, y in unwatched_candidates[:12])
                )

        if rag_web_snippets:
            brief.append("")
            brief.append("Live Web RAG Research Snippets:")
            for r_idx, (r_title, r_url, r_snip) in enumerate(rag_web_snippets, 1):
                brief.append(f"[{r_idx}] {r_title} ({r_url}): {r_snip}")

        if enriched_cards:
            brief.append("")
            brief.append(
                f"Available in Local Media Curator ({provider}, media card list shown in UI):"
            )
            for idx, c in enumerate(enriched_cards, 1):
                flags = []
                if c.quality:
                    flags.append(c.quality)
                if c.in_my_list:
                    flags.append("in My List")
                if c.watched:
                    flags.append("already watched")
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                brief.append(f"{idx}. {c.title} ({c.subtitle}){flag_str}")

        brief.append("")
        brief.append(
            "Give personalized, engaging recommendations explaining why each pick fits the "
            "user's watch history and request. Poster cards are shown above; omit raw image URLs."
        )
        return ToolResult(ok=True, content="\n".join(brief).strip())

    async def media_search(
        query: str,
        provider: Literal["flixhq", "curd"] = "flixhq",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Search local Media Curator for movies/TV shows (flixhq) or anime (curd) with poster art.
        :param query: Title or keywords to search
        :param provider: flixhq (movies & TV) or curd (anime)
        """
        cleaned = query.strip()
        if not cleaned:
            return ToolResult(
                ok=False, content="Media search query cannot be empty.", error="empty_query"
            )
        call_id = ctx.valves.get("_call_id", "media_search") if ctx else "media_search"
        try:
            raw_results = await client.search(cleaned, provider=provider)
        except Exception as exc:
            return ToolResult(
                ok=False,
                content=(
                    f"Local Media Curator unreachable at {client.base_url}: {type(exc).__name__}"
                ),
                error="media_curator_unreachable",
            )
        cw, hist, mylist_items, _ = await _safe_user_library()
        watched_keys = {
            _norm_title_key(str((h.get("media") or h).get("title") or ""))
            for h in (*cw, *hist)
            if isinstance(h, dict)
        }
        mylist_keys = {
            _norm_title_key(str((m.get("media") or m).get("title") or ""))
            for m in mylist_items
            if isinstance(m, dict)
        }
        cards = [
            _to_media_item_from_search(
                r,
                provider=provider,
                base_url=client.base_url,
                watched_keys=watched_keys,
                mylist_keys=mylist_keys,
            )
            for r in raw_results[:30]
        ]
        if ctx and cards:
            await ctx.emit(
                RunEvent.media(shelf_title=f"Search: {cleaned}", items=cards, layout="shelf")
            )
            await ctx.emit(
                RunEvent.tool_status(
                    id=call_id,
                    description=f"Found {len(cards)} result(s) on {provider}.",
                    done=True,
                )
            )
        if not cards:
            return ToolResult(ok=True, content=f"No results found on {provider} for '{cleaned}'.")
        lines = [f"Local Media Curator Results ({provider}) for '{cleaned}':"]
        for idx, c in enumerate(cards, 1):
            lines.append(f"{idx}. {c.title} ({c.subtitle}) — url: {c.url}")
        return ToolResult(ok=True, content="\n".join(lines))

    async def media_mylist(
        action: Literal["list", "add", "remove"] = "list",
        title: str = "",
        provider: Literal["flixhq", "curd"] = "flixhq",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        View, add to, or remove titles from your local Media Curator My List.
        :param action: list, add, or remove
        :param title: Title to add or remove (searched automatically on provider)
        :param provider: flixhq (movies & TV) or curd (anime)
        """
        try:
            if action == "list":
                items = await client.mylist(media_type="all")
                cards = [
                    _to_media_item_from_history({**m, "inMyList": True}, base_url=client.base_url)
                    for m in items[:12]
                ]
                if ctx and cards:
                    await ctx.emit(RunEvent.media(shelf_title="My List", items=cards))
                if not cards:
                    return ToolResult(ok=True, content="Your My List is currently empty.")
                return ToolResult(
                    ok=True,
                    content="My List:\n" + "\n".join(f"- {c.title} ({c.subtitle})" for c in cards),
                )

            cleaned = title.strip()
            if not cleaned:
                return ToolResult(
                    ok=False, content="Title is required for add/remove.", error="missing_title"
                )
            matches = await client.search(cleaned, provider=provider)
            if not matches:
                return ToolResult(
                    ok=False,
                    content=f"Could not find '{cleaned}' on {provider}.",
                    error="not_found",
                )
            top = matches[0]
            if action == "add":
                await client.add_to_mylist(
                    {
                        "provider": provider,
                        "url": top["url"],
                        "title": top["title"],
                        "type": top.get("mediaType")
                        or ("anime" if provider == "curd" else "movie"),
                        "year": top.get("year"),
                        "image": top.get("image"),
                        "quality": top.get("quality"),
                    }
                )
                return ToolResult(ok=True, content=f"Added '{top['title']}' to your My List.")
            await client.remove_from_mylist(url=top["url"], provider=provider)
            return ToolResult(ok=True, content=f"Removed '{top['title']}' from your My List.")
        except Exception as exc:
            return ToolResult(
                ok=False,
                content=f"Media Curator My List operation failed: {type(exc).__name__}",
                error="media_curator_error",
            )

    async def media_youtube(
        limit: int = 10,
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Pull latest YouTube videos and channels from your local Media Curator feed.
        :param limit: Max videos to show (1-20)
        """
        return await media_curate(
            query=f"youtube feed top {min(max(limit, 1), 20)}", media_type="youtube", ctx=ctx
        )

    registry.register(
        build_tool_from_callable(
            media_curate,
            tool_id="skill:media_curate",
            name="media_curate",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            compact_description=(
                "Curate movie, TV show, anime, or YouTube recommendations and render poster cards "
                "via local Media Curator. Pass `titles` (4-6 picks) to render exact posters fast!"
            ),
            compact_parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Genre, mood, editorial URL, or 'continue watching' / 'youtube'"
                        ),
                    },
                    "media_type": {
                        "type": "string",
                        "enum": ["auto", "movie", "tv", "anime", "youtube"],
                    },
                    "titles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of 4-6 recommended titles to fetch poster art & render as cards"
                        ),
                    },
                    "shelf_title": {
                        "type": "string",
                        "description": "Optional heading for the poster card shelf",
                    },
                },
                "required": ["query"],
            },
        )
    )
    registry.register(
        build_tool_from_callable(
            media_search,
            tool_id="skill:media_search",
            name="media_search",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            compact_description=(
                "Search local Media Curator for movies/TV (flixhq) or anime (curd) with artwork."
            ),
            compact_parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Title to search"},
                    "provider": {"type": "string", "enum": ["flixhq", "curd"]},
                },
                "required": ["query"],
            },
        )
    )
    registry.register(
        build_tool_from_callable(
            media_mylist,
            tool_id="skill:media_mylist",
            name="media_mylist",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            compact_description="List, add, or remove movies/shows/anime in your local My List.",
            compact_parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "add", "remove"]},
                    "title": {"type": "string", "description": "Title to add or remove"},
                    "provider": {"type": "string", "enum": ["flixhq", "curd"]},
                },
                "required": ["action"],
            },
        )
    )
    registry.register(
        build_tool_from_callable(
            media_youtube,
            tool_id="skill:media_youtube",
            name="media_youtube",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            compact_description="Pull latest YouTube videos from your local curated feed.",
            compact_parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max videos (1-20)"},
                },
                "required": [],
            },
        )
    )
    return client
