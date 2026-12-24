"""Tests for Agent Skills runtime and the `/media` Local Media Curator skill."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.agent.router import route_user_turn
from core.config import REPO_ROOT, Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.crawler import CrawlOutcome, WebCrawler
from core.rag.extractor import extract_html
from core.rag.search import WebSearchClient
from core.skills.runtime import SkillRegistry
from core.tools.base import Tool, ToolResult, ToolSource
from core.tools.media_curator import MediaCuratorClient

RT_SCIFI_URL = "https://editorial.rottentomatoes.com/guide/essential-sci-fi-movies-of-all-time/"
RT_ANIME_URL = "https://editorial.rottentomatoes.com/guide/best-anime-series-of-all-time/"

RT_SCIFI_HTML = """
<!doctype html>
<html>
<head><title>150 Essential Sci-Fi Movies to Watch Now | Rotten Tomatoes</title></head>
<body>
  <article>
    <h1>150 Essential Sci-Fi Movies to Watch Now</h1>
    <p>Rotten Tomatoes presents the essential science fiction movies of all time,
       from cerebral alien contact to neon cyberpunk.</p>
    <h2>1. Arrival (2016) 94%</h2>
    <p>Amy Adams stars as a linguist recruited to decode alien languages in
       Denis Villeneuve's moving sci-fi masterpiece.</p>
    <h2>2. Blade Runner 2049 (2017) 88%</h2>
    <p>Officer K unearths a long-buried secret that leads him on a quest to find
       Rick Deckard in a visually stunning neo-noir future.</p>
    <h2>3. Ex Machina (2014) 92%</h2>
    <p>A young programmer participates in a ground-breaking experiment in
       synthetic intelligence by evaluating a humanoid AI.</p>
    <h2>4. Children of Men (2006) 92%</h2>
    <p>In a chaotic dystopian future where humans can no longer procreate, a
       former activist agrees to transport a miraculously pregnant woman.</p>
    <h2>5. Interstellar (2014) 73%</h2>
    <p>A team of explorers travels through a wormhole in space in an attempt
       to ensure humanity's survival across relativistic worlds.</p>
  </article>
</body>
</html>
"""

RT_ANIME_HTML = """
<!doctype html>
<html>
<head><title>Best Anime Series of All Time | Rotten Tomatoes</title></head>
<body>
  <article>
    <h1>Best Anime Series of All Time</h1>
    <p>Essential anime series spanning cyberpunk, mecha, and dark fantasy.</p>
    <h2>1. Bass X Machina (2024) 91%</h2>
    <p>High-octane cyberpunk western action.</p>
    <h2>2. Cowboy Bebop (1998) 100%</h2>
    <p>Bounty hunters drift across the solar system chasing bounties and jazz rhythms.</p>
    <h2>3. Cyberpunk: Edgerunners (2022) 100%</h2>
    <p>A street kid tries to survive in a technology and body modification-obsessed Night City.</p>
  </article>
</body>
</html>
"""


class _SimpleNDJSONStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield (json.dumps(chunk) + "\n").encode("utf-8")


class FakeMediaOllamaTransport(httpx.AsyncBaseTransport):
    """Echoes a clean curated answer referencing the grounded media brief."""

    def __init__(self) -> None:
        self.chat_payloads: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.7"})
        if request.method == "GET" and path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "suns3t:latest",
                            "model": "suns3t:latest",
                            "size": 1107410989,
                            "details": {"parameter_size": "1.72B", "context_length": 40960},
                            "capabilities": ["completion", "tools", "thinking"],
                        }
                    ]
                },
            )
        if request.method == "GET" and path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.method == "POST" and path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "details": {"parameter_size": "1.72B"},
                    "model_info": {"qwen3.context_length": 40960},
                    "capabilities": ["completion", "tools", "thinking"],
                },
            )
        if request.method == "POST" and path == "/api/chat":
            payload = json.loads(request.content.decode("utf-8"))
            self.chat_payloads.append(payload)
            reply = (
                "Based on your watch history and the Rotten Tomatoes guide [1], "
                "start with **Blade Runner 2049** (2017) and **Ex Machina** (2014)."
            )
            chunks = [
                {
                    "model": "suns3t:latest",
                    "message": {"role": "assistant", "content": reply},
                    "done": False,
                },
                {
                    "model": "suns3t:latest",
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "prompt_eval_count": 120,
                    "eval_count": 28,
                    "eval_duration": 1_000_000_000,
                },
            ]
            return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))
        return httpx.Response(404)


class FakeMediaCuratorTransport(httpx.AsyncBaseTransport):
    """In-memory mock of the user's local Media Curator API (http://localhost:3000)."""

    def __init__(self) -> None:
        self.search_calls: list[tuple[str, str]] = []
        self.mylist_items: list[dict[str, Any]] = [
            {
                "id": "ml-1",
                "provider": "flixhq",
                "url": "/movie/watch-ex-machina-123",
                "title": "Ex Machina",
                "type": "movie",
                "year": "2014",
                "image": "https://posters.local/ex-machina.jpg",
                "quality": "HD",
            }
        ]
        self.catalog: dict[tuple[str, str], dict[str, Any]] = {
            ("flixhq", "blade runner 2049"): {
                "title": "Blade Runner 2049",
                "url": "/movie/watch-blade-runner-2049-19708",
                "mediaType": "movie",
                "year": "2017",
                "image": "https://posters.local/blade-runner-2049.jpg",
                "quality": "HD",
            },
            ("flixhq", "ex machina"): {
                "title": "Ex Machina",
                "url": "/movie/watch-ex-machina-123",
                "mediaType": "movie",
                "year": "2014",
                "image": "https://posters.local/ex-machina.jpg",
                "quality": "HD",
            },
            ("flixhq", "children of men"): {
                "title": "Children of Men",
                "url": "/movie/watch-children-of-men-456",
                "mediaType": "movie",
                "year": "2006",
                "image": "https://posters.local/children-of-men.jpg",
                "quality": "HD",
            },
            ("flixhq", "interstellar"): {
                "title": "Interstellar",
                "url": "/movie/watch-interstellar-789",
                "mediaType": "movie",
                "year": "2014",
                "image": "https://posters.local/interstellar.jpg",
                "quality": "HD",
            },
            ("curd", "cowboy bebop"): {
                "title": "Cowboy Bebop",
                "url": "/anime/cowboy-bebop",
                "mediaType": "anime",
                "year": "1998",
                "image": "https://posters.local/cowboy-bebop.jpg",
                "quality": "HD",
            },
            ("curd", "cyberpunk: edgerunners"): {
                "title": "Cyberpunk: Edgerunners",
                "url": "/anime/cyberpunk-edgerunners",
                "mediaType": "anime",
                "year": "2022",
                "image": "https://posters.local/edgerunners.jpg",
                "quality": "HD",
            },
        }

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method

        if method == "GET" and path == "/api/history":
            return httpx.Response(
                200,
                json={
                    "continueWatching": [
                        {
                            "eventId": "ev-1",
                            "progress": 620,
                            "duration": 2400,
                            "completed": False,
                            "watchedAt": "2026-12-12T10:00:00Z",
                            "media": {
                                "id": "m-rap",
                                "provider": "flixhq",
                                "url": "/tv/rap-shit",
                                "title": "Rap Sh!t",
                                "type": "tv",
                                "year": "2022",
                                "image": "https://posters.local/rap-shit.jpg",
                                "quality": "HD",
                            },
                            "episode": {
                                "id": "ep-7",
                                "season": 1,
                                "episode": 7,
                                "title": "Something for The DJ",
                                "url": "/tv/rap-shit-s1e7",
                            },
                        },
                        {
                            "eventId": "ev-2",
                            "progress": 6900,
                            "duration": 6960,
                            "completed": True,
                            "watchedAt": "2026-12-11T20:00:00Z",
                            "media": {
                                "id": "m-arr",
                                "provider": "flixhq",
                                "url": "/movie/arrival",
                                "title": "Arrival",
                                "type": "movie",
                                "year": "2016",
                                "image": "https://posters.local/arrival.jpg",
                                "quality": "HD",
                            },
                        },
                        {
                            "eventId": "ev-3",
                            "progress": 1080,
                            "duration": 1080,
                            "completed": True,
                            "watchedAt": "2026-12-11T19:00:00Z",
                            "media": {
                                "id": "m-bxm",
                                "provider": "curd",
                                "url": "/anime/bass-x-machina",
                                "title": "Bass X Machina",
                                "type": "anime",
                                "year": "2024",
                                "image": "https://posters.local/bass-x-machina.jpg",
                                "quality": "HD",
                            },
                            "episode": {
                                "id": "ep-6",
                                "season": 1,
                                "episode": 6,
                                "title": "Episode 6",
                                "url": "/anime/bass-x-machina-6",
                            },
                        },
                    ],
                    "history": [],
                    "videoHistory": [],
                },
            )

        if method == "GET" and path == "/api/mylist":
            return httpx.Response(200, json={"items": self.mylist_items})

        if method == "POST" and path == "/api/mylist":
            body = json.loads(request.content.decode("utf-8"))
            self.mylist_items.append(body)
            return httpx.Response(200, json={"inMyList": True, "id": "ml-new", "mediaId": "m-new"})

        if method == "DELETE" and path == "/api/mylist":
            target_url = request.url.params.get("url")
            self.mylist_items = [m for m in self.mylist_items if m.get("url") != target_url]
            return httpx.Response(200, json={"inMyList": False})

        if method == "GET" and path == "/api/media/search":
            q = (request.url.params.get("q") or "").strip().lower()
            provider = request.url.params.get("provider") or "flixhq"
            self.search_calls.append((provider, q))
            match = self.catalog.get((provider, q))
            if match:
                return httpx.Response(200, json={"results": [match]})
            # Substring fallback
            hits = [v for (p, k), v in self.catalog.items() if p == provider and (q in k or k in q)]
            return httpx.Response(200, json={"results": hits})

        if method == "GET" and path == "/api/feed":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "v1",
                        "youtubeId": "dQw4w9WgXcQ",
                        "title": "Why Arrival Is Cinema's Best First-Contact Film",
                        "publishedAt": "2026-12-10T15:00:00Z",
                        "channel": {"id": "ch1", "name": "Cinema Essayist"},
                    },
                    {
                        "id": "v2",
                        "youtubeId": "abc123XYZ89",
                        "title": "Top 10 Underrated Cyberpunk Anime",
                        "publishedAt": "2026-12-09T12:00:00Z",
                        "channel": {"id": "ch2", "name": "Anime Spotlight"},
                    },
                ],
            )

        if method == "GET" and path == "/api/channels":
            return httpx.Response(
                200,
                json=[
                    {"id": "ch1", "name": "Cinema Essayist", "_count": {"videos": 12}},
                    {"id": "ch2", "name": "Anime Spotlight", "_count": {"videos": 8}},
                ],
            )

        if method == "GET" and path == "/api/watch":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "we1",
                        "completed": True,
                        "video": {"title": "Denis Villeneuve Directing Breakdown"},
                    }
                ],
            )

        return httpx.Response(404)


class FakeEditorialCrawler(WebCrawler):
    """Serves local HTML fixtures for Rotten Tomatoes editorial guides and counts crawl hits."""

    def __init__(self, pages: dict[str, str]) -> None:
        super().__init__(timeout_seconds=5.0)
        self._pages = pages
        self.crawled_urls: list[str] = []

    async def crawl_urls_detailed(self, urls: list[str], **_: Any) -> list[CrawlOutcome]:
        out: list[CrawlOutcome] = []
        for u in urls:
            self.crawled_urls.append(u)
            html = self._pages.get(u)
            if html is None:
                out.append(CrawlOutcome(url=u, status_code=404, error_reason="not_found"))
            else:
                out.append(CrawlOutcome(url=u, page=extract_html(u, html), status_code=200))
        return out


class EmptySearchClient(WebSearchClient):
    async def search(self, query: str, **_: Any) -> list[Any]:
        return []


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.asyncio
async def test_agent_skills_discovery_parser_and_api(tmp_path: Path) -> None:
    """SkillRegistry discovers media-curator, blocks traversal, and exposes /api/skills."""
    registry = SkillRegistry([REPO_ROOT / "skills"])
    skill = registry.get("media-curator")
    assert skill is not None
    assert skill.slash_command == "/media"
    assert "media_curate" in skill.allowed_tools

    guide_ref = await registry.read_resource("media-curator", "references/curated-guides.md")
    assert guide_ref is not None
    assert RT_SCIFI_URL in guide_ref

    with pytest.raises(PermissionError):
        await registry.read_resource("media-curator", "../../pyproject.toml")

    ollama_client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        client=httpx.AsyncClient(
            transport=FakeMediaOllamaTransport(), base_url="http://127.0.0.1:11434"
        ),
    )
    media_client = MediaCuratorClient(
        base_url="http://127.0.0.1:3000",
        http_client=httpx.AsyncClient(
            transport=FakeMediaCuratorTransport(), base_url="http://127.0.0.1:3000"
        ),
    )
    cfg = Settings(db_path=tmp_path / "skills.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(settings=cfg, ollama_client=ollama_client, media_client=media_client)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/skills")
            assert resp.status_code == 200
            skills_list = resp.json()
            assert any(
                s["name"] == "media-curator" and s["slash_command"] == "/media" for s in skills_list
            )


@pytest.mark.asyncio
async def test_media_slash_command_editorial_guide_memorilla_cache_and_poster_shelf_persistence(
    tmp_path: Path,
) -> None:
    """`/media` crawls RT, caches in Memorilla, filters watched, and persists poster cards."""
    ollama_transport = FakeMediaOllamaTransport()
    ollama_client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        client=httpx.AsyncClient(transport=ollama_transport, base_url="http://127.0.0.1:11434"),
    )
    curator_transport = FakeMediaCuratorTransport()
    media_client = MediaCuratorClient(
        base_url="http://127.0.0.1:3000",
        http_client=httpx.AsyncClient(
            transport=curator_transport, base_url="http://127.0.0.1:3000"
        ),
    )
    crawler = FakeEditorialCrawler({RT_SCIFI_URL: RT_SCIFI_HTML})
    cfg = Settings(db_path=tmp_path / "media.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(
        settings=cfg,
        ollama_client=ollama_client,
        media_client=media_client,
        crawler=crawler,
        search_client=EmptySearchClient(),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            conv = (await client.post("/api/conversations", json={})).json()
            conv_id = conv["id"]

            resp1 = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": "/media essential sci-fi movies", "model": "suns3t:latest"},
            )
            assert resp1.status_code == 200
            events = _parse_sse(resp1.text)
            media_events = [d for name, d in events if name == "media"]
            assert len(media_events) == 1
            shelf = media_events[0]
            assert shelf["shelf_title"] == "Recommended For You"
            titles = [item["title"] for item in shelf["items"]]
            # Arrival was marked completed in /api/history, so it must be excluded!
            assert "Arrival" not in titles
            assert "Blade Runner 2049" in titles
            assert "Ex Machina" in titles

            ex_card = next(item for item in shelf["items"] if item["title"] == "Ex Machina")
            assert ex_card["image"] == "https://posters.local/ex-machina.jpg"
            assert ex_card["in_my_list"] is True
            assert ex_card["secondary_badge"] == "MY LIST"
            assert ex_card["open_url"].startswith("http://127.0.0.1:3000/watch/media?")
            assert "url=%2Fmovie%2Fwatch-ex-machina-123" in ex_card["open_url"]
            assert "title=Ex+Machina" in ex_card["open_url"]
            assert "type=movie" in ex_card["open_url"]
            assert "provider=flixhq" in ex_card["open_url"]
            assert "year=2014" in ex_card["open_url"]
            assert "quality=HD" in ex_card["open_url"]
            assert crawler.crawled_urls == [RT_SCIFI_URL]

            # MediaPart must persist in SQLite so reloading / switching keeps the poster shelf!
            detail = (await client.get(f"/api/conversations/{conv_id}")).json()
            saved_media_parts = [
                part
                for msg in detail["messages"]
                if msg["role"] == "assistant"
                for part in msg["parts"]
                if part["type"] == "media"
            ]
            assert len(saved_media_parts) == 1
            assert any(i["title"] == "Blade Runner 2049" for i in saved_media_parts[0]["items"])

            # Second request MUST read RT guide offline from Memorilla (zero extra crawl!)
            resp2 = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": "/media essential sci-fi movies", "model": "suns3t:latest"},
            )
            assert resp2.status_code == 200
            assert crawler.crawled_urls == [RT_SCIFI_URL]


@pytest.mark.asyncio
async def test_media_anime_curd_youtube_feed_and_continue_watching_shelves(tmp_path: Path) -> None:
    """Tests anime (curd), YouTube feed (video cards), and Continue Watching badges."""
    ollama_client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        client=httpx.AsyncClient(
            transport=FakeMediaOllamaTransport(), base_url="http://127.0.0.1:11434"
        ),
    )
    curator_transport = FakeMediaCuratorTransport()
    media_client = MediaCuratorClient(
        base_url="http://127.0.0.1:3000",
        http_client=httpx.AsyncClient(
            transport=curator_transport, base_url="http://127.0.0.1:3000"
        ),
    )
    crawler = FakeEditorialCrawler({RT_ANIME_URL: RT_ANIME_HTML})
    cfg = Settings(db_path=tmp_path / "media_modes.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(
        settings=cfg,
        ollama_client=ollama_client,
        media_client=media_client,
        crawler=crawler,
        search_client=EmptySearchClient(),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            conv_id = (await client.post("/api/conversations", json={})).json()["id"]

            # 1. Anime uses curd provider and filters completed Bass X Machina
            r_anime = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": "/media anime like Bass X Machina", "model": "suns3t:latest"},
            )
            assert r_anime.status_code == 200
            anime_media = [d for n, d in _parse_sse(r_anime.text) if n == "media"]
            assert len(anime_media) == 1
            assert anime_media[0]["shelf_title"] == "Anime Picks For You"
            assert any(p == "curd" for p, _ in curator_transport.search_calls)
            anime_titles = [i["title"] for i in anime_media[0]["items"]]
            assert "Cowboy Bebop" in anime_titles
            assert "Bass X Machina" not in anime_titles

            # 2. YouTube feed emits 16:9 video cards with YOUTUBE badge
            r_yt = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": "/media youtube feed", "model": "suns3t:latest"},
            )
            assert r_yt.status_code == 200
            yt_media = [d for n, d in _parse_sse(r_yt.text) if n == "media"]
            assert len(yt_media) == 1
            assert yt_media[0]["shelf_title"] == "YouTube Feed"
            assert yt_media[0]["items"][0]["media_type"] == "video"
            assert yt_media[0]["items"][0]["badge"] == "YOUTUBE"
            assert "Cinema Essayist" in yt_media[0]["items"][0]["subtitle"]

            # 3. Continue Watching emits S1 E7 + WATCHED + progress bar
            r_cw = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": "/media continue watching", "model": "suns3t:latest"},
            )
            assert r_cw.status_code == 200
            cw_media = [d for n, d in _parse_sse(r_cw.text) if n == "media"]
            assert len(cw_media) == 1
            assert cw_media[0]["shelf_title"] == "Continue Watching"
            rap_card = next(i for i in cw_media[0]["items"] if i["title"] == "Rap Sh!t")
            assert rap_card["badge"] == "S1 E7"
            assert rap_card["progress_percent"] == 26
            arr_card = next(i for i in cw_media[0]["items"] if i["title"] == "Arrival")
            assert arr_card["badge"] == "WATCHED"
            assert arr_card["watched"] is True


@pytest.mark.asyncio
async def test_organic_rotten_tomatoes_url_and_mylist_lan_bridge(tmp_path: Path) -> None:
    """Organic RT URL routes to media_curate; casual stays direct; My List bridge validates."""

    async def _noop(_args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(ok=True, content="")

    dummy_tools = [
        Tool(
            id="native:web_search",
            name="web_search",
            description="search",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            handler=_noop,
        ),
        Tool(
            id="native:fetch_url",
            name="fetch_url",
            description="fetch",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            handler=_noop,
        ),
        Tool(
            id="skill:media_curate",
            name="media_curate",
            description="curate",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            handler=_noop,
        ),
        Tool(
            id="skill:media_search",
            name="media_search",
            description="search media",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            handler=_noop,
        ),
    ]

    # Pure non-media casual chat stays direct (zero skill tool bloat!)
    direct_route = route_user_turn("Explain Python decorators in 3 lines", dummy_tools)
    assert direct_route.mode == "direct"
    assert direct_route.active_skill_name is None

    # Natural movie recommendation activates media-curator + quick no-think orchestrator!
    movie_route = route_user_turn("Movie for a 25 male to watch alone", dummy_tools)
    assert movie_route.active_skill_name == "media-curator"
    assert movie_route.orchestrate is True
    assert any(t.name == "media_curate" for t in movie_route.selected_tools)

    # Organic Rotten Tomatoes editorial URL triggers media-curator skill automatically!
    rt_route = route_user_turn(f"Recommend movies from {RT_SCIFI_URL}", dummy_tools)
    assert rt_route.active_skill_name == "media-curator"
    assert rt_route.proactive_calls
    assert rt_route.proactive_calls[0].tool_name == "media_curate"

    ollama_client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        client=httpx.AsyncClient(
            transport=FakeMediaOllamaTransport(), base_url="http://127.0.0.1:11434"
        ),
    )
    curator_transport = FakeMediaCuratorTransport()
    media_client = MediaCuratorClient(
        base_url="http://127.0.0.1:3000",
        http_client=httpx.AsyncClient(
            transport=curator_transport, base_url="http://127.0.0.1:3000"
        ),
    )
    cfg = Settings(db_path=tmp_path / "bridge.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(settings=cfg, ollama_client=ollama_client, media_client=media_client)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Strict validation rejects extra keys
            bad = await client.post(
                "/api/media-curator/mylist",
                json={"url": "/movie/1", "title": "Test", "extra_field": "nope"},
            )
            assert bad.status_code == 422

            add = await client.post(
                "/api/media-curator/mylist",
                json={
                    "provider": "flixhq",
                    "url": "/movie/watch-blade-runner-2049-19708",
                    "title": "Blade Runner 2049",
                    "type": "movie",
                    "year": "2017",
                    "image": "https://posters.local/blade-runner-2049.jpg",
                    "quality": "HD",
                },
            )
            assert add.status_code == 200
            assert add.json()["inMyList"] is True

            rem = await client.delete(
                "/api/media-curator/mylist",
                params={"url": "/movie/watch-blade-runner-2049-19708", "provider": "flixhq"},
            )
            assert rem.status_code == 200
            assert rem.json()["inMyList"] is False


@pytest.mark.asyncio
async def test_model_passes_titles_to_media_curate_and_prose_fallback_renders_posters(
    tmp_path: Path,
) -> None:
    """Model passes `titles` to `media_curate` (no crawl); prose fallback also renders posters."""
    from core.agent.prompts import build_synthesis_system_prompt, build_system_prompt

    # Verify KV-cache prefix alignment between Loop 1/Direct and Loop 2 Synthesis prompts!
    p1 = build_system_prompt(None, include_date_anchor=True, memory_context="slot")
    p2 = build_synthesis_system_prompt(None, memory_context="slot")
    assert p1 is not None
    assert p1.split("\n\n")[:2] == p2.split("\n\n")[:2]
    assert "Media Curator" in p1

    # 1. Model orchestrator passes explicit `titles` list -> fast poster lookup, ZERO web crawl!
    class _MediaTitlesOrchestratorOllama(httpx.AsyncBaseTransport):
        def __init__(self, *, mode: str) -> None:
            self.mode = mode
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "1.72B"},
                        "model_info": {"qwen3.context_length": 40960},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                self.payloads.append(body)
                sys_txt = body["messages"][0]["content"] if body.get("messages") else ""
                if "fast tool & RAG orchestrator" in sys_txt:
                    if self.mode == "titles_tool":
                        out = json.dumps(
                            {
                                "action": "tools",
                                "calls": [
                                    {
                                        "tool": "media_curate",
                                        "args": {
                                            "query": "movies for a 25 male to watch alone",
                                            "media_type": "movie",
                                            "titles": [
                                                "Blade Runner 2049",
                                                "Ex Machina",
                                                "Children of Men",
                                            ],
                                            "shelf_title": "Solo Watch Picks",
                                        },
                                    }
                                ],
                                "reason": "curate solo movies with poster art",
                            }
                        )
                    else:
                        out = '{"action":"direct","reason":"prose picks"}'
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": out},
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))

                prose = (
                    "Here are top solo movies for tonight:\n\n"
                    "1. **Blade Runner 2049** (2017) — hypnotic neo-noir sci-fi.\n"
                    "2. **Ex Machina** (2014) — razor-sharp AI thriller.\n"
                    "3. **Children of Men** (2006) — relentless dystopian classic.\n"
                )
                chunks = [
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": prose},
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))
            return httpx.Response(404)

    # Case A: Orchestrator invokes media_curate(titles=[...]) directly
    orch_ollama = _MediaTitlesOrchestratorOllama(mode="titles_tool")
    curator_transport = FakeMediaCuratorTransport()
    crawler = FakeEditorialCrawler({RT_SCIFI_URL: RT_SCIFI_HTML})
    app = create_app(
        settings=Settings(
            db_path=tmp_path / "media_titles.db",
            knowledge_dir=tmp_path / "k1",
            default_num_ctx=8192,
            enable_fast_orchestrator=True,
        ),
        ollama_client=OllamaClient(
            "http://127.0.0.1:11434",
            client=httpx.AsyncClient(transport=orch_ollama, base_url="http://127.0.0.1:11434"),
        ),
        media_client=MediaCuratorClient(
            "http://127.0.0.1:3000",
            http_client=httpx.AsyncClient(
                transport=curator_transport, base_url="http://127.0.0.1:3000"
            ),
        ),
        crawler=crawler,
        search_client=EmptySearchClient(),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "Movie for a 25 male to watch alone", "model": "suns3t:latest"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        media_evs = [d for n, d in events if n == "media"]
        assert len(media_evs) == 1
        assert media_evs[0]["shelf_title"] == "Solo Watch Picks"
        assert {i["title"] for i in media_evs[0]["items"]} >= {
            "Blade Runner 2049",
            "Ex Machina",
            "Children of Men",
        }
        # Zero slow editorial web crawl because model provided explicit `titles`!
        assert crawler.crawled_urls == []
        # Zero Ollama model reload: orchestrator & synthesis kept IDENTICAL num_ctx=8192!
        assert orch_ollama.payloads[0]["options"]["num_ctx"] == 8192
        assert orch_ollama.payloads[1]["options"]["num_ctx"] == 8192

    # Case B: Even if model outputs prose without calling media_curate, safety net renders posters!
    prose_ollama = _MediaTitlesOrchestratorOllama(mode="prose_only")
    app2 = create_app(
        settings=Settings(db_path=tmp_path / "media_prose.db", knowledge_dir=tmp_path / "k2"),
        ollama_client=OllamaClient(
            "http://127.0.0.1:11434",
            client=httpx.AsyncClient(transport=prose_ollama, base_url="http://127.0.0.1:11434"),
        ),
        media_client=MediaCuratorClient(
            "http://127.0.0.1:3000",
            http_client=httpx.AsyncClient(
                transport=FakeMediaCuratorTransport(), base_url="http://127.0.0.1:3000"
            ),
        ),
        crawler=FakeEditorialCrawler({}),
        search_client=EmptySearchClient(),
    )
    async with (
        app2.router.lifespan_context(app2),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "Movie for a 25 male to watch alone", "model": "suns3t:latest"},
        )
        assert resp.status_code == 200
        media_evs = [d for n, d in _parse_sse(resp.text) if n == "media"]
        assert len(media_evs) == 1
        assert {i["title"] for i in media_evs[0]["items"]} >= {"Blade Runner 2049", "Ex Machina"}
        # Persisted on GET /api/conversations/{cid} too!
        detail = (await client.get(f"/api/conversations/{cid}")).json()
        assert any(
            p["type"] == "media"
            for m in detail["messages"]
            if m["role"] == "assistant"
            for p in m["parts"]
        )


@pytest.mark.asyncio
async def test_media_cards_guaranteed_in_list_layout_even_when_curator_offline_or_rag_only(
    tmp_path: Path,
) -> None:
    """Guarantees `layout='list'` media cards with descriptions when curator offline or RAG-only."""

    class _OfflineCuratorTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Media Curator offline", request=request)

    class _RagListOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "1.72B"},
                        "model_info": {"qwen3.context_length": 40960},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                answer = (
                    "### 1. Blade Runner 2049 (2017)\n"
                    "Atmospheric cyberpunk mystery with breathtaking cinematography.\n\n"
                    "### 2. Ex Machina (2014)\n"
                    "Tense psychological AI chamber thriller.\n"
                )
                chunks = [
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": answer},
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))
            return httpx.Response(404)

    app = create_app(
        settings=Settings(db_path=tmp_path / "offline_media.db", knowledge_dir=tmp_path / "k_off"),
        ollama_client=OllamaClient(
            "http://127.0.0.1:11434",
            client=httpx.AsyncClient(transport=_RagListOllama(), base_url="http://127.0.0.1:11434"),
        ),
        media_client=MediaCuratorClient(
            "http://127.0.0.1:3000",
            http_client=httpx.AsyncClient(
                transport=_OfflineCuratorTransport(), base_url="http://127.0.0.1:3000"
            ),
        ),
        crawler=FakeEditorialCrawler({}),
        search_client=EmptySearchClient(),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "/media cerebral cyberpunk movies", "model": "suns3t:latest"},
        )
        assert resp.status_code == 200
        media_evs = [d for n, d in _parse_sse(resp.text) if n == "media"]
        assert len(media_evs) == 1
        assert media_evs[0]["layout"] == "shelf"
        items = media_evs[0]["items"]
        assert {i["title"] for i in items} >= {"Blade Runner 2049", "Ex Machina"}
        br = next(i for i in items if i["title"] == "Blade Runner 2049")
        assert "cyberpunk mystery" in br["description"].lower()


@pytest.mark.asyncio
async def test_media_direct_search_is_fast_no_think_shelf_returning_all_options(
    tmp_path: Path,
) -> None:
    """`/media <title>` returns ALL Media Curator options in a shelf with think=False."""
    captured_payloads: list[dict[str, Any]] = []

    class _NoThinkCheckOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "details": {"parameter_size": "1.72B"},
                        "model_info": {"qwen3.context_length": 40960},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                captured_payloads.append(body)
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "Found 12 matching options above.",
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))
            return httpx.Response(404)

    class _MultiOptionCurator(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/history":
                return httpx.Response(200, json={"continueWatching": [], "history": []})
            if request.url.path == "/api/mylist":
                return httpx.Response(200, json={"items": []})
            if request.url.path == "/api/media/search":
                results = [
                    {
                        "title": f"Batman Option {i}",
                        "url": f"https://flixhqz.net/watch-movie/batman-{i}/",
                        "mediaType": "movie",
                        "year": str(2000 + i),
                        "image": f"https://posters.local/batman-{i}.jpg",
                        "quality": "HD",
                    }
                    for i in range(1, 13)
                ]
                return httpx.Response(200, json={"results": results})
            return httpx.Response(404)

    app = create_app(
        settings=Settings(db_path=tmp_path / "fast_media.db", knowledge_dir=tmp_path / "k_fast"),
        ollama_client=OllamaClient(
            "http://127.0.0.1:11434",
            client=httpx.AsyncClient(
                transport=_NoThinkCheckOllama(), base_url="http://127.0.0.1:11434"
            ),
        ),
        media_client=MediaCuratorClient(
            "http://100.68.238.45:3000",
            http_client=httpx.AsyncClient(
                transport=_MultiOptionCurator(), base_url="http://100.68.238.45:3000"
            ),
        ),
        crawler=FakeEditorialCrawler({}),
        search_client=EmptySearchClient(),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "/media Batman", "model": "suns3t:latest"},
        )
        assert resp.status_code == 200
        media_evs = [d for n, d in _parse_sse(resp.text) if n == "media"]
        assert len(media_evs) == 1
        assert media_evs[0]["layout"] == "shelf"
        # ALL 12 options returned by Media Curator are shown (no 6- or 8-item truncation!)
        assert len(media_evs[0]["items"]) == 12
        assert media_evs[0]["items"][0]["open_url"].startswith(
            "http://100.68.238.45:3000/watch/media?"
        )
        # Model reply keeps think=True (abstracted thinking channel, no leaked analysis in output!)
        assert len(captured_payloads) == 1
        assert captured_payloads[0].get("think") is True
