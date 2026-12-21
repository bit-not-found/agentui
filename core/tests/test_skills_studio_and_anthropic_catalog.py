"""Tests for Anthropic skills catalog, Skills Studio REST API, progressive disclosure & creator."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.config import REPO_ROOT, Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.skills.parser import validate_skill_spec
from core.skills.runtime import SkillRegistry


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for ch in self._chunks:
            yield (json.dumps(ch) + "\n").encode("utf-8")


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").strip())
        if ev_name and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.asyncio
async def test_anthropic_skills_catalog_installed_valid_and_discoverable() -> None:
    """All 16 official anthropics/skills + media-curator parse cleanly & pass spec validation."""
    skills_dir = REPO_ROOT / "skills"
    reg = SkillRegistry([skills_dir])
    names = {s.name for s in reg.list_skills()}

    expected = {
        "skill-creator",
        "docx",
        "pdf",
        "pptx",
        "xlsx",
        "mcp-builder",
        "webapp-testing",
        "web-artifacts-builder",
        "frontend-design",
        "algorithmic-art",
        "canvas-design",
        "theme-factory",
        "brand-guidelines",
        "slack-gif-creator",
        "doc-coauthoring",
        "internal-comms",
        "media-curator",
    }
    assert expected <= names

    for spec in reg.list_skills():
        check = validate_skill_spec(
            name=spec.name,
            description=spec.description,
            body=spec.body,
            slash_command=spec.slash_command,
            allowed_tools=spec.allowed_tools,
        )
        assert check.valid, f"Skill '{spec.name}' failed validation: {check.errors}"
        assert spec.line_count <= 500

    # skill-creator bundles progressive-disclosure reference doc
    sc = reg.get("skill-creator")
    assert sc is not None
    assert sc.slash_command == "/skill-creator"
    assert "references/spec-and-patterns.md" in sc.resources
    ref_text = await reg.read_resource("skill-creator", "references/spec-and-patterns.md")
    assert ref_text is not None and "Progressive Disclosure" in ref_text

    # High-precision intent matching: triggers accurately, zero false positives on normal queries
    assert reg.match_skills_for_prompt("Create a new agent skill for Python PR review")[0].name == (
        "skill-creator"
    )
    assert reg.match_skills_for_prompt("Build an MCP server with FastMCP")[0].name == "mcp-builder"
    assert reg.match_skills_for_prompt("Draft an RFC for our caching layer")[0].name == (
        "doc-coauthoring"
    )
    assert reg.match_skills_for_prompt("/frontend-design dark analytics page")[0].name == (
        "frontend-design"
    )
    assert reg.match_skills_for_prompt("Hows GTA 6") == []
    assert reg.match_skills_for_prompt("What is the weather in Tokyo") == []


@pytest.mark.asyncio
async def test_skills_api_full_crud_validation_drafting_resources_and_persistence(
    tmp_path: Path,
) -> None:
    """Verify full Skills REST API: validate, draft (AI + template), CRUD, toggle, resources."""
    skills_root = tmp_path / "skills"
    skills_root.mkdir()

    class _DraftOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "2B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if request.url.path == "/api/chat":
                ai_json = json.dumps(
                    {
                        "name": "sql-query-auditor",
                        "description": (
                            "Audit SQL queries for index scans, N+1 patterns, and SQL injection. "
                            "USE FOR: reviewing SQL queries, optimizing Postgres/SQLite queries."
                        ),
                        "body": (
                            "# SQL Query Auditor\n\n"
                            "## Step 1: Inspect Execution Plan\n"
                            "- Check full table scans, missing indexes, and Cartesian joins.\n\n"
                            "## Step 2: Security & Rewrites\n"
                            "- Flag raw string interpolation and suggest parameterized queries."
                        ),
                        "category": "developer",
                        "tags": ["sql", "postgres", "sqlite", "performance"],
                    }
                )
                return httpx.Response(
                    200,
                    stream=_Stream(
                        [
                            {
                                "model": "suns3t:latest",
                                "message": {"role": "assistant", "content": ai_json},
                                "done": False,
                            },
                            {
                                "model": "suns3t:latest",
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                            },
                        ]
                    ),
                )
            return httpx.Response(404)

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=_DraftOllama()),
    )
    cfg = Settings(
        db_path=tmp_path / "skills_api.db",
        skills_dirs=[skills_root],
    )
    app = create_app(settings=cfg, ollama_client=ollama)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1) UI serves Skills sidebar nav & full Skills Studio modal
        home = await client.get("/")
        assert home.status_code == 200
        assert 'id="openSkillsBtn"' in home.text
        assert 'id="sidebarSkillsBadge"' in home.text
        assert 'id="skillsDialog"' in home.text
        assert 'id="skillAiDraftBtn"' in home.text

        # 2) Spec validation catches invalid name & reserved slash command
        bad_val = await client.post(
            "/api/skills/validate",
            json={
                "name": "Bad Name!",
                "description": "short",
                "body": "",
                "slash_command": "/search",
            },
        )
        assert bad_val.status_code == 200
        bv = bad_val.json()
        assert bv["valid"] is False
        assert bv["normalized_name"] == "bad-name"
        assert len(bv["errors"]) >= 3

        # 3) AI-assisted draft (skill-creator) + instant template draft
        ai_draft = await client.post(
            "/api/skills/draft",
            json={"goal": "Audit SQL queries for performance and security", "use_ai": True},
        )
        assert ai_draft.status_code == 200
        ad = ai_draft.json()
        assert ad["generated_by"] == "ai"
        assert ad["name"] == "sql-query-auditor"
        assert "USE FOR:" in ad["description"]

        tpl_draft = await client.post(
            "/api/skills/draft",
            json={"goal": "Format git release changelogs cleanly", "use_ai": False},
        )
        assert tpl_draft.status_code == 200
        assert tpl_draft.json()["generated_by"] == "template"

        # 4) Create skill via POST /api/skills
        created = await client.post(
            "/api/skills",
            json={
                "name": ad["name"],
                "description": ad["description"],
                "body": ad["body"],
                "category": ad["category"],
                "slash_command": "/sqlaudit",
                "tags": ad["tags"],
                "allowed_tools": ["read_file"],
            },
        )
        assert created.status_code == 201
        c_data = created.json()
        assert c_data["name"] == "sql-query-auditor"
        assert c_data["slash_command"] == "/sqlaudit"
        assert (skills_root / "sql-query-auditor" / "SKILL.md").exists()

        # Duplicate creation without overwrite returns 409
        dup = await client.post(
            "/api/skills",
            json={
                "name": ad["name"],
                "description": ad["description"],
                "body": ad["body"],
            },
        )
        assert dup.status_code == 409

        # 5) Bundled resources PUT / GET / DELETE + path traversal guard
        put_res = await client.put(
            "/api/skills/sql-query-auditor/resources/references/index-rules.md",
            json={"content": "# Index Rules\nAlways cover WHERE + ORDER BY columns.\n"},
        )
        assert put_res.status_code == 200
        get_res = await client.get(
            "/api/skills/sql-query-auditor/resources/references/index-rules.md"
        )
        assert get_res.status_code == 200
        assert "WHERE + ORDER BY" in get_res.json()["content"]

        # Reject invalid resource prefix
        bad_res = await client.put(
            "/api/skills/sql-query-auditor/resources/outside.txt",
            json={"content": "nope"},
        )
        assert bad_res.status_code == 422

        # 6) Disable toggle persists cleanly across SkillRegistry restarts!
        toggled = await client.patch(
            "/api/skills/sql-query-auditor",
            json={"enabled": False},
        )
        assert toggled.status_code == 200
        assert toggled.json()["enabled"] is False

        reloaded_reg = SkillRegistry(
            [skills_root],
            state_path=cfg.db_path.expanduser().resolve().parent / "skills_state.json",
        )
        assert reloaded_reg.is_enabled("sql-query-auditor") is False
        assert reloaded_reg.get_by_slash("/sqlaudit", include_disabled=False) is None

        # Delete resource & delete skill
        del_res = await client.delete(
            "/api/skills/sql-query-auditor/resources/references/index-rules.md"
        )
        assert del_res.status_code == 200
        del_skill = await client.delete("/api/skills/sql-query-auditor")
        assert del_skill.status_code == 200
        assert not (skills_root / "sql-query-auditor").exists()

    await ollama.aclose()


@pytest.mark.asyncio
async def test_slash_skill_creator_e2e_creates_live_skill_via_agent_tool(tmp_path: Path) -> None:
    """E2E: `/skill-creator` activates skill-creator, lets model call `create_skill`, persists!"""
    # Copy real skill-creator into isolated temp skills dir
    skills_root = tmp_path / "skills"
    sc_dir = skills_root / "skill-creator"
    sc_dir.mkdir(parents=True)
    (sc_dir / "SKILL.md").write_text(
        (REPO_ROOT / "skills" / "skill-creator" / "SKILL.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    class _SkillCreatorOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "suns3t:latest"}]})
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "2B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                self.payloads.append(body)
                sys_text = body["messages"][0]["content"]
                tool_names = [t["function"]["name"] for t in (body.get("tools") or [])]

                if body.get("tools") and "create_skill" in tool_names:
                    assert "[Active Skill: skill-creator]" in sys_text
                    chunks = [
                        {
                            "model": "suns3t:latest",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_mk_skill",
                                        "function": {
                                            "name": "create_skill",
                                            "arguments": {
                                                "name": "changelog-writer",
                                                "description": (
                                                    "Write crisp Keep-a-Changelog release notes "
                                                    "grouped by Added, Changed, and Fixed. "
                                                    "USE FOR: release notes, git changelogs."
                                                ),
                                                "body": (
                                                    "# Changelog Writer\n\n"
                                                    "1. Group Added, Changed, Fixed.\n"
                                                    "2. Lead every bullet with user impact."
                                                ),
                                                "slash_command": "/changelog",
                                                "category": "developer",
                                            },
                                        },
                                    }
                                ],
                            },
                            "done": False,
                        },
                        {
                            "model": "suns3t:latest",
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                chunks = [
                    {
                        "model": "suns3t:latest",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Created and activated the `changelog-writer` skill (`/changelog`)."
                            ),
                        },
                        "done": False,
                    },
                    {
                        "model": "suns3t:latest",
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))
            return httpx.Response(404)

    fake_ollama = _SkillCreatorOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    cfg = Settings(
        db_path=tmp_path / "sc_e2e.db",
        skills_dirs=[skills_root],
        enable_fast_orchestrator=False,
    )
    app = create_app(settings=cfg, ollama_client=ollama)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={
                "text": "/skill-creator Create a changelog-writer skill for release notes",
                "model": "suns3t:latest",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # Active skill status emitted + create_skill tool ran!
        status_descs = [d.get("description", "") for n, d in events if n == "tool.status"]
        assert any("Active Skill · skill-creator" in s for s in status_descs)
        assert any(n == "tool.call" and d.get("name") == "create_skill" for n, d in events)

        # New skill is immediately persisted & listed by GET /api/skills!
        skills_resp = await client.get("/api/skills")
        assert skills_resp.status_code == 200
        by_name = {s["name"]: s for s in skills_resp.json()}
        assert "changelog-writer" in by_name
        assert by_name["changelog-writer"]["slash_command"] == "/changelog"

    await ollama.aclose()
