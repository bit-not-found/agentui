"""Agent Skills Management REST API, Skill Creator AI Drafter, and Media Curator UI bridge."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field

from core.llm.adapter import build_chat_payload, parse_chat_chunk
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient
from core.schemas import RunOptions
from core.skills.parser import SkillSpec, normalize_skill_name
from core.skills.runtime import SkillRegistry
from core.tools.media_curator import MediaCuratorClient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["skills"])

_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


class SkillInfoResponse(BaseModel):
    name: str
    description: str
    enabled: bool = True
    category: str = "custom"
    source: str = "local"
    license: str | None = None
    slash_command: str | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    line_count: int = 0
    body_preview: str = ""


class SkillDetailResponse(SkillInfoResponse):
    body: str
    raw_markdown: str = ""
    warnings: list[str] = Field(default_factory=list)


class SkillCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(..., min_length=1, max_length=1024)
    body: str = Field(..., min_length=1, max_length=120_000)
    license: str | None = Field(default="Apache-2.0", max_length=64)
    allowed_tools: list[str] = Field(default_factory=list)
    slash_command: str | None = Field(default=None, max_length=40)
    category: str = Field(default="custom", max_length=40)
    tags: list[str] = Field(default_factory=list)
    resources: dict[str, str] | None = None
    overwrite: bool = False


class SkillUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None = Field(default=None, min_length=1, max_length=1024)
    body: str | None = Field(default=None, min_length=1, max_length=120_000)
    license: str | None = Field(default=None, max_length=64)
    allowed_tools: list[str] | None = None
    slash_command: str | None = Field(default=None, max_length=40)
    clear_slash: bool = False
    category: str | None = Field(default=None, max_length=40)
    tags: list[str] | None = None
    enabled: bool | None = None


class SkillValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="", max_length=120)
    description: str = Field(default="", max_length=2000)
    body: str = Field(default="", max_length=120_000)
    slash_command: str | None = Field(default=None, max_length=40)
    allowed_tools: list[str] = Field(default_factory=list)


class SkillValidateResponse(BaseModel):
    valid: bool
    normalized_name: str
    line_count: int
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SkillDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(..., min_length=4, max_length=2000)
    name: str | None = Field(default=None, max_length=80)
    category: str = Field(default="custom", max_length=40)
    slash_command: str | None = Field(default=None, max_length=40)
    allowed_tools: list[str] = Field(default_factory=list)
    model: str | None = Field(default=None, max_length=200)
    use_ai: bool = True


class SkillDraftResponse(BaseModel):
    name: str
    description: str
    body: str
    category: str = "custom"
    slash_command: str | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    generated_by: Literal["ai", "template"] = "template"
    warnings: list[str] = Field(default_factory=list)


class SkillResourceWriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(..., max_length=200_000)


class MediaMyListToggleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["flixhq", "curd"] = "flixhq"
    url: str = Field(..., min_length=1, max_length=2000)
    title: str = Field(..., min_length=1, max_length=300)
    type: Literal["movie", "tv", "anime"] = "movie"
    year: str | None = None
    image: str | None = None
    quality: str | None = None


def _get_registry(request: Request) -> SkillRegistry:
    skill_registry: SkillRegistry | None = getattr(request.app.state, "skill_registry", None)
    if skill_registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Skill registry is not initialized.",
        )
    return skill_registry


def _to_info(skill_registry: SkillRegistry, s: SkillSpec) -> SkillInfoResponse:
    preview = " ".join(s.body.split())[:180]
    return SkillInfoResponse(
        name=s.name,
        description=s.description,
        enabled=skill_registry.is_enabled(s.name),
        category=s.category,
        source=s.source,
        license=s.license,
        slash_command=s.slash_command,
        allowed_tools=s.allowed_tools,
        tags=s.tags,
        resources=s.resources,
        line_count=s.line_count,
        body_preview=preview,
    )


def _to_detail(
    skill_registry: SkillRegistry, s: SkillSpec, *, warnings: list[str] | None = None
) -> SkillDetailResponse:
    raw_md = ""
    if s.skill_md_path.exists():
        raw_md = s.skill_md_path.read_text(encoding="utf-8", errors="replace")
    base = _to_info(skill_registry, s)
    return SkillDetailResponse(
        **base.model_dump(),
        body=s.body,
        raw_markdown=raw_md,
        warnings=list(warnings or ()),
    )


def _build_template_draft(body: SkillDraftRequest) -> SkillDraftResponse:
    """Instant, spec-compliant `skill-creator` scaffold when AI drafting is off or unavailable."""
    goal = " ".join(body.goal.split()).strip()
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", goal.lower()) if len(w) >= 3]
    inferred_name = normalize_skill_name(body.name or "-".join(words[:3]) or "custom-skill")
    title = " ".join(part.capitalize() for part in inferred_name.split("-"))
    slash = body.slash_command.strip().lower() if body.slash_command else None
    if slash and not slash.startswith("/"):
        slash = f"/{slash}"
    tags = list(dict.fromkeys([body.category.lower(), *words[:4]]))[:5]
    desc = (
        f"Structured agent workflow for: {goal[:300]}. "
        f"USE FOR: requests involving {', '.join(words[:5]) or inferred_name}, "
        "producing consistent, high-precision outputs."
    )[:1024]
    instructions = (
        f"# {title} Skill\n\n"
        f"Execute the following workflow whenever the user's task matches: **{goal}**.\n\n"
        "## Step 1: Clarify Scope & Inputs\n"
        "- Identify the user's exact goal, target format, and key constraints before drafting.\n"
        "- Verify current or external facts using available tools rather than guessing.\n\n"
        "## Step 2: Core Execution Workflow\n"
        "- Break complex work into clear, ordered stages and address every requirement directly.\n"
        "- Apply domain best practices, concrete examples, and clean structure.\n"
        "- Flag assumptions, edge cases, or missing information explicitly.\n\n"
        "## Step 3: Quality Check & Output Format\n"
        "- Present the final deliverable in crisp, scannable Markdown with zero fluff.\n"
        "- Double-check accuracy, completeness, and alignment with the user's constraints.\n"
    )
    return SkillDraftResponse(
        name=inferred_name,
        description=desc,
        body=instructions,
        category=(body.category or "custom").strip().lower(),
        slash_command=slash,
        allowed_tools=list(body.allowed_tools),
        tags=tags,
        generated_by="template",
        warnings=[],
    )


async def _draft_skill_with_ollama(
    request: Request, body: SkillDraftRequest
) -> SkillDraftResponse | None:
    """Use the local Ollama model + `skill-creator` rules to generate a crisp SKILL.md draft."""
    ollama: OllamaClient | None = getattr(request.app.state, "ollama", None)
    model_manager: ModelManager | None = getattr(request.app.state, "model_manager", None)
    settings = getattr(request.app.state, "settings", None)
    if ollama is None or model_manager is None or settings is None:
        return None

    model_name = (body.model or settings.default_model).strip()
    try:
        caps = await model_manager.get_capabilities(model_name)
    except Exception:
        return None

    sys_prompt = (
        "You are Anthropic's `skill-creator` meta-agent. Given a user's skill goal, output ONLY a "
        "valid JSON object with keys: `name` (kebab-case <=40 chars), `description` (<=450 chars, "
        "stating what it does AND explicit `USE FOR: ...` trigger cues), `body` (concise, "
        "imperative Markdown instructions with numbered workflow steps and quality rules, 25-80 "
        "lines), `category` (one of: document, design, developer, writing, media, meta, custom), "
        "and `tags` (list of 3-5 lowercase keywords). Output ONLY JSON, no markdown fences."
    )
    user_prompt = (
        f"Goal: {body.goal.strip()}\n"
        + (f"Preferred name: {body.name.strip()}\n" if body.name else "")
        + (f"Preferred category: {body.category}\n" if body.category else "")
        + (f"Preferred tools: {', '.join(body.allowed_tools)}\n" if body.allowed_tools else "")
        + "Return the JSON object now."
    )
    payload = build_chat_payload(
        model=model_name,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=None,
        options=RunOptions(
            temperature=0.25,
            num_predict=900,
            num_ctx=settings.default_num_ctx,
            keep_alive=settings.default_keep_alive,
        ),
        default_num_ctx=settings.default_num_ctx,
        default_keep_alive=settings.default_keep_alive,
        think=False if (caps.supports_thinking and False in caps.thinking_values) else None,
        caps=caps,
        stream=True,
    )

    chunks: list[str] = []
    stream_gen = ollama.chat_stream(payload)
    try:
        async with asyncio.timeout(45.0):
            async for raw_chunk in stream_gen:
                parsed = parse_chat_chunk(raw_chunk)
                if parsed.error:
                    return None
                if parsed.text_delta:
                    chunks.append(parsed.text_delta)
    except (TimeoutError, Exception) as exc:
        logger.debug("AI skill draft fell back to template (%s)", exc)
        return None
    finally:
        await stream_gen.aclose()

    raw_text = _THINK_RE.sub("", "".join(chunks)).strip()
    m = _JSON_OBJ_RE.search(raw_text)
    if not m:
        return None
    try:
        data: dict[str, Any] = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    draft_name = normalize_skill_name(str(body.name or data.get("name") or "custom-skill"))
    draft_desc = " ".join(str(data.get("description") or "").split()).strip()[:1024]
    draft_body = str(data.get("body") or "").strip()
    if not draft_name or not draft_desc or len(draft_body) < 30:
        return None

    draft_cat = str(data.get("category") or body.category or "custom").strip().lower()
    raw_tags = data.get("tags") or []
    draft_tags = (
        [str(t).strip().lower() for t in raw_tags if str(t).strip()][:6]
        if isinstance(raw_tags, list)
        else []
    )
    slash = body.slash_command.strip().lower() if body.slash_command else None
    if slash and not slash.startswith("/"):
        slash = f"/{slash}"

    return SkillDraftResponse(
        name=draft_name,
        description=draft_desc,
        body=draft_body,
        category=draft_cat,
        slash_command=slash,
        allowed_tools=list(body.allowed_tools),
        tags=draft_tags,
        generated_by="ai",
        warnings=[],
    )


@router.get("/skills", response_model=list[SkillInfoResponse])
async def list_skills(request: Request) -> list[SkillInfoResponse]:
    """List all discovered Agent Skills with enablement, category, slash command, and resources."""
    skill_registry: SkillRegistry | None = getattr(request.app.state, "skill_registry", None)
    if skill_registry is None:
        return []
    return [_to_info(skill_registry, s) for s in skill_registry.list_skills(include_disabled=True)]


@router.post("/skills/validate", response_model=SkillValidateResponse)
async def validate_skill(request: Request, body: SkillValidateRequest) -> SkillValidateResponse:
    """Validate draft skill fields against the Anthropic `skill-creator` / Agent Skills spec."""
    skill_registry = _get_registry(request)
    res = skill_registry.validate(
        name=body.name,
        description=body.description,
        body=body.body,
        slash_command=body.slash_command,
        allowed_tools=body.allowed_tools,
    )
    return SkillValidateResponse(
        valid=res.valid,
        normalized_name=res.normalized_name,
        line_count=res.line_count,
        errors=res.errors,
        warnings=res.warnings,
    )


@router.post("/skills/reload", response_model=list[SkillInfoResponse])
async def reload_skills(request: Request) -> list[SkillInfoResponse]:
    """Rescan configured `skills/` directories on disk and refresh the live registry."""
    skill_registry = _get_registry(request)
    skill_registry.reload()
    return [_to_info(skill_registry, s) for s in skill_registry.list_skills(include_disabled=True)]


@router.post("/skills/draft", response_model=SkillDraftResponse)
async def draft_skill(request: Request, body: SkillDraftRequest) -> SkillDraftResponse:
    """Generate a ready-to-edit SKILL.md draft via `skill-creator` (AI + template fallback)."""
    skill_registry = _get_registry(request)
    draft: SkillDraftResponse | None = None
    if body.use_ai:
        draft = await _draft_skill_with_ollama(request, body)
    if draft is None:
        draft = _build_template_draft(body)

    check = skill_registry.validate(
        name=draft.name,
        description=draft.description,
        body=draft.body,
        slash_command=draft.slash_command,
        allowed_tools=draft.allowed_tools,
    )
    draft.warnings = [*check.errors, *check.warnings]
    return draft


@router.get("/skills/{name}", response_model=SkillDetailResponse)
async def get_skill(request: Request, name: str) -> SkillDetailResponse:
    """Return full SKILL.md content, metadata, and bundled resource list for one skill."""
    skill_registry = _get_registry(request)
    spec = skill_registry.get(name, include_disabled=True)
    if spec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill '{name}' not found"
        )
    return _to_detail(skill_registry, spec)


@router.post("/skills", response_model=SkillDetailResponse, status_code=status.HTTP_201_CREATED)
async def create_skill(request: Request, body: SkillCreateRequest) -> SkillDetailResponse:
    """Validate and create a new `<name>/SKILL.md` skill folder on disk."""
    skill_registry = _get_registry(request)
    try:
        spec, warnings = skill_registry.create_skill(
            name=body.name,
            description=body.description,
            body=body.body,
            license_name=body.license,
            allowed_tools=body.allowed_tools,
            slash_command=body.slash_command,
            category=body.category,
            tags=body.tags,
            resources=body.resources,
            overwrite=body.overwrite,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (ValueError, PermissionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    return _to_detail(skill_registry, spec, warnings=warnings)


@router.patch("/skills/{name}", response_model=SkillDetailResponse)
async def update_skill(
    request: Request, name: str, body: SkillUpdateRequest
) -> SkillDetailResponse:
    """Update a skill's enabled state, metadata, or `SKILL.md` instructions."""
    skill_registry = _get_registry(request)
    try:
        spec, warnings = skill_registry.update_skill(
            name,
            description=body.description,
            body=body.body,
            license_name=body.license,
            allowed_tools=body.allowed_tools,
            slash_command=body.slash_command,
            clear_slash=body.clear_slash,
            category=body.category,
            tags=body.tags,
            enabled=body.enabled,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ValueError, PermissionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    return _to_detail(skill_registry, spec, warnings=warnings)


@router.delete("/skills/{name}")
async def delete_skill(request: Request, name: str) -> dict[str, object]:
    """Delete an installed skill folder cleanly from disk and reload the registry."""
    skill_registry = _get_registry(request)
    try:
        deleted = skill_registry.delete_skill(name)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Skill '{name}' not found"
        )
    return {"ok": True, "deleted": name.strip().lower()}


@router.get("/skills/{name}/resources/{rel_path:path}")
async def get_skill_resource(request: Request, name: str, rel_path: str) -> dict[str, str]:
    """Read a bundled resource file (`references/`, `scripts/`, `assets/`) inside a skill."""
    skill_registry = _get_registry(request)
    try:
        content = await skill_registry.read_resource(name, rel_path)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if content is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resource '{rel_path}' not found in skill '{name}'",
        )
    return {"name": name, "path": rel_path, "content": content}


@router.put("/skills/{name}/resources/{rel_path:path}")
async def put_skill_resource(
    request: Request, name: str, rel_path: str, body: SkillResourceWriteRequest
) -> dict[str, object]:
    """Create or update a bundled resource file under `references/`, `scripts/`, or `assets/`."""
    skill_registry = _get_registry(request)
    try:
        saved_path = skill_registry.write_resource(name, rel_path, body.content)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    return {"ok": True, "name": name, "path": saved_path}


@router.delete("/skills/{name}/resources/{rel_path:path}")
async def delete_skill_resource(request: Request, name: str, rel_path: str) -> dict[str, object]:
    """Delete a bundled resource file inside a skill."""
    skill_registry = _get_registry(request)
    try:
        removed = skill_registry.delete_resource(name, rel_path)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resource '{rel_path}' not found in skill '{name}'",
        )
    return {"ok": True, "name": name, "deleted": rel_path}


@router.post("/media-curator/mylist")
async def add_to_media_mylist(
    request: Request,
    body: MediaMyListToggleRequest,
) -> dict[str, object]:
    """Proxy one-click '+ My List' from Web UI (works over LAN/phone too!)."""
    media_client: MediaCuratorClient | None = getattr(request.app.state, "media_client", None)
    if media_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Media Curator client is not configured.",
        )
    try:
        res = await media_client.add_to_mylist(body.model_dump())
        return res
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Local Media Curator unreachable ({type(exc).__name__})",
        ) from exc


@router.delete("/media-curator/mylist")
async def remove_from_media_mylist(
    request: Request,
    url: str = Query(..., min_length=1, max_length=2000),
    provider: Literal["flixhq", "curd"] = Query(default="flixhq"),
) -> dict[str, object]:
    """Proxy one-click remove from My List in local Media Curator."""
    media_client: MediaCuratorClient | None = getattr(request.app.state, "media_client", None)
    if media_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Media Curator client is not configured.",
        )
    try:
        res = await media_client.remove_from_mylist(url=url, provider=provider)
        return res
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Local Media Curator unreachable ({type(exc).__name__})",
        ) from exc
