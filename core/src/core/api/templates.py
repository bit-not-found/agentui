"""REST API for extensible Markdown reader & publication templates."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from core.templates.registry import (
    MarkdownTemplateLayout,
    MarkdownTemplateRegistry,
    MarkdownTemplateSpec,
    MarkdownTemplateTypography,
    PaperTone,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/templates", tags=["templates"])


class SaveTemplateRequest(BaseModel):
    """Strict DTO for adding or updating a Markdown transformation template."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=2, max_length=49)
    name: str = Field(min_length=1, max_length=80)
    tagline: str = Field(default="", max_length=160)
    description: str = Field(default="", max_length=400)
    category: str = Field(default="editorial", max_length=32)
    icon: str = Field(default="document", max_length=32)
    accent: str = Field(default="#a78bfa", max_length=32)
    paper_default: PaperTone = "light"
    supports_paper_texture: bool = True
    order: int = Field(default=75, ge=0, le=999)
    layout: MarkdownTemplateLayout = Field(default_factory=MarkdownTemplateLayout)
    typography: MarkdownTemplateTypography = Field(default_factory=MarkdownTemplateTypography)
    custom_css: str = Field(default="", max_length=20_000)


class TemplateListResponse(BaseModel):
    templates_dir: str
    templates: list[MarkdownTemplateSpec]


def _get_registry(request: Request) -> MarkdownTemplateRegistry:
    return request.app.state.template_registry


@router.get("", response_model=TemplateListResponse)
async def list_templates(request: Request) -> TemplateListResponse:
    """List all built-in and user-added Markdown templates (live-reloaded from disk)."""
    registry = _get_registry(request)
    return TemplateListResponse(
        templates_dir=str(registry.templates_dir),
        templates=registry.list_templates(),
    )


@router.get("/{template_id}", response_model=MarkdownTemplateSpec)
async def get_template(request: Request, template_id: str) -> MarkdownTemplateSpec:
    """Return a single Markdown template specification by ID."""
    registry = _get_registry(request)
    spec = registry.get_template(template_id)
    if spec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template '{template_id}' not found",
        )
    return spec


@router.post("", response_model=MarkdownTemplateSpec, status_code=status.HTTP_201_CREATED)
async def save_template(
    request: Request,
    body: SaveTemplateRequest,
) -> MarkdownTemplateSpec:
    """Create or update a Markdown template JSON file in templates/markdown/."""
    registry = _get_registry(request)
    try:
        spec = MarkdownTemplateSpec.model_validate(body.model_dump())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    saved = registry.save_template(spec)
    logger.info("Saved markdown template id=%s", saved.id)
    return saved


@router.delete("/{template_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_template(request: Request, template_id: str) -> None:
    """Delete a user-created custom Markdown template."""
    registry = _get_registry(request)
    try:
        deleted = registry.delete_template(template_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Custom template '{template_id}' not found",
        )
    logger.info("Deleted custom markdown template id=%s", template_id)
