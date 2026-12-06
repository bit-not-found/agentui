"""Tools and interactive approval API routes (PLAN.md section 11)."""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from core.agent.approvals import ApprovalDecision, ApprovalManager
from core.tools.base import Tool
from core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["tools"])


class ToolInfoResponse(BaseModel):
    id: str
    name: str
    description: str
    parameters: dict[str, Any]
    source: str
    enabled: bool
    requires_approval: bool


class ToolListResponse(BaseModel):
    tools: list[ToolInfoResponse]


class UpdateToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    requires_approval: bool | None = None


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: ApprovalDecision


class ApprovalDecisionResponse(BaseModel):
    approval_id: str
    decision: Literal["approve", "deny", "always_allow"]
    resolved: bool


def _to_tool_info(tool: Tool) -> ToolInfoResponse:
    return ToolInfoResponse(
        id=tool.id,
        name=tool.name,
        description=tool.description,
        parameters=tool.parameters,
        source=tool.source.value,
        enabled=tool.enabled,
        requires_approval=tool.requires_approval,
    )


def _get_registry(request: Request) -> ToolRegistry:
    return request.app.state.registry


def _get_approvals(request: Request) -> ApprovalManager:
    return request.app.state.approvals


@router.get("/tools", response_model=ToolListResponse)
async def list_tools(request: Request) -> ToolListResponse:
    """List all registered tools across all sources."""
    registry = _get_registry(request)
    return ToolListResponse(tools=[_to_tool_info(t) for t in registry.list_tools()])


@router.patch("/tools/{tool_id:path}", response_model=ToolInfoResponse)
async def update_tool(
    request: Request,
    tool_id: str,
    body: UpdateToolRequest,
) -> ToolInfoResponse:
    """Enable/disable a tool or update its approval requirement."""
    registry = _get_registry(request)
    tool = registry.get_by_id(tool_id) or registry.get(tool_id)
    if tool is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Tool '{tool_id}' not found",
        )
    if body.enabled is not None:
        tool.enabled = body.enabled
    if body.requires_approval is not None:
        tool.requires_approval = body.requires_approval
    logger.info(
        "Updated tool_id=%s enabled=%s requires_approval=%s",
        tool.id,
        tool.enabled,
        tool.requires_approval,
    )
    return _to_tool_info(tool)


@router.post("/approvals/{approval_id}", response_model=ApprovalDecisionResponse)
async def answer_approval(
    request: Request,
    approval_id: str,
    body: ApprovalDecisionRequest,
) -> ApprovalDecisionResponse:
    """Approve, deny, or always-allow a pending tool call."""
    approvals = _get_approvals(request)
    resolved = approvals.resolve(approval_id, body.decision)
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Pending approval '{approval_id}' not found or already resolved",
        )
    return ApprovalDecisionResponse(
        approval_id=approval_id,
        decision=body.decision,
        resolved=True,
    )
