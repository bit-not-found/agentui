"""Interactive tool approval manager (PLAN.md sections 7, 11, 14, 17)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from core.agent.events import RunEvent

logger = logging.getLogger(__name__)

ApprovalDecision = Literal["approve", "deny", "always_allow"]


@dataclass
class PendingApproval:
    id: str
    run_id: str
    tool_name: str
    arguments: dict[str, Any]
    future: asyncio.Future[ApprovalDecision]


class ApprovalManager:
    """Coordinates interactive tool approvals resolved by POST /api/approvals/{id}."""

    def __init__(self, *, timeout_seconds: float = 120.0) -> None:
        self._timeout = timeout_seconds
        self._pending: dict[str, PendingApproval] = {}
        self._always_allowed_tools: set[str] = set()

    def is_always_allowed(self, tool_name: str) -> bool:
        return tool_name in self._always_allowed_tools

    def get_pending(self, approval_id: str) -> PendingApproval | None:
        return self._pending.get(approval_id)

    def resolve(self, approval_id: str, decision: ApprovalDecision) -> bool:
        """Resolve a pending approval request from the API."""
        pending = self._pending.get(approval_id)
        if pending is None or pending.future.done():
            return False
        if decision == "always_allow":
            self._always_allowed_tools.add(pending.tool_name)
        pending.future.set_result(decision)
        logger.info(
            "Resolved approval_id=%s tool=%s decision=%s",
            approval_id,
            pending.tool_name,
            decision,
        )
        return True

    def cancel_for_run(self, run_id: str) -> None:
        """Cancel any pending approval futures belonging to a cancelled run."""
        for approval_id, pending in list(self._pending.items()):
            if pending.run_id == run_id and not pending.future.done():
                pending.future.cancel()
                self._pending.pop(approval_id, None)

    async def ask(
        self,
        *,
        run_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        emit: Callable[[RunEvent], Awaitable[None]] | None = None,
    ) -> tuple[bool, str]:
        """Request user approval for a tool call.

        Returns `(approved: bool, approved_by: str)`.
        """
        if tool_name in self._always_allowed_tools:
            return True, "always_allow"

        approval_id = f"apr_{uuid.uuid4().hex[:14]}"
        loop = asyncio.get_running_loop()
        future: asyncio.Future[ApprovalDecision] = loop.create_future()
        self._pending[approval_id] = PendingApproval(
            id=approval_id,
            run_id=run_id,
            tool_name=tool_name,
            arguments=arguments,
            future=future,
        )

        if emit is not None:
            await emit(
                RunEvent.approval_request(
                    id=approval_id,
                    tool=tool_name,
                    arguments=arguments,
                    kind="approval",
                )
            )

        logger.info("Awaiting approval_id=%s run_id=%s tool=%s", approval_id, run_id, tool_name)
        try:
            decision = await asyncio.wait_for(future, timeout=self._timeout)
        except TimeoutError:
            logger.info("Approval timed out approval_id=%s tool=%s", approval_id, tool_name)
            return False, "timeout"
        finally:
            self._pending.pop(approval_id, None)

        if decision in ("approve", "always_allow"):
            return True, decision
        return False, "denied"
