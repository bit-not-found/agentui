"""Local Ollama Deep-Research LLM Council Tool (`consult_council` / `/council`).

Runs a sequential 3-model autonomous coding-agent-style Council:
1. Each of the 3 Council Members runs ONE AT A TIME sequentially on its own local Ollama
   model with its own isolated context, its own isolated MEMORILLA latent memory & private
   Markdown archive (never polluting the user's normal archive!), and its own research tools
   (`council_web_search`, `council_fetch_url`, `council_read_archive`, `council_todo`).
2. Each Council Member conducts deep multi-query live research across reputable sources and
   produces a full academic essay/report using strict Harvard inline citations `(Org, Year)`
   and an alphabetical Harvard Reference List, streamed into its own collapsible UI drawer.
3. After all 3 members finish, Anonymized Peer Review audits factual rigor, source quality,
   and contradictions before handing the Master Harvard Dossier to the Final Chairperson.
"""

from __future__ import annotations

import logging
from typing import Literal

from core.agent.council_agent import (
    CouncilMemberSpec,
    DeepCouncilRunner,
    compute_consensus_order,
    parse_ranking_from_text,
    resolve_council_members,
    strip_inline_think,
)
from core.agent.events import RunEvent
from core.config import Settings
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient
from core.memory.council_memory import CouncilMemberMemoryPool
from core.rag.crawler import WebCrawler
from core.rag.search import WebSearchClient
from core.tools.base import ToolContext, ToolResult, ToolSource
from core.tools.native import build_tool_from_callable
from core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "CouncilMemberSpec",
    "compute_consensus_order",
    "parse_ranking_from_text",
    "register_council_tool",
    "resolve_council_members",
    "strip_inline_think",
]


def register_council_tool(
    registry: ToolRegistry,
    *,
    settings: Settings,
    ollama: OllamaClient,
    model_manager: ModelManager,
    search_client: WebSearchClient | None = None,
    crawler: WebCrawler | None = None,
    council_memory_pool: CouncilMemberMemoryPool | None = None,
) -> None:
    """Register the native Deep-Research Sequential LLM Council tool (`consult_council`)."""
    active_search = search_client or WebSearchClient(
        searxng_url=settings.searxng_url,
        timeout_seconds=settings.web_fetch_timeout_seconds,
    )
    active_crawler = crawler or WebCrawler(
        crawl4ai_url=settings.crawl4ai_url,
        crawl4ai_api_token=settings.crawl4ai_api_token,
        timeout_seconds=settings.web_fetch_timeout_seconds,
    )
    active_pool = council_memory_pool or CouncilMemberMemoryPool(
        settings.resolved_council_memory_dir
    )

    runner = DeepCouncilRunner(
        settings=settings,
        ollama=ollama,
        model_manager=model_manager,
        search_client=active_search,
        crawler=active_crawler,
        memory_pool=active_pool,
    )

    async def consult_council(
        topic: str,
        models: str = "",
        mode: Literal["auto", "perspectives", "models"] = "auto",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Convene a Multi-Angle Autonomous Research Council:
        (1) Each of 3 Council Researchers runs sequentially on the active model (or multiple
        models when requested) with its own model-first search loop, live web search, and
        isolated private MEMORILLA archive — searching, questioning results, and cross-verifying
        multiple queries until grounded across independent sources;
        (2) Anonymized Cross-Check Audit checks factual consistency & contradictions;
        (3) Hands the Unified Verified Sources dossier to the Final Chairperson for a clean,
        scannable Markdown answer with inline `[1]`, `[2]` citations and no reference list.

        :param topic: Research question or complex topic to investigate from all angles
        :param models: Optional comma-separated local Ollama model IDs or 'all'
        :param mode: 'auto' (selected model across 3 researcher angles), 'models', or 'perspectives'
        """
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            return ToolResult(ok=False, content="Council topic cannot be empty.", error="empty")

        call_id = str(ctx.valves.get("_call_id", "consult_council")) if ctx else "consult_council"
        active_model = (
            str(ctx.valves.get("_model") or settings.default_model)
            if ctx
            else settings.default_model
        )
        num_ctx = (
            int(ctx.valves.get("_num_ctx") or settings.default_num_ctx)
            if ctx
            else settings.default_num_ctx
        )
        think_override = ctx.valves.get("_think") if ctx else None
        incognito = bool(ctx.valves.get("_incognito")) if ctx else False

        async def _emit(ev: RunEvent) -> None:
            if ctx is not None:
                await ctx.emit(ev)

        result = await runner.run_council(
            topic=cleaned_topic,
            active_model=active_model,
            models_arg=models,
            mode=mode,
            num_ctx=num_ctx,
            think_override=think_override,
            incognito=incognito,
            call_id=call_id,
            emit=_emit,
        )

        valid_reports = [m for m in result.members if m.report_text.strip()]
        if not valid_reports:
            errs = "; ".join(f"{m.spec.label}: {m.error or 'failed'}" for m in result.members)
            await _emit(
                RunEvent.tool_status(
                    id=call_id,
                    description=f"Deep Council failed ({errs[:100]}).",
                    done=True,
                )
            )
            return ToolResult(
                ok=False,
                content=f"Deep-Research LLM Council could not complete any member report: {errs}",
                error="council_failed",
            )

        return ToolResult(ok=True, content=result.dossier_for_chairperson)

    registry.register(
        build_tool_from_callable(
            consult_council,
            tool_id="native:consult_council",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            compact_description=(
                "Convene a 3-researcher sequential Research Council (each member runs its own "
                "model-first web search loop + isolated Memorilla archive to verify facts from "
                "distinct angles) and returns a cross-checked dossier with inline citations."
            ),
            compact_parameters={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Research topic or question for the Council.",
                    },
                    "models": {
                        "type": "string",
                        "description": "Optional comma-separated local Ollama models or 'all'.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "perspectives", "models"],
                        "description": "Default 'auto' uses active model across 3 angles.",
                    },
                },
                "required": ["topic"],
            },
        )
    )
