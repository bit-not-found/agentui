"""Sequential 3-Pass Council ("Higher-Arc Think") Pipeline.

Instead of printing raw step-by-step scaffolding or stopping after one thin search, every
multi-source web research turn flows through three clean passes:
  - Pass 1 (Collapsible): Synthesizes initial findings & claims from Round 1 searches.
  - Pass 2 (Collapsible): Independent skeptical model pass audits Pass 1 for factual errors,
    misreadings, and missing angles/reasons, then outputs 1-2 targeted independent
    `web_search` queries that the harness executes to close every blind spot.
  - Pass 3 (Visible Answer): Full final model run receiving Pass 1 findings + Pass 2
    fact-check corrections + ALL Unified Sources [1]..[M] to deliver ONE clean,
    authoritative answer with zero leaked step instructions or fake headers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from core.llm.adapter import ModelCapabilities, build_chat_payload
from core.rag.query_analyzer import get_datetime_context
from core.schemas import RunOptions

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)


@dataclass(frozen=True)
class Pass2AuditResult:
    """Structured audit produced by the independent Pass 2 fact-checker."""

    fact_checks: list[str] = field(default_factory=list)
    missing_angles: list[str] = field(default_factory=list)
    verify_queries: list[str] = field(default_factory=list)
    raw_summary: str = ""

    def format_for_stage_drawer(self) -> str:
        lines: list[str] = []
        if self.fact_checks:
            lines.append("Fact-Check & Corrections:")
            for item in self.fact_checks[:4]:
                lines.append(f"- {item}")
        if self.missing_angles:
            if lines:
                lines.append("")
            lines.append("Blind Spots / Missing Angles Identified:")
            for item in self.missing_angles[:4]:
                lines.append(f"- {item}")
        if self.verify_queries:
            if lines:
                lines.append("")
            lines.append("Independent Verification Searches:")
            for q in self.verify_queries:
                lines.append(f"- web_search: {q}")
        if not lines and self.raw_summary:
            return self.raw_summary
        return "\n".join(lines).strip()

    def format_for_pass3_dossier(self, max_chars: int = 560) -> str:
        parts: list[str] = []
        if self.fact_checks:
            parts.append("Corrections/Verifications: " + "; ".join(self.fact_checks[:4]))
        if self.missing_angles:
            parts.append("Additional Angles Investigated: " + "; ".join(self.missing_angles[:4]))
        if not parts and self.raw_summary:
            parts.append(self.raw_summary)
        text = "\n".join(parts).strip()
        if len(text) > max_chars:
            text = text[: max_chars - 1].rstrip() + "…"
        return text


def build_pass1_draft_messages(
    *,
    user_question: str,
    pass1_dossier: str,
    timezone_name: str | None = None,
    incognito: bool = False,
) -> list[dict[str, Any]]:
    """Build a focused Pass 1 prompt that extracts verified initial findings (never user-facing)."""
    dt = get_datetime_context(timezone_name)
    privacy_note = " Off-the-record private session." if incognito else ""
    system = (
        "You are Pass 1 (Initial Research Analyst) of a 3-pass sequential research council."
        f"{privacy_note} Today is {dt.date} ({dt.day_name}).\n"
        "Keep hidden thinking ultra-short (1-2 lines). Output a compact, high-signal findings "
        "brief (5-8 concise bullets max, citing exact [N] source numbers) covering ONLY facts "
        "explicitly backed by the sources below. Also note 1-2 gaps or claims that still need "
        "deeper verification. Do NOT write 'Step 1/Step 2' instructions or 'Final Answer'."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": pass1_dossier},
    ]


def build_pass2_audit_messages(
    *,
    user_question: str,
    pass1_findings: str,
    source_index_summary: str,
    prior_queries: list[str],
    todo_summary: str = "",
    timezone_name: str | None = None,
    incognito: bool = False,
) -> list[dict[str, Any]]:
    """Build Pass 2: an independent skeptical fact-checker & multi-query blind-spot searcher."""
    dt = get_datetime_context(timezone_name)
    privacy_note = " Off-the-record 18+ session." if incognito else ""
    system = (
        "You are Pass 2 (Independent Fact-Checker & Blind-Spot Investigator) of a 3-pass "
        f"sequential research council.{privacy_note} Today is {dt.date} ({dt.day_name}).\n"
        "Your job is to CRITICALLY AUDIT Pass 1's findings and run YOUR OWN focused searches "
        "covering areas Pass 1 missed before the Final Pass answers:\n"
        "1. Check if Pass 1 misread any source, overstated a claim, or used an outdated figure.\n"
        "2. Identify 2-3 specific areas, subtopics, criticisms, or counterarguments Pass 1 MISSED "
        "(e.g. pacing, story, mechanics, performance, pricing, edge cases, or newer updates).\n"
        "3. Propose 2-3 NEW, distinct, laser-focused `web_search` queries (3-8 words each, ONE "
        "specific subtopic per query — NEVER one sweeping query or duplicate prior query).\n"
        "Keep hidden thinking ultra-short (1-2 lines), then output ONLY ONE JSON object:\n"
        '{"fact_checks":["..."],"missing_angles":["..."],'
        '"verify_queries":["query 1","query 2","query 3"]}'
    )
    prior_q_str = ", ".join(prior_queries[:8]) if prior_queries else "(none)"
    todo_section = (
        f"\n\nActive Research Todo Checklist:\n{todo_summary.strip()[:500]}"
        if todo_summary.strip()
        else ""
    )
    user_content = (
        f"User Question:\n{user_question.strip()}\n\n"
        f"Prior Search Queries Already Run (do NOT repeat):\n{prior_q_str}"
        f"{todo_section}\n\n"
        f"Pass 1 Findings To Audit:\n{pass1_findings.strip()[:1200]}\n\n"
        f"Current Sources Summary:\n{source_index_summary.strip()[:1200]}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]


def build_council_pass_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    caps: ModelCapabilities,
    default_num_ctx: int,
    default_keep_alive: str,
    max_tokens: int = 340,
    temperature: float = 0.0,
    think_override: bool | None = None,
) -> dict[str, Any]:
    """Construct a zero-weight-reload Ollama payload with abstracted thinking kept enabled."""
    eff_think: bool | None = None
    if caps.supports_thinking:
        eff_think = think_override is not False
    return build_chat_payload(
        model=model,
        messages=messages,
        tools=None,
        options=RunOptions(
            temperature=temperature,
            num_predict=max_tokens,
            num_ctx=default_num_ctx,
            keep_alive=default_keep_alive,
        ),
        default_num_ctx=default_num_ctx,
        default_keep_alive=default_keep_alive,
        think=eff_think,
        caps=caps,
        stream=True,
    )


def parse_pass2_audit(
    raw_text: str,
    *,
    prior_queries: list[str] | None = None,
    max_queries: int = 3,
) -> Pass2AuditResult | None:
    """Parse Pass 2's JSON audit + independent verification queries cleanly."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    candidates: list[str] = []
    for match in _FENCE_JSON_RE.finditer(cleaned):
        candidates.append(match.group(1))
    if cleaned.startswith("{") and cleaned.endswith("}"):
        candidates.insert(0, cleaned)
    else:
        first_b = cleaned.find("{")
        last_b = cleaned.rfind("}")
        if first_b != -1 and last_b > first_b:
            candidates.append(cleaned[first_b : last_b + 1])

    prior_norm = {" ".join(q.lower().split()) for q in (prior_queries or []) if q}

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue

        def _clean_list(val: Any, limit: int, max_len: int) -> list[str]:
            if not isinstance(val, list):
                return []
            out: list[str] = []
            for item in val:
                s = " ".join(str(item or "").split()).strip()
                if s and s not in out:
                    out.append(s[:max_len])
                if len(out) >= limit:
                    break
            return out

        fact_checks = _clean_list(obj.get("fact_checks"), 4, 220)
        missing_angles = _clean_list(obj.get("missing_angles"), 4, 220)
        raw_queries = _clean_list(
            obj.get("verify_queries") or obj.get("queries") or obj.get("searches"),
            max_queries + 2,
            100,
        )
        verify_queries: list[str] = []
        for q in raw_queries:
            q_norm = " ".join(q.lower().split())
            if q_norm and q_norm not in prior_norm:
                prior_norm.add(q_norm)
                verify_queries.append(q)
            if len(verify_queries) >= max_queries:
                break

        if fact_checks or missing_angles or verify_queries:
            return Pass2AuditResult(
                fact_checks=fact_checks,
                missing_angles=missing_angles,
                verify_queries=verify_queries,
            )

    # Graceful non-JSON fallback: preserve concise prose audit without crashing
    plain = " ".join(cleaned.split()).strip()[:320]
    return Pass2AuditResult(raw_summary=plain) if plain else None
