"""Agent Skills folder discovery and XML-escaped progressive disclosure (PLAN.md section 9)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from core.skills.parser import SkillSpec, parse_skill_md

logger = logging.getLogger(__name__)


def discover_skills(roots: Sequence[Path]) -> list[SkillSpec]:
    """Scan configured skill directories for valid `<name>/SKILL.md` folders."""
    discovered: dict[str, SkillSpec] = {}
    for root in roots:
        resolved_root = root.expanduser().resolve()
        if not resolved_root.exists() or not resolved_root.is_dir():
            continue
        for child in sorted(resolved_root.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith("."):
                continue
            skill_md = child / "SKILL.md"
            if not skill_md.exists():
                continue
            try:
                spec = parse_skill_md(child)
                discovered[spec.name] = spec
            except Exception as exc:
                logger.warning("Skipping invalid skill in %s: %s", child, exc)
    return list(discovered.values())


def format_skills_index_xml(skills: Sequence[SkillSpec]) -> str:
    """Format compact XML-escaped startup skill catalog (~80 tokens per skill)."""
    if not skills:
        return ""
    lines = ["<available_skills>"]
    for s in skills:
        slash_attr = f' slash="{xml_escape(s.slash_command)}"' if s.slash_command else ""
        lines.append(
            f'  <skill name="{xml_escape(s.name)}"{slash_attr}>{xml_escape(s.description)}</skill>'
        )
    lines.append("</available_skills>")
    return "\n".join(lines)
