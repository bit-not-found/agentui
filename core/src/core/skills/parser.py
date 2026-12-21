"""SKILL.md YAML frontmatter parser, validator, and serializer (Agent Skills open spec)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SLASH_RE = re.compile(r"^/[a-z0-9][a-z0-9_-]{0,31}$")
_RESERVED_SLASH_COMMANDS = frozenset({"/search", "/council", "/archive", "/memory"})
_RESOURCE_SUBDIRS = ("references", "scripts", "assets")
_TRIGGER_HINTS = ("use for", "use when", "trigger", "when the user", "for creating", "for building")


@dataclass(frozen=True)
class SkillSpec:
    """Validated Agent Skill metadata and filesystem location."""

    name: str
    description: str
    root_dir: Path
    skill_md_path: Path
    body: str
    allowed_tools: list[str] = field(default_factory=list)
    slash_command: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    license: str | None = None
    category: str = "custom"
    source: str = "local"
    tags: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)
    line_count: int = 0


@dataclass(frozen=True)
class SkillValidationResult:
    """Structured validation result aligned with Anthropic's `skill-creator` specification."""

    valid: bool
    normalized_name: str
    line_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_skill_name(raw: str) -> str:
    """Convert free-text skill title into a valid kebab-case identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned[:64].strip("-")


def list_skill_resources(skill_dir: Path) -> list[str]:
    """Return sorted relative resource paths under `references/`, `scripts/`, `assets/`."""
    found: list[str] = []
    for sub in _RESOURCE_SUBDIRS:
        sub_dir = skill_dir / sub
        if not sub_dir.exists() or not sub_dir.is_dir():
            continue
        for item in sorted(sub_dir.rglob("*")):
            if not item.is_file():
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in item.parts):
                continue
            try:
                found.append(item.relative_to(skill_dir).as_posix())
            except ValueError:
                continue
    return sorted(found)


def validate_skill_spec(
    *,
    name: str,
    description: str,
    body: str,
    slash_command: str | None = None,
    allowed_tools: Sequence[str] | None = None,
) -> SkillValidationResult:
    """Validate skill fields against the Agent Skills / `skill-creator` standard."""
    errors: list[str] = []
    warnings: list[str] = []

    raw_name = name.strip()
    norm_name = normalize_skill_name(raw_name)
    if not raw_name:
        errors.append("Skill name is required.")
    elif len(raw_name) > 64 or not _SKILL_NAME_RE.match(raw_name):
        errors.append(
            "Skill name must be kebab-case lowercase (letters, numbers, hyphens, max 64 chars)."
        )

    desc = " ".join(description.split()).strip()
    if not desc:
        errors.append("Skill description is required.")
    elif len(desc) > 1024:
        errors.append(f"Description exceeds 1024 characters ({len(desc)} chars).")
    else:
        if len(desc) < 30:
            warnings.append(
                "Description is short (<30 chars); add explicit 'USE FOR: ...' trigger cues."
            )
        elif not any(h in desc.lower() for h in _TRIGGER_HINTS):
            warnings.append(
                "Tip: include explicit 'USE FOR: ...' trigger cues in description to prevent "
                "under-triggering."
            )

    clean_body = body.strip()
    lines = clean_body.splitlines() if clean_body else []
    line_count = len(lines)
    if not clean_body:
        errors.append("SKILL.md instruction body cannot be empty.")
    else:
        if len(clean_body) < 30:
            warnings.append("Instruction body is very brief; add clear imperative steps.")
        if line_count > 500:
            warnings.append(
                f"SKILL.md body is {line_count} lines (>500 recommended max); move heavy "
                "checklists or examples into references/ for progressive disclosure."
            )

    if slash_command and slash_command.strip():
        sc = slash_command.strip().lower()
        if not sc.startswith("/"):
            sc = f"/{sc}"
        if not _SLASH_RE.match(sc):
            errors.append(f"Invalid slash command '{slash_command}'; use format like '/my-skill'.")
        elif sc in _RESERVED_SLASH_COMMANDS:
            errors.append(f"Slash command '{sc}' is reserved by core chat routing.")

    if allowed_tools:
        bad_tools = [t for t in allowed_tools if not re.match(r"^[a-zA-Z0-9_.:-]+$", t)]
        if bad_tools:
            errors.append(f"Invalid tool identifier(s): {', '.join(bad_tools)}")

    return SkillValidationResult(
        valid=not errors,
        normalized_name=norm_name or raw_name,
        line_count=line_count,
        errors=errors,
        warnings=warnings,
    )


def render_skill_md(
    *,
    name: str,
    description: str,
    body: str,
    license_name: str | None = None,
    allowed_tools: Sequence[str] = (),
    slash_command: str | None = None,
    category: str = "custom",
    source: str = "local",
    tags: Sequence[str] = (),
    extra_metadata: dict[str, str] | None = None,
) -> str:
    """Serialize a validated skill into canonical `SKILL.md` with YAML frontmatter."""
    fm: dict[str, object] = {
        "name": name.strip(),
        "description": " ".join(description.split()).strip(),
    }
    if license_name and license_name.strip():
        fm["license"] = license_name.strip()
    clean_tools = [t.strip() for t in allowed_tools if t and t.strip()]
    if clean_tools:
        fm["allowed-tools"] = " ".join(clean_tools)

    meta: dict[str, str] = {}
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k not in {"category", "source", "slash", "tags"} and str(v).strip():
                meta[str(k)] = str(v).strip()
    if category and category.strip():
        meta["category"] = category.strip().lower()
    if source and source.strip():
        meta["source"] = source.strip()
    if slash_command and slash_command.strip():
        sc = slash_command.strip().lower()
        meta["slash"] = sc if sc.startswith("/") else f"/{sc}"
    clean_tags = [t.strip().lower() for t in tags if t and t.strip()]
    if clean_tags:
        meta["tags"] = ",".join(dict.fromkeys(clean_tags))
    if meta:
        fm["metadata"] = meta

    yaml_text = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, width=96).strip()
    clean_body = body.strip()
    return f"---\n{yaml_text}\n---\n\n{clean_body}\n"


def parse_skill_md(skill_dir: Path) -> SkillSpec:
    """Parse and validate `<skill_dir>/SKILL.md` according to the Agent Skills spec."""
    resolved_dir = skill_dir.expanduser().resolve()
    md_path = resolved_dir / "SKILL.md"
    if not md_path.exists() or not md_path.is_file():
        raise ValueError(f"Missing SKILL.md in {resolved_dir}")

    raw = md_path.read_text(encoding="utf-8", errors="replace")
    if not raw.startswith("---"):
        raise ValueError(f"{md_path} missing YAML frontmatter")

    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{md_path} has unterminated YAML frontmatter")

    fm = yaml.safe_load(parts[1]) or {}
    if not isinstance(fm, dict):
        raise ValueError(f"{md_path} frontmatter must be a YAML mapping")

    name = str(fm.get("name") or "").strip()
    description = " ".join(str(fm.get("description") or "").split()).strip()
    if not name or len(name) > 64 or not _SKILL_NAME_RE.match(name):
        raise ValueError(f"Invalid skill name '{name}' in {md_path}")
    if name != resolved_dir.name:
        raise ValueError(f"Skill name '{name}' must match folder name '{resolved_dir.name}'")
    if not description or len(description) > 1024:
        raise ValueError(f"Invalid skill description length in {md_path}")

    raw_allowed = fm.get("allowed-tools") or fm.get("allowed_tools") or ""
    if isinstance(raw_allowed, list):
        allowed_tools = [str(t).strip() for t in raw_allowed if str(t).strip()]
    else:
        allowed_tools = [t.strip() for t in str(raw_allowed).split() if t.strip()]

    raw_meta = fm.get("metadata") or {}
    metadata = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
    slash = metadata.get("slash")
    if slash:
        slash = slash.strip().lower()
        if not slash.startswith("/"):
            slash = f"/{slash}"

    license_val = str(fm.get("license") or "").strip() or None
    category = (metadata.get("category") or "custom").strip().lower()
    source = (metadata.get("source") or "local").strip()
    raw_tags = metadata.get("tags") or ""
    tags = [t.strip().lower() for t in raw_tags.split(",") if t.strip()]

    body = parts[2].strip()
    resources = list_skill_resources(resolved_dir)
    line_count = len(body.splitlines()) if body else 0

    return SkillSpec(
        name=name,
        description=description,
        root_dir=resolved_dir,
        skill_md_path=md_path,
        body=body,
        allowed_tools=allowed_tools,
        slash_command=slash,
        metadata=metadata,
        license=license_val,
        category=category,
        source=source,
        tags=tags,
        resources=resources,
        line_count=line_count,
    )
