"""Agent Skills registry, persistence, CRUD, auto-matching, and progressive-disclosure tools."""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

import anyio

from core.skills.discovery import discover_skills
from core.skills.parser import (
    SkillSpec,
    SkillValidationResult,
    normalize_skill_name,
    render_skill_md,
    validate_skill_spec,
)
from core.tools.base import ToolResult, ToolSource
from core.tools.native import build_tool_from_callable
from core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_ALLOWED_RESOURCE_PREFIXES = ("references/", "scripts/", "assets/")
_EXPLICIT_SKILL_REF_RE = re.compile(
    r"(?:\b(?:use|load|apply|run|activate)\s+(?:the\s+)?([a-z0-9][a-z0-9-]{1,63})\s+skill\b|"
    r"\bskill\s*[:=]\s*([a-z0-9][a-z0-9-]{1,63})\b)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "your",
        "about",
        "using",
        "make",
        "create",
        "build",
        "write",
        "help",
        "generate",
        "clean",
        "good",
        "best",
        "how",
        "what",
        "when",
        "where",
        "which",
        "their",
        "there",
        "should",
        "would",
        "could",
        "have",
        "has",
        "are",
        "not",
        "all",
        "can",
        "use",
    }
)

# High-precision intent triggers for the installed Anthropic skills catalog (zero false positives)
_BUILTIN_INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "skill-creator",
        re.compile(
            r"\b(?:create\s+(?:a\s+)?(?:new\s+)?(?:agent\s+)?skill|"
            r"new\s+skill\s+for|write\s+(?:a\s+)?skill\.md|skill[- ]creator|"
            r"turn\s+(?:this|my)\s+workflow\s+into\s+a\s+skill|"
            r"optimize\s+(?:my\s+)?skill\s+description)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "docx",
        re.compile(
            r"(?:\.docx\b|\b(?:word\s+document|python-docx|ooxml\s+word|ms\s+word\s+doc)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "pdf",
        re.compile(
            r"(?:\.pdf\b|\b(?:pdfplumber|pypdf|reportlab|weasyprint|merge\s+pdf|split\s+pdf|"
            r"fill\s+(?:a\s+)?pdf\s+form|generate\s+(?:a\s+)?pdf)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "pptx",
        re.compile(
            r"(?:\.pptx\b|\b(?:powerpoint|python-pptx|slide\s+deck|pitch\s+deck|keynote\s+deck)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "xlsx",
        re.compile(
            r"(?:\.xlsx\b|\b(?:excel\s+(?:workbook|spreadsheet|model|formula)|openpyxl|"
            r"financial\s+model\s+spreadsheet)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "mcp-builder",
        re.compile(
            r"\b(?:mcp\s+server|fastmcp|model\s+context\s+protocol\s+server|build\s+an?\s+mcp)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "webapp-testing",
        re.compile(
            r"\b(?:playwright\s+test|e2e\s+test|end-to-end\s+web\s+test|webapp\s+testing|"
            r"test\s+(?:my|this)\s+web\s*app)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "web-artifacts-builder",
        re.compile(
            r"\b(?:web\s+artifact|single-file\s+html|standalone\s+html|interactive\s+html\s+"
            r"(?:widget|app|calculator|tool|demo))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "frontend-design",
        re.compile(
            r"\b(?:frontend\s+design|landing\s+page\s+(?:ui|design|html)|"
            r"dashboard\s+(?:ui|layout|design)|redesign\s+(?:this|my)\s+(?:ui|page|interface)|"
            r"design\s+a\s+(?:modern|sleek|dark)\s+(?:web|ui|page|dashboard))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "algorithmic-art",
        re.compile(
            r"\b(?:algorithmic\s+art|generative\s+art|p5\.js|flow\s+field\s+art|"
            r"procedural\s+(?:art|canvas))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "canvas-design",
        re.compile(
            r"\b(?:canvas\s+design|svg\s+poster|editorial\s+poster|graphic\s+poster|"
            r"social\s+card\s+design)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "theme-factory",
        re.compile(
            r"\b(?:theme\s+factory|color\s+palette\s+tokens|css\s+design\s+tokens|"
            r"create\s+a\s+(?:dark|light|ui)\s+theme|generate\s+a\s+theme)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "brand-guidelines",
        re.compile(
            r"\b(?:brand\s+guidelines|brand\s+kit|brand\s+identity\s+rules|"
            r"brand\s+consistency\s+check)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "slack-gif-creator",
        re.compile(
            r"\b(?:slack\s+gif|animated\s+gif|custom\s+emoji\s+gif|reaction\s+gif)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "doc-coauthoring",
        re.compile(
            r"\b(?:co-?author\s+(?:a|this|my)|draft\s+an?\s+(?:prd|rfc|technical\s+spec|"
            r"design\s+doc|proposal)|write\s+an?\s+(?:prd|rfc|technical\s+spec))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "internal-comms",
        re.compile(
            r"\b(?:3p\s+update|weekly\s+status\s+report|leadership\s+update|"
            r"incident\s+summary|internal\s+(?:comms|faq|announcement))\b",
            re.IGNORECASE,
        ),
    ),
)


class SkillRegistry:
    """Discovers, validates, persists enablement, mutates, and matches Agent Skills."""

    def __init__(self, roots: Sequence[Path], *, state_path: Path | None = None) -> None:
        self._roots = [p.expanduser().resolve() for p in roots]
        self._state_path = state_path.expanduser().resolve() if state_path else None
        self._disabled: set[str] = set()
        self._by_name: dict[str, SkillSpec] = {}
        self._by_slash: dict[str, SkillSpec] = {}
        self._load_state()
        self.reload()

    @property
    def primary_root(self) -> Path:
        """Primary writable skills root where newly created skills are stored."""
        if not self._roots:
            raise RuntimeError("No skills directories configured")
        return self._roots[0]

    def _load_state(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            disabled = raw.get("disabled", [])
            if isinstance(disabled, list):
                self._disabled = {str(x).strip().lower() for x in disabled if str(x).strip()}
        except Exception as exc:
            logger.warning("Could not load skills state from %s: %s", self._state_path, exc)

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"disabled": sorted(self._disabled)}
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception as exc:
            logger.warning("Could not save skills state to %s: %s", self._state_path, exc)

    def reload(self) -> list[SkillSpec]:
        skills = discover_skills(self._roots)
        skills.sort(key=lambda s: s.name)
        self._by_name = {s.name: s for s in skills}
        self._by_slash = {}
        for s in skills:
            if s.slash_command:
                self._by_slash[s.slash_command] = s
        return skills

    def is_enabled(self, name: str) -> bool:
        return name.strip().lower() not in self._disabled

    def set_enabled(self, name: str, enabled: bool) -> SkillSpec:
        key = name.strip().lower()
        spec = self._by_name.get(key)
        if spec is None:
            raise KeyError(f"Skill '{name}' not found")
        if enabled:
            self._disabled.discard(key)
        else:
            self._disabled.add(key)
        self._save_state()
        return spec

    def list_skills(self, *, include_disabled: bool = True) -> list[SkillSpec]:
        items = list(self._by_name.values())
        if include_disabled:
            return items
        return [s for s in items if self.is_enabled(s.name)]

    def get(self, name: str, *, include_disabled: bool = True) -> SkillSpec | None:
        key = name.strip().lower()
        spec = self._by_name.get(key)
        if spec is None:
            return None
        if not include_disabled and not self.is_enabled(key):
            return None
        return spec

    def get_by_slash(self, slash_cmd: str, *, include_disabled: bool = False) -> SkillSpec | None:
        """Resolve either a skill's explicit `metadata.slash` OR direct `/<skill-name>`."""
        key = slash_cmd.strip().lower()
        if not key.startswith("/"):
            key = f"/{key}"
        spec = self._by_slash.get(key) or self._by_name.get(key.lstrip("/"))
        if spec is None:
            return None
        if not include_disabled and not self.is_enabled(spec.name):
            return None
        return spec

    def validate(
        self,
        *,
        name: str,
        description: str,
        body: str,
        slash_command: str | None = None,
        allowed_tools: Sequence[str] | None = None,
    ) -> SkillValidationResult:
        return validate_skill_spec(
            name=name,
            description=description,
            body=body,
            slash_command=slash_command,
            allowed_tools=allowed_tools,
        )

    def _ensure_within_roots(self, target_dir: Path) -> None:
        resolved = target_dir.expanduser().resolve()
        for root in self._roots:
            if resolved.parent == root:
                return
        raise PermissionError("Skill path must be a direct child of a configured skills directory")

    def create_skill(
        self,
        *,
        name: str,
        description: str,
        body: str,
        license_name: str | None = "Apache-2.0",
        allowed_tools: Sequence[str] = (),
        slash_command: str | None = None,
        category: str = "custom",
        source: str = "custom",
        tags: Sequence[str] = (),
        resources: dict[str, str] | None = None,
        overwrite: bool = False,
    ) -> tuple[SkillSpec, list[str]]:
        """Validate and create a new `<name>/SKILL.md` folder on disk, then reload."""
        clean_name = name.strip().lower()
        check = validate_skill_spec(
            name=clean_name,
            description=description,
            body=body,
            slash_command=slash_command,
            allowed_tools=allowed_tools,
        )
        if not check.valid:
            raise ValueError("; ".join(check.errors))

        existing = self._by_name.get(clean_name)
        if existing is not None and not overwrite:
            raise FileExistsError(f"Skill '{clean_name}' already exists")

        target_dir = existing.root_dir if existing is not None else (self.primary_root / clean_name)
        self._ensure_within_roots(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        rendered = render_skill_md(
            name=clean_name,
            description=description,
            body=body,
            license_name=license_name,
            allowed_tools=allowed_tools,
            slash_command=slash_command,
            category=category or "custom",
            source=source or "custom",
            tags=tags,
        )
        (target_dir / "SKILL.md").write_text(rendered, encoding="utf-8")

        if resources:
            for rel_path, content in resources.items():
                self._write_resource_sync(target_dir, rel_path, content)

        self._disabled.discard(clean_name)
        self._save_state()
        self.reload()
        created = self._by_name[clean_name]
        return created, check.warnings

    def update_skill(
        self,
        name: str,
        *,
        description: str | None = None,
        body: str | None = None,
        license_name: str | None = None,
        allowed_tools: Sequence[str] | None = None,
        slash_command: str | None = None,
        clear_slash: bool = False,
        category: str | None = None,
        tags: Sequence[str] | None = None,
        enabled: bool | None = None,
    ) -> tuple[SkillSpec, list[str]]:
        """Update an existing skill's metadata, instructions, and/or enabled flag."""
        key = name.strip().lower()
        spec = self._by_name.get(key)
        if spec is None:
            raise KeyError(f"Skill '{name}' not found")

        warnings: list[str] = []
        has_content_change = (
            any(
                v is not None
                for v in (
                    description,
                    body,
                    license_name,
                    allowed_tools,
                    slash_command,
                    category,
                    tags,
                )
            )
            or clear_slash
        )

        if has_content_change:
            new_desc = spec.description if description is None else description
            new_body = spec.body if body is None else body
            new_license = spec.license if license_name is None else (license_name.strip() or None)
            new_tools = spec.allowed_tools if allowed_tools is None else list(allowed_tools)
            new_slash = (
                None
                if clear_slash
                else (
                    spec.slash_command if slash_command is None else (slash_command.strip() or None)
                )
            )
            new_category = spec.category if category is None else (category.strip() or "custom")
            new_tags = spec.tags if tags is None else list(tags)

            check = validate_skill_spec(
                name=spec.name,
                description=new_desc,
                body=new_body,
                slash_command=new_slash,
                allowed_tools=new_tools,
            )
            if not check.valid:
                raise ValueError("; ".join(check.errors))
            warnings = check.warnings

            self._ensure_within_roots(spec.root_dir)
            rendered = render_skill_md(
                name=spec.name,
                description=new_desc,
                body=new_body,
                license_name=new_license,
                allowed_tools=new_tools,
                slash_command=new_slash,
                category=new_category,
                source=spec.source,
                tags=new_tags,
                extra_metadata=spec.metadata,
            )
            spec.skill_md_path.write_text(rendered, encoding="utf-8")
            self.reload()

        if enabled is not None:
            self.set_enabled(key, enabled)

        updated = self._by_name[key]
        return updated, warnings

    def delete_skill(self, name: str) -> bool:
        """Safely delete an installed skill directory and refresh the registry."""
        key = name.strip().lower()
        spec = self._by_name.get(key)
        if spec is None:
            return False
        self._ensure_within_roots(spec.root_dir)
        shutil.rmtree(spec.root_dir)
        self._disabled.discard(key)
        self._save_state()
        self.reload()
        return True

    def _validate_resource_rel_path(self, rel_path: str) -> str:
        norm = rel_path.strip().replace("\\", "/").lstrip("/")
        if not norm or ".." in norm.split("/"):
            raise PermissionError("Invalid resource path (traversal forbidden)")
        if not norm.startswith(_ALLOWED_RESOURCE_PREFIXES):
            raise ValueError(
                "Skill resources must live under 'references/', 'scripts/', or 'assets/'"
            )
        return norm

    def _write_resource_sync(self, skill_root: Path, rel_path: str, content: str) -> str:
        norm = self._validate_resource_rel_path(rel_path)
        target = (skill_root / norm).resolve()
        if skill_root not in target.parents:
            raise PermissionError("Path traversal outside skill directory is forbidden")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return norm

    def write_resource(self, name: str, rel_path: str, content: str) -> str:
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"Skill '{name}' not found")
        self._ensure_within_roots(spec.root_dir)
        norm = self._write_resource_sync(spec.root_dir, rel_path, content)
        self.reload()
        return norm

    def delete_resource(self, name: str, rel_path: str) -> bool:
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"Skill '{name}' not found")
        norm = self._validate_resource_rel_path(rel_path)
        target = (spec.root_dir / norm).resolve()
        if spec.root_dir not in target.parents:
            raise PermissionError("Path traversal outside skill directory is forbidden")
        if not target.exists() or not target.is_file():
            return False
        target.unlink()
        self.reload()
        return True

    async def read_resource(self, name: str, rel_path: str) -> str | None:
        """Safely read a file inside `<skill_root>/references|assets|scripts`."""
        skill = self.get(name)
        if skill is None:
            return None
        candidate = (skill.root_dir / rel_path).resolve()
        if skill.root_dir not in candidate.parents:
            raise PermissionError("Path traversal outside skill directory is forbidden")
        if not candidate.exists() or not candidate.is_file():
            return None

        def _read() -> str:
            return candidate.read_text(encoding="utf-8", errors="replace")

        return await anyio.to_thread.run_sync(_read)

    def match_skills_for_prompt(self, text: str, *, max_matches: int = 1) -> list[SkillSpec]:
        """Deterministically match enabled skills for a user prompt (high precision, 0 LLM cost)."""
        clean = (text or "").strip()
        if not clean:
            return []

        # 1. Explicit slash command at start (`/skill-name ...` or `/media ...`)
        if clean.startswith("/"):
            cmd = clean.split(None, 1)[0].lower()
            slash_hit = self.get_by_slash(cmd, include_disabled=False)
            if slash_hit is not None:
                return [slash_hit]

        # 2. Explicit skill reference in text ("use the frontend-design skill", "skill: pdf")
        explicit_hits: list[SkillSpec] = []
        for m in _EXPLICIT_SKILL_REF_RE.finditer(clean):
            cand = (m.group(1) or m.group(2) or "").strip().lower()
            spec = self.get(cand, include_disabled=False)
            if spec is not None and spec not in explicit_hits:
                explicit_hits.append(spec)
        if explicit_hits:
            return explicit_hits[:max_matches]

        # 3. High-precision built-in intent patterns for Anthropic catalog skills
        pattern_hits: list[SkillSpec] = []
        for skill_name, pat in _BUILTIN_INTENT_PATTERNS:
            spec = self.get(skill_name, include_disabled=False)
            if spec is not None and pat.search(clean):
                pattern_hits.append(spec)
                if len(pattern_hits) >= max_matches:
                    return pattern_hits

        # 4. Dynamic trigger matching for user-created custom skills (`USE FOR:` phrases + tags)
        lower_text = clean.lower()
        prompt_tokens = {w for w in _WORD_RE.findall(lower_text) if w not in _STOPWORDS}
        if not prompt_tokens:
            return pattern_hits

        scored: list[tuple[float, SkillSpec]] = []
        builtin_names = {n for n, _ in _BUILTIN_INTENT_PATTERNS} | {"media-curator"}
        for spec in self.list_skills(include_disabled=False):
            if spec.name in builtin_names:
                continue
            score = 0.0
            # Exact hyphenated or spaced skill name mention
            spaced_name = spec.name.replace("-", " ")
            if len(spaced_name) >= 5 and (spec.name in lower_text or spaced_name in lower_text):
                score += 3.0
            # Check explicit `USE FOR:` phrases in description
            use_for_m = re.search(
                r"use\s+(?:for|when)\s*:\s*([^.;\n]+)", spec.description, re.IGNORECASE
            )
            if use_for_m:
                phrases = [p.strip().lower() for p in use_for_m.group(1).split(",") if p.strip()]
                for phrase in phrases:
                    if len(phrase) >= 6 and phrase in lower_text:
                        score += 2.6
            # Tag & name token overlap
            tag_tokens = {
                t for tag in spec.tags for t in _WORD_RE.findall(tag) if t not in _STOPWORDS
            }
            name_tokens = {t for t in _WORD_RE.findall(spec.name) if t not in _STOPWORDS}
            overlap = prompt_tokens & (tag_tokens | name_tokens)
            score += len(overlap) * 1.15
            if score >= 2.25:
                scored.append((score, spec))

        scored.sort(key=lambda x: (-x[0], x[1].name))
        combined = [*pattern_hits, *(s for _, s in scored if s not in pattern_hits)]
        return combined[:max_matches]

    def format_compact_enabled_names(self) -> str:
        """Ultra-compact 1-line summary of enabled skill names (~40 tok) for system prompts."""
        enabled = self.list_skills(include_disabled=False)
        if not enabled:
            return ""
        names = ", ".join(s.name for s in enabled)
        return (
            f"Installed Agent Skills ({len(enabled)} enabled): {names}. "
            "Call `load_skill(name)` when a task matches a skill, "
            "`read_skill_resource(name, path)` for bundled guides, or `create_skill(...)` "
            "when building/saving a new skill."
        )


def register_skill_tools(registry: ToolRegistry, skill_registry: SkillRegistry) -> None:
    """Register Agent Skills progressive-disclosure & authoring tools."""

    async def load_skill(name: str) -> ToolResult:
        """
        Load full instructions for an enabled Agent Skill by name.
        :param name: Skill name (for example frontend-design, skill-creator, pdf, media-curator)
        """
        spec = skill_registry.get(name, include_disabled=True)
        if spec is None:
            avail = ", ".join(s.name for s in skill_registry.list_skills(include_disabled=False))
            return ToolResult(
                ok=False,
                content=f"Unknown skill '{name}'. Available enabled skills: {avail or '(none)'}",
                error="skill_not_found",
            )
        if not skill_registry.is_enabled(spec.name):
            return ToolResult(
                ok=False,
                content=f"Skill '{spec.name}' is currently disabled in Skills Manager.",
                error="skill_disabled",
            )
        res_note = ""
        if spec.resources:
            res_list = ", ".join(spec.resources)
            res_note = f"\n\nBundled resources (read via `read_skill_resource`): {res_list}"
        return ToolResult(ok=True, content=f"# Skill: {spec.name}\n\n{spec.body}{res_note}")

    async def read_skill_resource(name: str, path: str) -> ToolResult:
        """
        Read a reference, script, or asset file inside an installed Agent Skill folder.
        :param name: Skill name
        :param path: Relative path inside the skill folder (e.g. references/spec-and-patterns.md)
        """
        try:
            content = await skill_registry.read_resource(name, path)
        except PermissionError as exc:
            return ToolResult(ok=False, content=str(exc), error="path_not_allowed")
        if content is None:
            return ToolResult(
                ok=False,
                content=f"Resource '{path}' not found in skill '{name}'.",
                error="not_found",
            )
        return ToolResult(ok=True, content=content)

    async def create_skill(
        name: str,
        description: str,
        body: str,
        slash_command: str = "",
        category: str = "custom",
        allowed_tools: str = "",
        overwrite: bool = False,
    ) -> ToolResult:
        """
        Create (or update) a validated Agent Skill (`skills/<name>/SKILL.md`) following the
        Anthropic `skill-creator` specification so it is immediately usable in chat and the UI.
        :param name: Kebab-case skill identifier (e.g. code-reviewer)
        :param description: What the skill does and when to trigger (include USE FOR: ...)
        :param body: Concise imperative Markdown workflow instructions (<500 lines)
        :param slash_command: Optional slash command trigger (e.g. /review)
        :param category: Category (document, design, developer, writing, media, meta, custom)
        :param allowed_tools: Optional space-separated tool names (e.g. web_search fetch_url)
        :param overwrite: Set true to update an existing skill with the same name
        """
        norm = normalize_skill_name(name)
        tools_list = [t.strip() for t in allowed_tools.split() if t.strip()]
        try:
            spec, warnings = skill_registry.create_skill(
                name=norm,
                description=description,
                body=body,
                slash_command=slash_command.strip() or None,
                category=category.strip() or "custom",
                allowed_tools=tools_list,
                overwrite=overwrite,
            )
        except (ValueError, FileExistsError, PermissionError) as exc:
            return ToolResult(
                ok=False, content=f"Could not save skill: {exc}", error="invalid_skill"
            )

        warn_txt = "\nWarnings:\n- " + "\n- ".join(warnings) if warnings else ""
        slash_txt = f" (slash: `{spec.slash_command}`)" if spec.slash_command else ""
        return ToolResult(
            ok=True,
            content=(
                f"Skill `{spec.name}` saved to `{spec.skill_md_path.name}`{slash_txt} "
                f"({spec.line_count} lines) and is now active.{warn_txt}"
            ),
        )

    registry.register(
        build_tool_from_callable(
            load_skill,
            tool_id="skill:load_skill",
            name="load_skill",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
        )
    )
    registry.register(
        build_tool_from_callable(
            read_skill_resource,
            tool_id="skill:read_skill_resource",
            name="read_skill_resource",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
        )
    )
    registry.register(
        build_tool_from_callable(
            create_skill,
            tool_id="skill:create_skill",
            name="create_skill",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
        )
    )
