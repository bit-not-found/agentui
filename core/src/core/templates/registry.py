"""Extensible JSON-backed Markdown reader template registry.

Users can add new reading/publication templates simply by dropping a ``.json``
file into ``templates/markdown/`` (or creating one via ``POST /api/templates``).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,48}$")
_STYLE_CLOSE_RE = re.compile(r"</\s*style", re.IGNORECASE)

PaperTone = Literal["dark", "light", "sepia", "midnight"]
HeaderStyle = Literal[
    "standard",
    "masthead",
    "book_titlepage",
    "magazine_hero",
    "academic_abstract",
    "zine_banner",
]
ImageTreatment = Literal[
    "none",
    "newsprint_bw",
    "magazine_hover",
    "brutalist_frame",
    "academic_fig",
]


class MarkdownTemplateLayout(BaseModel):
    """Structural layout & Markdown transformation rules for a template."""

    model_config = ConfigDict(extra="ignore")

    header_style: HeaderStyle = "standard"
    columns: int = Field(default=1, ge=1, le=3)
    drop_cap: bool = False
    section_counters: bool = False
    sidenotes: bool = False
    ornamental_hr: str = Field(default="", max_length=32)
    pull_quotes: bool = False
    running_header: bool = False
    chapter_breaks: bool = False
    indent_paragraphs: bool = False
    image_treatment: ImageTreatment = "none"


class MarkdownTemplateTypography(BaseModel):
    """Typography defaults (user sliders can override live in the reader)."""

    model_config = ConfigDict(extra="ignore")

    font_family: str = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
    heading_font: str = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
    mono_font: str = '"JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, monospace'
    base_size_px: float = Field(default=16.0, ge=12.0, le=26.0)
    line_height: float = Field(default=1.72, ge=1.25, le=2.2)
    max_width_px: int = Field(default=760, ge=540, le=1280)


class MarkdownTemplateSpec(BaseModel):
    """A single declarative Markdown publication/reading template."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=2, max_length=49)
    name: str = Field(min_length=1, max_length=80)
    tagline: str = Field(default="", max_length=160)
    description: str = Field(default="", max_length=400)
    category: str = Field(default="editorial", max_length=32)
    icon: str = Field(default="document", max_length=32)
    accent: str = Field(default="#a78bfa", max_length=32)
    paper_default: PaperTone = "dark"
    supports_paper_texture: bool = True
    order: int = Field(default=50, ge=0, le=999)
    builtin: bool = False
    layout: MarkdownTemplateLayout = Field(default_factory=MarkdownTemplateLayout)
    typography: MarkdownTemplateTypography = Field(default_factory=MarkdownTemplateTypography)
    custom_css: str = Field(default="", max_length=20_000)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        slug = value.strip().lower()
        if not _SAFE_ID_RE.match(slug):
            raise ValueError(
                "Template id must be 2-49 chars of lowercase letters, digits, "
                "hyphens, or underscores."
            )
        return slug

    @field_validator("custom_css")
    @classmethod
    def _sanitize_css(cls, value: str) -> str:
        return _STYLE_CLOSE_RE.sub("", value or "")


def _builtin_templates() -> list[MarkdownTemplateSpec]:
    """Fallback built-in templates when disk files are absent (e.g. isolated test dirs)."""
    return [
        MarkdownTemplateSpec(
            id="obsidian-reader",
            name="Obsidian Editorial",
            tagline="Clean dark vault reader",
            description="Distraction-free modern dark editorial view with warm source banner.",
            category="reader",
            icon="sparkles",
            accent="#a78bfa",
            paper_default="dark",
            supports_paper_texture=False,
            order=10,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="standard",
                columns=1,
                drop_cap=False,
                section_counters=False,
                sidenotes=False,
                ornamental_hr="",
                pull_quotes=False,
                running_header=False,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="none",
            ),
            typography=MarkdownTemplateTypography(
                base_size_px=16.0,
                line_height=1.74,
                max_width_px=760,
            ),
        ),
        MarkdownTemplateSpec(
            id="broadsheet",
            name="The Broadsheet",
            tagline="Classic 3-column newspaper",
            description=(
                "NYT meets a 1920s London daily: double-rule masthead, full-width lead headline, "
                "3 justified newsprint columns with hairline dividers, drop caps, "
                "and sepia/B&W photos."
            ),
            category="print",
            icon="newspaper",
            accent="#8b5a2b",
            paper_default="sepia",
            supports_paper_texture=True,
            order=20,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="masthead",
                columns=3,
                drop_cap=True,
                section_counters=False,
                sidenotes=False,
                ornamental_hr="◆  ◆  ◆",
                pull_quotes=True,
                running_header=True,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="newsprint_bw",
            ),
            typography=MarkdownTemplateTypography(
                font_family='"Georgia", "Times New Roman", "Liberation Serif", serif',
                heading_font='"Playfair Display", "Georgia", "Times New Roman", serif',
                base_size_px=14.5,
                line_height=1.58,
                max_width_px=1120,
            ),
        ),
        MarkdownTemplateSpec(
            id="penguin-classic",
            name="The Penguin Classic",
            tagline="Typeset paperback book",
            description=(
                "Warm cream paper, classic literary serif typography, centered running headers, "
                "ornamental drop caps, chapter breaks, indented book paragraphs, "
                "and fleuron dividers."
            ),
            category="classic",
            icon="book",
            accent="#c86428",
            paper_default="sepia",
            supports_paper_texture=True,
            order=30,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="book_titlepage",
                columns=1,
                drop_cap=True,
                section_counters=True,
                sidenotes=True,
                ornamental_hr="❦",
                pull_quotes=False,
                running_header=True,
                chapter_breaks=True,
                indent_paragraphs=True,
                image_treatment="none",
            ),
            typography=MarkdownTemplateTypography(
                font_family=(
                    '"EB Garamond", "Libre Baskerville", "Georgia", "Palatino Linotype", serif'
                ),
                heading_font='"EB Garamond", "Libre Baskerville", "Georgia", serif',
                base_size_px=17.0,
                line_height=1.82,
                max_width_px=680,
            ),
        ),
        MarkdownTemplateSpec(
            id="editorial-magazine",
            name="The Editorial Magazine",
            tagline="Long-form feature spread",
            description=(
                "New Yorker & Kinfolk inspired feature layout with full-width editorial hero, "
                "dramatic floating pull-quotes, serif/sans pairing, and hover image captions."
            ),
            category="editorial",
            icon="magazine",
            accent="#d97757",
            paper_default="light",
            supports_paper_texture=True,
            order=40,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="magazine_hero",
                columns=1,
                drop_cap=True,
                section_counters=False,
                sidenotes=True,
                ornamental_hr="*  *  *",
                pull_quotes=True,
                running_header=False,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="magazine_hover",
            ),
            typography=MarkdownTemplateTypography(
                font_family='"Georgia", "Iowan Old Style", "Palatino Linotype", serif',
                heading_font='"Inter", "Helvetica Neue", system-ui, sans-serif',
                base_size_px=17.0,
                line_height=1.78,
                max_width_px=780,
            ),
        ),
        MarkdownTemplateSpec(
            id="academic-paper",
            name="The Academic Paper",
            tagline="LaTeX / ArXiv two-column journal",
            description=(
                "Authoritative scholarly journal layout with centered title & author metadata, "
                "indented Abstract box, CSS-numbered sections & figures, and two-column prose."
            ),
            category="academic",
            icon="academic",
            accent="#2563eb",
            paper_default="light",
            supports_paper_texture=False,
            order=50,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="academic_abstract",
                columns=2,
                drop_cap=False,
                section_counters=True,
                sidenotes=False,
                ornamental_hr="§",
                pull_quotes=False,
                running_header=True,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="academic_fig",
            ),
            typography=MarkdownTemplateTypography(
                font_family=(
                    '"STIX Two Text", "Computer Modern Serif", "Latin Modern Roman", '
                    '"Georgia", serif'
                ),
                heading_font='"STIX Two Text", "Georgia", serif',
                base_size_px=14.5,
                line_height=1.55,
                max_width_px=1020,
            ),
        ),
        MarkdownTemplateSpec(
            id="brutalist-zine",
            name="The Brutalist Zine",
            tagline="High-contrast indie neo-brutalist",
            description=(
                "Underground print zine meets bold dev manifesto: thick 3px black borders, "
                "hard offset drop shadows, monospace prose, chunky uppercase headers, "
                "and tilted tags."
            ),
            category="indie",
            icon="zine",
            accent="#eaff00",
            paper_default="light",
            supports_paper_texture=True,
            order=60,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="zine_banner",
                columns=1,
                drop_cap=False,
                section_counters=True,
                sidenotes=False,
                ornamental_hr="///",
                pull_quotes=True,
                running_header=False,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="brutalist_frame",
            ),
            typography=MarkdownTemplateTypography(
                font_family='"JetBrains Mono", "Space Mono", ui-monospace, monospace',
                heading_font='"Inter", "Arial Black", "Impact", sans-serif',
                base_size_px=14.5,
                line_height=1.68,
                max_width_px=820,
            ),
        ),
        MarkdownTemplateSpec(
            id="technical-manual",
            name="The Technical Manual",
            tagline="Engineering spec & docs handbook",
            description=(
                "Stripe & Rust-book inspired technical docs: crisp sans headings, "
                "numbered sections and figures, sharp code blocks, and specification tables."
            ),
            category="technical",
            icon="code",
            accent="#0ea5e9",
            paper_default="light",
            supports_paper_texture=False,
            order=70,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="magazine_hero",
                columns=1,
                drop_cap=False,
                section_counters=True,
                sidenotes=False,
                ornamental_hr="───",
                pull_quotes=False,
                running_header=True,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="academic_fig",
            ),
            typography=MarkdownTemplateTypography(
                font_family='Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
                heading_font='Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
                base_size_px=15.5,
                line_height=1.68,
                max_width_px=840,
            ),
            custom_css=(
                '.reader-article-shell[data-template="technical-manual"] .reader-prose h2 '
                "{ padding-bottom: 6px; border-bottom: 1px solid var(--paper-rule); }"
            ),
        ),
        MarkdownTemplateSpec(
            id="vintage-manuscript",
            name="The Vintage Manuscript",
            tagline="Typewriter & literary field notes",
            description=(
                "Classic draft manuscript feel: crisp typewriter monospace prose, "
                "warm cream paper, underlined headings, marginalia notes, and fleuron breaks."
            ),
            category="classic",
            icon="feather",
            accent="#9a3412",
            paper_default="sepia",
            supports_paper_texture=True,
            order=80,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="book_titlepage",
                columns=1,
                drop_cap=False,
                section_counters=False,
                sidenotes=True,
                ornamental_hr="— ✦ —",
                pull_quotes=False,
                running_header=True,
                chapter_breaks=True,
                indent_paragraphs=True,
                image_treatment="newsprint_bw",
            ),
            typography=MarkdownTemplateTypography(
                font_family=(
                    '"Courier Prime", "IBM Plex Mono", "Courier New", ui-monospace, monospace'
                ),
                heading_font='"Courier Prime", "Courier New", ui-monospace, monospace',
                base_size_px=15.0,
                line_height=1.88,
                max_width_px=720,
            ),
            custom_css=(
                '.reader-article-shell[data-template="vintage-manuscript"] .reader-prose h2 '
                "{ text-transform: uppercase; letter-spacing: 0.12em; "
                "text-decoration: underline; text-underline-offset: 6px; }"
            ),
        ),
        MarkdownTemplateSpec(
            id="executive-brief",
            name="The Executive Brief",
            tagline="Boardroom strategy & research memo",
            description=(
                "Clean consulting & intelligence brief layout: structured left-bar header, "
                "numbered sections, authoritative charcoal typography, and highlighted quotes."
            ),
            category="editorial",
            icon="briefcase",
            accent="#4338ca",
            paper_default="light",
            supports_paper_texture=False,
            order=90,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="academic_abstract",
                columns=1,
                drop_cap=False,
                section_counters=True,
                sidenotes=False,
                ornamental_hr="▪  ▪  ▪",
                pull_quotes=True,
                running_header=True,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="academic_fig",
            ),
            typography=MarkdownTemplateTypography(
                font_family='Inter, "Helvetica Neue", -apple-system, sans-serif',
                heading_font='Inter, "Helvetica Neue", sans-serif',
                base_size_px=15.5,
                line_height=1.68,
                max_width_px=820,
            ),
            custom_css=(
                '.reader-article-shell[data-template="executive-brief"] .tpl-acad-header '
                "{ text-align: left; border-left: 4px solid var(--tpl-accent); "
                "padding-left: 18px; }\n"
                '.reader-article-shell[data-template="executive-brief"] .tpl-acad-abstract '
                "{ max-width: 100%; margin: 14px 0 0; border-top: 2px solid var(--tpl-accent); "
                "border-bottom: 1px solid var(--paper-rule); }\n"
                '.reader-article-shell[data-template="executive-brief"] .tpl-acad-abstract-label '
                "{ text-align: left; color: var(--tpl-accent); }"
            ),
        ),
        MarkdownTemplateSpec(
            id="kyoto-monograph",
            name="The Kyoto Monograph",
            tagline="Minimalist gallery & essay catalog",
            description=(
                "Serene exhibition catalog and long-form monograph with generous margins, "
                "literary serif typography, drop caps, quiet dotted dividers, and pull-quotes."
            ),
            category="editorial",
            icon="zen",
            accent="#64748b",
            paper_default="light",
            supports_paper_texture=True,
            order=100,
            builtin=True,
            layout=MarkdownTemplateLayout(
                header_style="magazine_hero",
                columns=1,
                drop_cap=True,
                section_counters=False,
                sidenotes=True,
                ornamental_hr="·  ·  ·",
                pull_quotes=True,
                running_header=True,
                chapter_breaks=False,
                indent_paragraphs=False,
                image_treatment="magazine_hover",
            ),
            typography=MarkdownTemplateTypography(
                font_family='"Georgia", "Palatino Linotype", "Hiragino Mincho ProN", serif',
                heading_font='"Georgia", "Palatino Linotype", serif',
                base_size_px=16.5,
                line_height=1.9,
                max_width_px=680,
            ),
            custom_css=(
                '.reader-article-shell[data-template="kyoto-monograph"] .tpl-mag-hero '
                "{ text-align: center; padding: 14px 0 28px; }\n"
                '.reader-article-shell[data-template="kyoto-monograph"] .tpl-mag-byline '
                "{ justify-content: center; }\n"
                '.reader-article-shell[data-template="kyoto-monograph"] .reader-prose h2 '
                "{ font-weight: 500; letter-spacing: 0.04em; }"
            ),
        ),
    ]


class MarkdownTemplateRegistry:
    """Loads built-in and user-added JSON Markdown templates from ``templates_dir``."""

    def __init__(self, templates_dir: Path) -> None:
        self._dir = templates_dir.expanduser().resolve()
        self._builtins: dict[str, MarkdownTemplateSpec] = {
            spec.id: spec for spec in _builtin_templates()
        }

    @property
    def templates_dir(self) -> Path:
        return self._dir

    def _load_all(self) -> dict[str, MarkdownTemplateSpec]:
        merged: dict[str, MarkdownTemplateSpec] = dict(self._builtins)
        if self._dir.exists() and self._dir.is_dir():
            for path in sorted(self._dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict):
                        continue
                    if "id" not in raw:
                        raw["id"] = path.stem.lower()
                    spec = MarkdownTemplateSpec.model_validate(raw)
                    # Preserve builtin marker if overriding a built-in template
                    if spec.id in self._builtins:
                        spec = spec.model_copy(update={"builtin": True})
                    merged[spec.id] = spec
                except Exception as exc:
                    logger.warning("Skipping invalid Markdown template %s: %s", path.name, exc)
        return merged

    def list_templates(self) -> list[MarkdownTemplateSpec]:
        items = list(self._load_all().values())
        items.sort(key=lambda t: (t.order, t.name.lower()))
        return items

    def get_template(self, template_id: str) -> MarkdownTemplateSpec | None:
        return self._load_all().get(template_id.strip().lower())

    def save_template(self, spec: MarkdownTemplateSpec) -> MarkdownTemplateSpec:
        self._dir.mkdir(parents=True, exist_ok=True)
        is_builtin = spec.id in self._builtins
        saved = spec.model_copy(update={"builtin": is_builtin})
        out_path = self._dir / f"{saved.id}.json"
        out_path.write_text(
            json.dumps(saved.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return saved

    def delete_template(self, template_id: str) -> bool:
        slug = template_id.strip().lower()
        if slug in self._builtins:
            raise ValueError(f"Built-in template '{slug}' cannot be deleted.")
        target = self._dir / f"{slug}.json"
        if not target.exists():
            return False
        target.unlink()
        return True
