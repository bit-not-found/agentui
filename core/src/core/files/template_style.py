"""Declarative template style resolver for multi-format document exports.

Translates any :class:`MarkdownTemplateSpec` (built-in or future custom JSON dropped into
``templates/markdown/``) + optional live reader overrides (``paper_tone``, ``font_size_px``,
``line_height``) into a coherent, contrast-safe export design profile used across PDF, DOCX,
PPTX, XLSX, Markdown, JSON, and Plain Text exports.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from core.templates.registry import MarkdownTemplateSpec

logger = logging.getLogger(__name__)

_HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{6})$")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)")
_LEADING_H1_RE = re.compile(r"\A\s*#\s+([^\n]+)(?:\r?\n)+")
_MONO_HINT_RE = re.compile(
    r"\b(mono|courier|consolas|jetbrains|fira\s*code|ibm\s*plex\s*mono|inconsolata|menlo)\b",
    re.IGNORECASE,
)
_SERIF_HINT_RE = re.compile(
    r"\b(serif|garamond|baskerville|georgia|palatino|times|stix|computer\s*modern|"
    r"latin\s*modern|playfair|iowan|mincho|cambria|book\s*antiqua|charter|merriweather)\b",
    re.IGNORECASE,
)

# Safe contrast-checked paper palettes matching spike.html's Reader Studio
_PAPER_PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "page_bg": "#FFFFFF",
        "surface_bg": "#F6F7FA",
        "code_bg": "#F1F5F9",
        "quote_bg": "#F8FAFC",
        "ink": "#111318",
        "prose": "#252932",
        "muted": "#64748B",
        "rule": "#E2E6EE",
        "table_header_bg": "#1E293B",
        "table_header_fg": "#FFFFFF",
        "table_zebra_bg": "#F8FAFC",
        "is_dark": "0",
    },
    "sepia": {
        "page_bg": "#F8F3E8",
        "surface_bg": "#F1E9D8",
        "code_bg": "#EFE6D4",
        "quote_bg": "#F3EBDB",
        "ink": "#221A11",
        "prose": "#32271B",
        "muted": "#7A6A55",
        "rule": "#DDD1BC",
        "table_header_bg": "#3A2B1D",
        "table_header_fg": "#FAF5EA",
        "table_zebra_bg": "#F2EADA",
        "is_dark": "0",
    },
    "dark": {
        "page_bg": "#17181E",
        "surface_bg": "#20222B",
        "code_bg": "#1E212B",
        "quote_bg": "#1F212B",
        "ink": "#F3F4F6",
        "prose": "#D5D9E3",
        "muted": "#94A3B8",
        "rule": "#2E3240",
        "table_header_bg": "#272A36",
        "table_header_fg": "#F8FAFC",
        "table_zebra_bg": "#1C1E26",
        "is_dark": "1",
    },
    "midnight": {
        "page_bg": "#0D111A",
        "surface_bg": "#141B2B",
        "code_bg": "#131A29",
        "quote_bg": "#131B2C",
        "ink": "#F1F5F9",
        "prose": "#CBD5E1",
        "muted": "#8FA1B8",
        "rule": "#223048",
        "table_header_bg": "#1B2740",
        "table_header_fg": "#F8FAFC",
        "table_zebra_bg": "#111827",
        "is_dark": "1",
    },
}

_FONT_REGISTRATION_DONE = False
_REGISTERED_FAMILIES: dict[str, tuple[str, str, str, str]] = {}
_SYMBOL_FONT_NAME: str | None = None
_FONT_CMAPS: dict[str, set[int]] = {}


def _parse_hex(color: str, fallback: str = "#2563EB") -> tuple[int, int, int]:
    cleaned = (color or "").strip()
    m = _HEX_COLOR_RE.match(cleaned)
    if not m:
        m = _HEX_COLOR_RE.match(fallback)
    hx = m.group(1) if m else "2563EB"
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def _relative_luminance(hex_color: str) -> float:
    r, g, b = _parse_hex(hex_color)

    def _chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(c1: str, c2: str) -> float:
    l1 = _relative_luminance(c1)
    l2 = _relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _blend_hex(c1: str, c2: str, ratio: float) -> str:
    r1, g1, b1 = _parse_hex(c1)
    r2, g2, b2 = _parse_hex(c2)
    t = max(0.0, min(1.0, ratio))
    return _rgb_to_hex(
        round(r1 + (r2 - r1) * t),
        round(g1 + (g2 - g1) * t),
        round(b1 + (b2 - b1) * t),
    )


def _safe_accent_text(accent: str, page_bg: str, ink: str, *, is_dark: bool) -> str:
    """Return a contrast-safe accent ink color on ``page_bg`` (protects neon accents on white)."""
    if _contrast_ratio(accent, page_bg) >= 3.2:
        return accent
    if not is_dark:
        # Darken bright accent (e.g. #eaff00) towards ink so text remains sharp and readable
        darkened = _blend_hex(accent, ink, 0.58)
        return darkened if _contrast_ratio(darkened, page_bg) >= 4.0 else ink
    lightened = _blend_hex(accent, "#FFFFFF", 0.45)
    return lightened if _contrast_ratio(lightened, page_bg) >= 3.5 else ink


def _contrast_on_fill(fill_hex: str) -> str:
    return "#111318" if _relative_luminance(fill_hex) > 0.42 else "#FFFFFF"


def _classify_font_kind(css_stack: str) -> str:
    stack = (css_stack or "").strip()
    if not stack:
        return "sans"
    # Check primary font tokens before generic fallback
    first_chunk = stack.split(",")[0].strip().strip("\"'")
    if _MONO_HINT_RE.search(first_chunk) or (
        _MONO_HINT_RE.search(stack) and not _SERIF_HINT_RE.search(first_chunk)
    ):
        return "mono"
    if _SERIF_HINT_RE.search(first_chunk) or (
        _SERIF_HINT_RE.search(stack) and "sans-serif" not in stack.lower()
    ):
        return "serif"
    low = stack.lower().rstrip()
    if _SERIF_HINT_RE.search(stack) and low.endswith("serif") and not low.endswith("sans-serif"):
        return "serif"
    return "sans"


def _docx_font_name(css_stack: str, kind: str) -> str:
    """Pick the cleanest Word-compatible font name from a CSS font stack."""
    preferred_map = {
        "eb garamond": "Garamond",
        "garamond": "Garamond",
        "libre baskerville": "Georgia",
        "georgia": "Georgia",
        "palatino linotype": "Palatino Linotype",
        "palatino": "Palatino Linotype",
        "times new roman": "Times New Roman",
        "stix two text": "Cambria",
        "computer modern serif": "Cambria",
        "latin modern roman": "Cambria",
        "playfair display": "Georgia",
        "courier prime": "Courier New",
        "courier new": "Courier New",
        "jetbrains mono": "Consolas",
        "fira code": "Consolas",
        "space mono": "Consolas",
        "inter": "Calibri",
        "helvetica neue": "Arial",
        "arial black": "Arial Black",
        "trebuchet ms": "Trebuchet MS",
        "comic sans ms": "Comic Sans MS",
    }
    for token in (css_stack or "").split(","):
        cleaned = token.strip().strip("\"'").lower()
        if cleaned in preferred_map:
            return preferred_map[cleaned]
    if kind == "serif":
        return "Georgia"
    if kind == "mono":
        return "Consolas"
    return "Calibri"


def ensure_reportlab_fonts() -> None:
    """Register Unicode static TrueType fonts (Liberation + Noto Symbols) once per process."""
    global _FONT_REGISTRATION_DONE, _SYMBOL_FONT_NAME
    if _FONT_REGISTRATION_DONE:
        return
    _FONT_REGISTRATION_DONE = True

    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
    except Exception:
        return

    candidates: dict[str, list[tuple[str, str, str, str]]] = {
        "serif": [
            (
                "/usr/share/fonts/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/liberation/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/liberation/LiberationSerif-Italic.ttf",
                "/usr/share/fonts/liberation/LiberationSerif-BoldItalic.ttf",
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
            ),
        ],
        "sans": [
            (
                "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Italic.ttf",
                "/usr/share/fonts/liberation/LiberationSans-BoldItalic.ttf",
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
            ),
        ],
        "mono": [
            (
                "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
                "/usr/share/fonts/liberation/LiberationMono-Italic.ttf",
                "/usr/share/fonts/liberation/LiberationMono-BoldItalic.ttf",
            ),
            (
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf",
            ),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf",
            ),
        ],
    }

    for kind, path_sets in candidates.items():
        for reg_p, bold_p, ital_p, bi_p in path_sets:
            if not (Path(reg_p).is_file() and Path(bold_p).is_file()):
                continue
            try:
                fam = f"CoreExport_{kind}"
                reg_name = f"{fam}_R"
                bold_name = f"{fam}_B"
                ital_name = f"{fam}_I" if Path(ital_p).is_file() else reg_name
                bi_name = f"{fam}_BI" if Path(bi_p).is_file() else bold_name

                reg_font = TTFont(reg_name, reg_p)
                pdfmetrics.registerFont(reg_font)
                _FONT_CMAPS[reg_name] = set(reg_font.face.charToGlyph.keys())

                bold_font = TTFont(bold_name, bold_p)
                pdfmetrics.registerFont(bold_font)
                _FONT_CMAPS[bold_name] = set(bold_font.face.charToGlyph.keys())

                if ital_name != reg_name:
                    ital_font = TTFont(ital_name, ital_p)
                    pdfmetrics.registerFont(ital_font)
                    _FONT_CMAPS[ital_name] = set(ital_font.face.charToGlyph.keys())
                if bi_name != bold_name:
                    bi_font = TTFont(bi_name, bi_p)
                    pdfmetrics.registerFont(bi_font)
                    _FONT_CMAPS[bi_name] = set(bi_font.face.charToGlyph.keys())

                pdfmetrics.registerFontFamily(
                    fam,
                    normal=reg_name,
                    bold=bold_name,
                    italic=ital_name,
                    boldItalic=bi_name,
                )
                _REGISTERED_FAMILIES[kind] = (reg_name, bold_name, ital_name, bi_name)
                break
            except Exception as exc:
                logger.debug("Skipping TTF font family %s (%s): %s", kind, reg_p, exc)

    for sym_path in (
        "/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansSymbols-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
    ):
        if Path(sym_path).is_file():
            try:
                sym_font = TTFont("CoreExport_Sym", sym_path)
                pdfmetrics.registerFont(sym_font)
                _FONT_CMAPS["CoreExport_Sym"] = set(sym_font.face.charToGlyph.keys())
                _SYMBOL_FONT_NAME = "CoreExport_Sym"
                break
            except Exception:
                continue


def get_reportlab_font_quad(kind: str) -> tuple[str, str, str, str]:
    """Return ``(regular, bold, italic, bold_italic)`` names for serif/sans/mono."""
    ensure_reportlab_fonts()
    if kind in _REGISTERED_FAMILIES:
        return _REGISTERED_FAMILIES[kind]
    if kind == "serif":
        return ("Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic")
    if kind == "mono":
        return ("Courier", "Courier-Bold", "Courier-Oblique", "Courier-BoldOblique")
    return ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique")


def render_ornament_for_reportlab(ornament: str, font_name: str) -> tuple[str, str]:
    """Pick a font & safe glyph string for ornamental dividers so PDFs never show tofu boxes."""
    ensure_reportlab_fonts()
    raw = (ornament or "").strip()
    if not raw:
        return font_name, ""

    cmap = _FONT_CMAPS.get(font_name)
    if cmap is not None and all((ord(ch) in cmap or ch.isspace()) for ch in raw):
        return font_name, raw

    if _SYMBOL_FONT_NAME:
        sym_cmap = _FONT_CMAPS.get(_SYMBOL_FONT_NAME, set())
        if all((ord(ch) in sym_cmap or ch.isspace()) for ch in raw):
            return _SYMBOL_FONT_NAME, raw

    # Clean typographic fallbacks guaranteed in Liberation + Latin-1 Type1 fonts
    fallback_map = {
        "❦": "※   ※   ※" if (cmap and 0x203B in cmap) else "*   *   *",
        "◆": "▪" if (cmap and 0x25AA in cmap) else "*",
        "✦": "*",
        "▪": "*",
        "─": "-",
        "—": "-",
    }
    converted = "".join(fallback_map.get(ch, ch) for ch in raw)
    if cmap is not None:
        converted = "".join(ch if (ord(ch) in cmap or ch.isspace()) else "*" for ch in converted)
    else:
        # Built-in Latin-1 fallback
        converted = "".join(ch if ord(ch) < 256 else "*" for ch in converted)
    return font_name, converted.strip() or "*   *   *"


@dataclass(frozen=True)
class ParsedMarkdownDoc:
    """Cleanly separated YAML frontmatter metadata + body Markdown."""

    title: str
    subtitle: str
    author: str
    date: str
    category: str
    issue_number: str
    publication: str
    abstract: str
    domain: str
    tags: list[str]
    meta: dict[str, Any]
    body_markdown: str
    raw_frontmatter: dict[str, Any] = field(default_factory=dict)


def _fallback_parse_yaml_lines(yaml_block: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in yaml_block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip()
        if not key:
            continue
        if val.startswith("[") and val.endswith("]"):
            items = [item.strip().strip("\"'") for item in val[1:-1].split(",") if item.strip()]
            out[key] = items
        else:
            out[key] = val.strip("\"'")
    return out


def parse_document_frontmatter(
    raw_content: str,
    *,
    fallback_title: str = "Document",
    strip_duplicate_h1: bool = False,
) -> ParsedMarkdownDoc:
    """Extract YAML frontmatter safely and return clean body Markdown without raw YAML leakage."""
    text = (raw_content or "").lstrip("\ufeff")
    raw_meta: dict[str, Any] = {}
    body = text

    m = _FRONTMATTER_RE.match(text)
    if m:
        yaml_str = m.group(1)
        try:
            loaded = yaml.safe_load(yaml_str)
            if isinstance(loaded, dict):
                raw_meta = {str(k).strip().lower(): v for k, v in loaded.items() if k is not None}
        except Exception:
            raw_meta = _fallback_parse_yaml_lines(yaml_str)
        body = text[m.end() :]

    def _str_meta(*keys: str, default: str = "") -> str:
        for k in keys:
            val = raw_meta.get(k)
            if val is not None and str(val).strip():
                return str(val).strip()
        return default

    raw_tags = raw_meta.get("tags")
    tags: list[str] = []
    if isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    elif isinstance(raw_tags, str) and raw_tags.strip():
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]

    # Determine best document title: frontmatter > leading H1 > fallback_title
    h1_match = _LEADING_H1_RE.match(body)
    leading_h1 = h1_match.group(1).strip() if h1_match else ""
    clean_leading_h1 = re.sub(r"[*_`#]", "", leading_h1).strip()

    meta_title = _str_meta("title")
    resolved_title = meta_title or clean_leading_h1 or (fallback_title or "").strip() or "Document"

    # When publication chrome renders the document title, avoid duplicating an identical leading H1
    if strip_duplicate_h1 and h1_match:
        body = body[h1_match.end() :]

    subtitle = _str_meta("subtitle", "deck")
    domain = _str_meta("domain")
    author = _str_meta("author") or domain
    date_str = _str_meta("date", "published_at") or datetime.now(UTC).strftime("%Y-%m-%d")
    category = _str_meta("category") or (tags[0] if tags else "")
    issue_number = _str_meta("issue_number", "issue")
    publication = _str_meta("publication")
    abstract = _str_meta("abstract")

    return ParsedMarkdownDoc(
        title=resolved_title,
        subtitle=subtitle,
        author=author,
        date=date_str,
        category=category,
        issue_number=issue_number,
        publication=publication,
        abstract=abstract,
        domain=domain,
        tags=tags,
        meta=raw_meta,
        body_markdown=body.strip(),
        raw_frontmatter=raw_meta,
    )


@dataclass(frozen=True)
class TemplateExportProfile:
    """Resolved cross-format design tokens derived declaratively from any MarkdownTemplateSpec."""

    template_id: str
    template_name: str
    paper_tone: str
    is_dark: bool
    page_bg: str
    surface_bg: str
    code_bg: str
    quote_bg: str
    ink: str
    prose: str
    muted: str
    rule: str
    accent: str
    accent_text: str
    accent_on_fill: str
    table_header_bg: str
    table_header_fg: str
    table_zebra_bg: str

    # Typography
    body_font_kind: str  # serif | sans | mono
    heading_font_kind: str
    docx_body_font: str
    docx_heading_font: str
    docx_mono_font: str
    body_size_pt: float
    line_height: float
    margin_in: float

    # Layout tricks (100% declarative from MarkdownTemplateLayout)
    header_style: str
    columns: int
    drop_cap: bool
    section_counters: bool
    sidenotes: bool
    ornamental_hr: str
    pull_quotes: bool
    running_header: bool
    chapter_breaks: bool
    indent_paragraphs: bool
    image_treatment: str

    # Smart CSS-derived tweaks (accommodates custom & future templates automatically)
    header_left_accent_bar: bool = False
    header_centered: bool = False
    h2_uppercase: bool = False
    h2_underline: bool = False
    h2_bottom_rule: bool = False
    brutalist_borders: bool = False


def _extract_css_hints(custom_css: str) -> dict[str, Any]:
    """Read safe visual cues from custom_css so custom and future templates stay faithful."""
    css = (custom_css or "").strip()
    if not css:
        return {}
    low = css.lower()
    hints: dict[str, Any] = {}

    # Detect custom background-color on body / paper variable (e.g. cartoon #fff6d6)
    bg_match = re.search(
        r"(?:--paper|body\s*\{[^}]*background-color)\s*:\s*(#[0-9a-fA-F]{6})",
        css,
        re.IGNORECASE | re.DOTALL,
    )
    if bg_match:
        hints["paper_bg_hint"] = bg_match.group(1)

    if "border-left:" in low and ("tpl-acad-header" in low or "header" in low):
        hints["header_left_accent_bar"] = True
    if "tpl-mag-hero" in low and "text-align: center" in low:
        hints["header_centered"] = True
    if "h2" in low and "text-transform: uppercase" in low:
        hints["h2_uppercase"] = True
    if "h2" in low and "text-decoration: underline" in low:
        hints["h2_underline"] = True
    if "h2" in low and "border-bottom:" in low:
        hints["h2_bottom_rule"] = True
    if "border-w" in low or "3px solid" in low or "3.5px solid" in low or "box-shadow:" in low:
        hints["brutalist_borders"] = True
    return hints


def resolve_template_profile(
    template: MarkdownTemplateSpec | None = None,
    *,
    paper_tone: str | None = None,
    font_size_px: float | None = None,
    line_height: float | None = None,
) -> TemplateExportProfile:
    """Resolve a complete export profile from any MarkdownTemplateSpec (or clean default)."""
    if template is None:
        tone = paper_tone if paper_tone in _PAPER_PALETTES else "light"
        pal = _PAPER_PALETTES[tone]
        is_dark = pal["is_dark"] == "1"
        accent = "#2563EB"
        return TemplateExportProfile(
            template_id="default",
            template_name="Clean Document",
            paper_tone=tone,
            is_dark=is_dark,
            page_bg=pal["page_bg"],
            surface_bg=pal["surface_bg"],
            code_bg=pal["code_bg"],
            quote_bg=pal["quote_bg"],
            ink=pal["ink"],
            prose=pal["prose"],
            muted=pal["muted"],
            rule=pal["rule"],
            accent=accent,
            accent_text=_safe_accent_text(accent, pal["page_bg"], pal["ink"], is_dark=is_dark),
            accent_on_fill=_contrast_on_fill(accent),
            table_header_bg=pal["table_header_bg"],
            table_header_fg=pal["table_header_fg"],
            table_zebra_bg=pal["table_zebra_bg"],
            body_font_kind="sans",
            heading_font_kind="sans",
            docx_body_font="Calibri",
            docx_heading_font="Calibri",
            docx_mono_font="Consolas",
            body_size_pt=10.5,
            line_height=1.5,
            margin_in=0.75,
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
        )

    # Normalize paper tone (PDF studio tones like 'warm'/'parchment'/'original' map cleanly)
    tone_alias = {
        "original": "light",
        "warm": "sepia",
        "parchment": "sepia",
        "light": "light",
        "sepia": "sepia",
        "dark": "dark",
        "midnight": "midnight",
    }
    raw_tone = (paper_tone or template.paper_default or "light").strip().lower()
    tone = tone_alias.get(raw_tone, template.paper_default)
    if tone not in _PAPER_PALETTES:
        tone = "light"

    pal = dict(_PAPER_PALETTES[tone])
    is_dark = pal["is_dark"] == "1"
    css_hints = _extract_css_hints(template.custom_css)

    # If a custom light template declares a warm/tinted paper hint (e.g. #fff6d6), use it subtly
    if not is_dark and not paper_tone and css_hints.get("paper_bg_hint"):
        hint_bg = str(css_hints["paper_bg_hint"])
        if _relative_luminance(hint_bg) > 0.72:
            pal["page_bg"] = hint_bg
            pal["surface_bg"] = _blend_hex(hint_bg, pal["ink"], 0.05)

    accent = template.accent if _HEX_COLOR_RE.match(template.accent or "") else "#6366F1"
    accent_text = _safe_accent_text(accent, pal["page_bg"], pal["ink"], is_dark=is_dark)
    accent_on_fill = _contrast_on_fill(accent)

    # Table header picks rich contrast tinted by template accent on non-dark paper
    if template.layout.header_style == "zine_banner" or css_hints.get("brutalist_borders"):
        tbl_bg = "#111318" if not is_dark else accent
        tbl_fg = _contrast_on_fill(tbl_bg)
    elif is_dark:
        tbl_bg = _blend_hex(pal["surface_bg"], accent, 0.25)
        tbl_fg = "#F8FAFC"
    else:
        tbl_bg = _blend_hex("#1E293B", accent, 0.22)
        tbl_fg = "#FFFFFF"

    body_kind = _classify_font_kind(template.typography.font_family)
    head_kind = _classify_font_kind(template.typography.heading_font)

    # Convert screen px (14-18px) to print-balanced points (9.5-12pt), tighter for multi-column
    px = float(font_size_px if font_size_px is not None else template.typography.base_size_px)
    lh = float(line_height if line_height is not None else template.typography.line_height)
    cols = max(1, min(3, int(template.layout.columns or 1)))

    # Print scaling: 16px on screen ≈ 10.5pt print; 17px book ≈ 11pt; 3-col broadsheet ≈ 8.8pt
    base_pt = max(9.0, min(12.5, px * 0.65))
    if cols == 2:
        base_pt = min(base_pt, 9.6)
    elif cols == 3:
        base_pt = min(base_pt, 8.8)

    lh_clamped = max(1.28, min(1.85, lh * 0.92))
    if cols >= 2:
        lh_clamped = min(lh_clamped, 1.44)

    # Generous book margins for narrow book/monograph layouts, tighter for multi-column print
    if cols >= 3:
        margin_in = 0.55
    elif cols == 2:
        margin_in = 0.62
    elif (
        template.layout.header_style == "book_titlepage" or template.typography.max_width_px <= 700
    ):
        margin_in = 0.92
    else:
        margin_in = 0.78

    return TemplateExportProfile(
        template_id=template.id,
        template_name=template.name,
        paper_tone=tone,
        is_dark=is_dark,
        page_bg=pal["page_bg"],
        surface_bg=pal["surface_bg"],
        code_bg=pal["code_bg"],
        quote_bg=pal["quote_bg"],
        ink=pal["ink"],
        prose=pal["prose"],
        muted=pal["muted"],
        rule=pal["rule"],
        accent=accent,
        accent_text=accent_text,
        accent_on_fill=accent_on_fill,
        table_header_bg=tbl_bg,
        table_header_fg=tbl_fg,
        table_zebra_bg=pal["table_zebra_bg"],
        body_font_kind=body_kind,
        heading_font_kind=head_kind,
        docx_body_font=_docx_font_name(template.typography.font_family, body_kind),
        docx_heading_font=_docx_font_name(template.typography.heading_font, head_kind),
        docx_mono_font=_docx_font_name(template.typography.mono_font, "mono"),
        body_size_pt=round(base_pt, 1),
        line_height=round(lh_clamped, 2),
        margin_in=margin_in,
        header_style=template.layout.header_style,
        columns=cols,
        drop_cap=bool(template.layout.drop_cap),
        section_counters=bool(template.layout.section_counters),
        sidenotes=bool(template.layout.sidenotes),
        ornamental_hr=template.layout.ornamental_hr or "",
        pull_quotes=bool(template.layout.pull_quotes),
        running_header=bool(template.layout.running_header),
        chapter_breaks=bool(template.layout.chapter_breaks),
        indent_paragraphs=bool(template.layout.indent_paragraphs),
        image_treatment=template.layout.image_treatment,
        header_left_accent_bar=bool(css_hints.get("header_left_accent_bar", False)),
        header_centered=bool(css_hints.get("header_centered", False)),
        h2_uppercase=bool(css_hints.get("h2_uppercase", False)),
        h2_underline=bool(css_hints.get("h2_underline", False)),
        h2_bottom_rule=bool(css_hints.get("h2_bottom_rule", False)),
        brutalist_borders=bool(
            css_hints.get("brutalist_borders", False)
            or template.layout.header_style == "zine_banner"
        ),
    )
