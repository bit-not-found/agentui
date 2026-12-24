"""Clean HTML and Markdown extraction with JSON-LD, cards/metrics, anti-bot detection, and links."""

from __future__ import annotations

import html as html_lib
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag

_REMOVE_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "canvas",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "button",
    "input",
    "select",
    "textarea",
}

_BOILERPLATE_RE = re.compile(
    r"(?:^|[\s_-])(?:cookie|consent|banner|modal|popup|newsletter|subscribe|sidebar|"
    r"right-rail|page-column-2|featured-stories|related-stories|trending|tooltip-overlay|"
    r"share|social|breadcrumb|comment|promo|advert|ad|ads|menu|nav|footer|header|"
    r"reflist|references|navbox|mw-editsection|catlinks|printfooter|mw-footer|"
    r"mw-jump-link|vector-header|vector-toc|toc)(?:$|[\s_-])",
    re.IGNORECASE,
)

_LOGIN_BOILERPLATE_PATTERNS = (
    re.compile(
        r"\blog\s*in\s+(?:or\s+)?(?:create\s+(?:an?\s+)?account|sign\s+up|to\s+continue)",
        re.I,
    ),
    re.compile(r"\bsign\s+in\s+(?:or\s+)?(?:create\s+(?:an?\s+)?account|to\s+continue)", re.I),
    re.compile(r"\bverify\s+your\s+email(?:\s+address)?\b", re.I),
    re.compile(r"\bplease\s+(?:log|sign)\s+in\b", re.I),
    re.compile(r"\balready\s+have\s+an\s+account\b", re.I),
    re.compile(r"\bforgot\s+(?:your\s+)?password\b", re.I),
    re.compile(r"\bcreate\s+(?:a\s+free\s+|an?\s+)?account\s+to\s+(?:continue|read|view)\b", re.I),
    re.compile(r"\b(?:sign\s+up|register|subscribe)\s+to\s+(?:continue|read|view|unlock)\b", re.I),
    re.compile(r"\b(?:enable|turn\s+on)\s+javascript(?:\s+and\s+cookies)?\b", re.I),
    re.compile(r"\bjavascript\s+is\s+(?:disabled|required)\b", re.I),
    re.compile(r"\baccept\s+all\s+cookies\b", re.I),
    re.compile(r"\bwe\s+value\s+your\s+privacy\b", re.I),
    re.compile(r"\bjoin\s+now\s+to\s+unlock\b", re.I),
    re.compile(r"\byou\s+must\s+(?:log|sign)\s+in\s+to\s+continue\b", re.I),
)

_REFERENCE_SECTION_HEADING_RE = re.compile(
    r"^\s*#{1,4}\s*(?:references|external\s+links|further\s+reading|see\s+also|"
    r"notes\s+and\s+references|bibliography|citations|footnotes|sources\s+and\s+notes)\s*$",
    re.IGNORECASE,
)

_RETRIEVED_FOOTER_LINE_RE = re.compile(
    r"(?:^\s*(?:\^|\[?\d{1,3}\]?\.?)\s*.*\b(?:retrieved|archived\s+from\s+the\s+original)\b"
    r"|\bretrieved\s+(?:on\s+)?(?:\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})\b"
    r"|\barchived\s+from\s+the\s+original\s+on\b"
    r"|^\s*jump\s+up\s+to\s*:?"
    r"|^\s*all\s+rights\s+reserved\.?\s*$"
    r"|^\s*©\s*\d{4}\b)",
    re.IGNORECASE,
)


def is_boilerplate_snippet(text: str) -> bool:
    """Return True when a search snippet or short passage is a login wall or boilerplate noise."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return True
    if len(cleaned) <= 420 and any(pat.search(cleaned) for pat in _LOGIN_BOILERPLATE_PATTERNS):
        return True
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if lines:
        bad = sum(
            1
            for ln in lines
            if any(pat.search(ln) for pat in _LOGIN_BOILERPLATE_PATTERNS)
            or _RETRIEVED_FOOTER_LINE_RE.search(ln)
        )
        if bad / len(lines) >= 0.5:
            return True
    return False


def strip_reference_and_footer_noise(text: str) -> str:
    """Remove trailing reference/external-link sections, 'Retrieved...' footers, and login walls."""
    if not text:
        return ""
    lines = text.splitlines()
    kept: list[str] = []
    content_chars = 0
    for line in lines:
        stripped = line.strip()
        if content_chars >= 120 and _REFERENCE_SECTION_HEADING_RE.match(stripped):
            break
        if stripped and _RETRIEVED_FOOTER_LINE_RE.search(stripped):
            continue
        if (
            stripped
            and len(stripped) <= 220
            and any(pat.search(stripped) for pat in _LOGIN_BOILERPLATE_PATTERNS)
        ):
            continue
        kept.append(line)
        content_chars += len(stripped)
    return _clean_text("\n".join(kept))


_BLOCK_CHILD_TAGS = {
    "div",
    "p",
    "section",
    "article",
    "main",
    "ul",
    "ol",
    "li",
    "table",
    "dl",
    "blockquote",
    "pre",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}

_LOW_VALUE_LINK_PATH_RE = re.compile(
    r"(/login|/signin|/sign-in|/signup|/sign-up|/register|/premium_login|/account|"
    r"/cart|/checkout|/privacy|/terms|/cookie|/legal|/advertise|/subscribe|/auth/|"
    r"\.(?:png|jpe?g|gif|webp|svg|ico|css|js|woff2?|pdf|zip|mp4|mp3)$)",
    re.IGNORECASE,
)

_ANTI_BOT_RE = re.compile(
    r"(access denied|verify you are human|are you a robot|please enable cookies|"
    r"checking your browser|just a moment\.\.\.|attention required! \| cloudflare|"
    r"pardon our interruption|bot detection|captcha)",
    re.IGNORECASE,
)

_HIGH_SIGNAL_SHORT_RE = re.compile(
    r"(\d|°|%|€|\$|£|R\s?\d|\b(?:am|pm|utc|sast|mon|tue|wed|thu|fri|sat|sun)\b)", re.IGNORECASE
)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class PageLink:
    """A clean clickable link discovered on a crawled webpage."""

    url: str
    text: str
    is_internal: bool


@dataclass(frozen=True)
class ExtractedSection:
    heading: str
    text: str


@dataclass(frozen=True)
class ExtractedPage:
    url: str
    domain: str
    title: str
    published_at: str | None
    text: str
    sections: list[ExtractedSection] = field(default_factory=list)
    outline: list[str] = field(default_factory=list)
    links: list[PageLink] = field(default_factory=list)
    word_count: int = 0
    blocked_reason: str | None = None
    looks_like_js_shell: bool = False


def normalize_domain(url: str) -> str:
    netloc = urlparse(url).netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc


def _registrable_root(domain: str) -> str:
    parts = [p for p in domain.split(".") if p]
    if len(parts) <= 2:
        return domain
    # Handle common two-part public suffixes like co.za, co.uk, com.au
    if parts[-2] in {"co", "com", "org", "gov", "ac", "net"} and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _clean_text(text: str) -> str:
    text = html_lib.unescape(text)
    text = _WHITESPACE_RE.sub(" ", text)
    lines = [line.strip() for line in text.splitlines()]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def _extract_published_date(soup: BeautifulSoup) -> str | None:
    meta_selectors = [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"property": "og:updated_time"}),
        ("meta", {"name": "pubdate"}),
        ("meta", {"name": "publishdate"}),
        ("meta", {"name": "date"}),
        ("meta", {"name": "DC.date.issued"}),
        ("meta", {"itemprop": "datePublished"}),
    ]
    for tag_name, attrs in meta_selectors:
        tag = soup.find(tag_name, attrs=attrs)
        if isinstance(tag, Tag):
            content = str(tag.get("content") or "").strip()
            if content:
                return content[:32]

    time_tag = soup.find("time")
    if isinstance(time_tag, Tag):
        dt = str(time_tag.get("datetime") or time_tag.get_text(" ", strip=True)).strip()
        if dt:
            return dt[:32]
    return None


def _extract_title(soup: BeautifulSoup, fallback_url: str) -> str:
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if isinstance(og_title, Tag):
        val = str(og_title.get("content") or "").strip()
        if val:
            return _clean_text(val)

    if soup.title and soup.title.string:
        val = _clean_text(soup.title.string)
        if val:
            return val

    h1 = soup.find("h1")
    if isinstance(h1, Tag):
        val = _clean_text(h1.get_text(" ", strip=True))
        if val:
            return val

    return fallback_url


def _extract_meta_description(soup: BeautifulSoup) -> str:
    for attrs in (
        {"name": "description"},
        {"property": "og:description"},
        {"name": "twitter:description"},
    ):
        tag = soup.find("meta", attrs=attrs)
        if isinstance(tag, Tag):
            val = _clean_text(str(tag.get("content") or ""))
            if len(val) >= 25:
                return val
    return ""


def _flatten_json_ld_node(node: Any, out: list[str], *, depth: int = 0) -> None:
    if depth > 4 or len(out) >= 24:
        return
    if isinstance(node, list):
        for item in node[:15]:
            _flatten_json_ld_node(item, out, depth=depth + 1)
        return
    if not isinstance(node, dict):
        return

    node_type = str(node.get("@type") or "")
    # Handle FAQPage Q&A cleanly
    if node_type == "Question":
        q_name = _clean_text(str(node.get("name") or ""))
        ans = node.get("acceptedAnswer")
        a_text = ""
        if isinstance(ans, dict):
            a_text = _clean_text(str(ans.get("text") or ""))
        if q_name and a_text:
            out.append(f"Q: {q_name}\nA: {a_text[:500]}")
            return

    for key in ("headline", "name", "description", "articleBody", "text"):
        val = node.get(key)
        if isinstance(val, str):
            cleaned = _clean_text(val)
            if len(cleaned) >= 25 and not cleaned.startswith("http"):
                out.append(cleaned[:800])

    # Extract offers / pricing / ratings
    offers = node.get("offers")
    if isinstance(offers, dict):
        price = offers.get("price")
        currency = offers.get("priceCurrency", "")
        avail = str(offers.get("availability") or "").rsplit("/", 1)[-1]
        if price is not None:
            out.append(f"Price: {currency} {price} ({avail})".strip())

    for nested_key in ("@graph", "mainEntity", "itemListElement"):
        if nested_key in node:
            _flatten_json_ld_node(node[nested_key], out, depth=depth + 1)


def _extract_json_ld_snippets(soup: BeautifulSoup) -> tuple[list[str], str | None]:
    snippets: list[str] = []
    published_at: str | None = None
    seen: set[str] = set()

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw or len(raw) > 250_000:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue

        if published_at is None and isinstance(data, dict):
            for date_key in ("datePublished", "dateModified"):
                if isinstance(data.get(date_key), str) and data[date_key].strip():
                    published_at = data[date_key].strip()[:32]
                    break

        extracted: list[str] = []
        _flatten_json_ld_node(data, extracted)
        for item in extracted:
            key = item[:120].lower()
            if key not in seen:
                seen.add(key)
                snippets.append(item)

    return snippets[:12], published_at


def _extract_links(soup: BeautifulSoup, page_url: str, page_domain: str) -> list[PageLink]:
    """Extract clean clickable links from the page for deep-dive navigation."""
    page_root = _registrable_root(page_domain)
    canonical_self = page_url.rstrip("/")
    links: list[PageLink] = []
    seen_urls: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        raw_href = str(anchor.get("href") or "").strip()
        if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        resolved = urljoin(page_url, raw_href).split("#", 1)[0].strip()
        parsed = urlparse(resolved)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue
        if resolved.rstrip("/") == canonical_self:
            continue
        if _LOW_VALUE_LINK_PATH_RE.search(parsed.path):
            continue

        anchor_text = _clean_text(anchor.get_text(" ", strip=True))
        if not anchor_text or len(anchor_text) < 2 or len(anchor_text) > 160:
            continue

        key = resolved.rstrip("/")
        if key in seen_urls:
            continue
        seen_urls.add(key)

        target_domain = normalize_domain(resolved)
        is_internal = _registrable_root(target_domain) == page_root
        links.append(PageLink(url=resolved, text=anchor_text, is_internal=is_internal))
        if len(links) >= 80:
            break

    return links


def _is_boilerplate(tag: Tag) -> bool:
    if tag.name in _REMOVE_TAGS:
        return True
    if tag.attrs is None:
        return False
    if tag.get("aria-hidden") == "true":
        return True
    role = str(tag.get("role") or "").lower()
    if role in {"navigation", "banner", "contentinfo", "complementary", "dialog"}:
        return True
    if tag.name in {"div", "section", "ul", "ol"}:
        classes = " ".join(tag.get("class") or []) if isinstance(tag.get("class"), list) else ""
        ident = str(tag.get("id") or "")
        combined = f"{classes} {ident}".strip()
        if combined and _BOILERPLATE_RE.search(combined):
            is_explicit_rail = bool(
                re.search(
                    r"(sidebar|right-rail|page-column-2|featured-stories|tooltip-overlay)",
                    combined,
                    re.IGNORECASE,
                )
            )
            # Never prune genuine article content wrappers (e.g. WordPress group divs
            # holding real h2/h3 headings or multiple paragraphs) unless explicitly a rail/tooltip.
            if not is_explicit_rail and (
                tag.find(["h1", "h2", "h3"]) is not None or len(tag.find_all("p")) >= 2
            ):
                return False
            max_prune_len = 5000 if is_explicit_rail else 1500
            if len(tag.get_text(" ", strip=True)) < max_prune_len:
                return True
    return False


def _format_table(table: Tag) -> str:
    parsed_rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [
            _clean_text(cell.get_text(" ", strip=True)).replace("|", "\\|")
            for cell in tr.find_all(["th", "td"])
        ]
        if any(cells):
            parsed_rows.append(cells)
    if not parsed_rows:
        return ""
    width = max(len(r) for r in parsed_rows)
    if width == 1:
        return "\n".join(r[0] for r in parsed_rows if r[0])
    padded = [r + [""] * (width - len(r)) for r in parsed_rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_definition_list(dl: Tag) -> str:
    pairs: list[str] = []
    current_term = ""
    for child in dl.find_all(["dt", "dd"], recursive=False):
        txt = _clean_text(child.get_text(" ", strip=True))
        if not txt:
            continue
        if child.name == "dt":
            current_term = txt
        elif child.name == "dd":
            pairs.append(f"{current_term}: {txt}" if current_term else txt)
    return "\n".join(pairs)


def _detect_js_shell(html: str, word_count: int) -> bool:
    if word_count >= 75:
        return False
    lower = html.lower()
    script_count = lower.count("<script")
    js_markers = (
        'id="__next"',
        'id="root"',
        'id="app"',
        "enable javascript",
        "requires javascript",
        "window.__initial_state__",
        "__nuxt__",
    )
    return script_count >= 5 and (word_count < 40 or any(m in lower for m in js_markers))


def _detect_anti_bot(title: str, text: str, word_count: int) -> str | None:
    if word_count > 120:
        return None
    sample = f"{title} {text[:500]}"
    match = _ANTI_BOT_RE.search(sample)
    if match:
        return f"anti_bot_or_access_denied ({match.group(0).lower()})"
    return None


_LOW_VALUE_IMG_RE = re.compile(
    r"(?:sprite|icon|logo|avatar|badge|pixel|tracker|spacer|blank\.gif|1x1|gravatar|emoji)",
    re.IGNORECASE,
)


def _inline_to_markdown(tag: Tag, page_url: str, *, depth: int = 0) -> str:
    """Convert inline HTML (`strong`, `em`, `code`, `a`, `br`) into clean Markdown."""
    from bs4 import NavigableString

    if depth > 6:
        return _clean_text(tag.get_text(" ", strip=True))
    parts: list[str] = []
    for child in tag.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if name == "br":
            parts.append("\n")
        elif name in ("strong", "b"):
            inner = _clean_text(_inline_to_markdown(child, page_url, depth=depth + 1))
            if inner and not inner.startswith("**"):
                parts.append(f" **{inner}** ")
        elif name in ("em", "i"):
            inner = _clean_text(_inline_to_markdown(child, page_url, depth=depth + 1))
            if inner and not inner.startswith("*"):
                parts.append(f" *{inner}* ")
        elif name == "code":
            inner = child.get_text("", strip=True).replace("`", "'")
            if inner:
                parts.append(f" `{inner}` ")
        elif name == "a" and child.get("href"):
            raw_href = str(child.get("href") or "").strip()
            label = _clean_text(child.get_text(" ", strip=True))
            if not label:
                continue
            resolved = urljoin(page_url, raw_href).split("#", 1)[0].strip()
            parsed = urlparse(resolved)
            if (
                parsed.scheme in ("http", "https")
                and parsed.netloc
                and not _LOW_VALUE_LINK_PATH_RE.search(parsed.path)
                and len(label) <= 120
            ):
                safe_lbl = label.replace("[", "(").replace("]", ")")
                parts.append(f" [{safe_lbl}]({resolved}) ")
            else:
                parts.append(f" {label} ")
        else:
            parts.append(_inline_to_markdown(child, page_url, depth=depth + 1))

    raw = "".join(parts)
    # Collapse excess spaces around punctuation cleanly while keeping intentional newlines
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\s+([,.;:!?])", r"\1", raw)
    raw = re.sub(r"\(\s+", "(", raw)
    raw = re.sub(r"\s+\)", ")", raw)
    return _clean_text(raw)


def _format_code_block(pre: Tag) -> str:
    code_el = pre.find("code")
    lang = ""
    if isinstance(code_el, Tag):
        classes = code_el.get("class") or []
        if isinstance(classes, list):
            for cls in classes:
                m = re.match(r"^(?:language|lang)-([a-zA-Z0-9_+-]+)$", str(cls))
                if m:
                    lang = m.group(1).lower()
                    break
        body = code_el.get_text("", strip=False).strip("\n")
    else:
        body = pre.get_text("", strip=False).strip("\n")
    if not body.strip():
        return ""
    body = body.replace("```", "` ` `")[:4000]
    return f"```{lang}\n{body}\n```"


def _extract_image_markdown(elem: Tag, page_url: str) -> str:
    img = elem if elem.name == "img" else elem.find("img")
    if not isinstance(img, Tag):
        return ""
    src = str(img.get("src") or img.get("data-src") or img.get("data-original") or "").strip()
    if not src or src.startswith("data:"):
        return ""
    resolved = urljoin(page_url, src).strip()
    parsed = urlparse(resolved)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    if _LOW_VALUE_IMG_RE.search(resolved):
        return ""
    # Skip tiny icons if width/height attributes explicitly declare < 80px
    for dim_attr in ("width", "height"):
        raw_dim = str(img.get(dim_attr) or "").strip().removesuffix("px")
        if raw_dim.isdigit() and int(raw_dim) < 80:
            return ""
    alt = _clean_text(str(img.get("alt") or ""))
    if elem.name == "figure":
        figcap = elem.find("figcaption")
        if isinstance(figcap, Tag):
            cap_txt = _clean_text(figcap.get_text(" ", strip=True))
            if cap_txt:
                alt = cap_txt
    if _LOW_VALUE_IMG_RE.search(alt):
        return ""
    safe_alt = (alt or "Image").replace("[", "(").replace("]", ")")[:140]
    return f"![{safe_alt}]({resolved})"


def _join_markdown_blocks(blocks: list[str]) -> str:
    """Join blocks with clean Markdown spacing (single newline for list runs, blank line else)."""
    if not blocks:
        return ""
    out: list[str] = [blocks[0]]
    for blk in blocks[1:]:
        prev = out[-1]
        both_bullets = prev.startswith("- ") and blk.startswith("- ")
        out.append(("\n" if both_bullets else "\n\n") + blk)
    return "".join(out)


def _text_preserving_br(tag: Tag) -> str:
    """Extract text from a tag while turning `<br>` elements into clean newlines."""
    if tag.find("br") is not None:
        raw = tag.get_text("\n", strip=True)
        return _clean_text(raw)
    return _clean_text(tag.get_text(" ", strip=True))


def _extract_main_markdown_trafilatura(cleaned_html: str, url: str) -> str | None:
    """Extract clean article markdown via `trafilatura` (falling back to `readability-lxml`)."""
    try:
        import trafilatura

        extracted = trafilatura.extract(
            cleaned_html,
            url=url,
            output_format="markdown",
            include_tables=True,
            include_comments=False,
            include_formatting=True,
            include_links=False,
            favor_precision=True,
            deduplicate=True,
        )
        if extracted and extracted.strip():
            return strip_reference_and_footer_noise(extracted)
    except Exception:
        pass

    try:
        from readability import Document

        summary_html = Document(cleaned_html).summary()
        if summary_html and summary_html.strip():
            rsoup = BeautifulSoup(summary_html, "html.parser")
            plain = rsoup.get_text("\n", strip=True)
            if plain.strip():
                return strip_reference_and_footer_noise(plain)
    except Exception:
        pass

    return None


def _parse_markdown_to_sections(markdown: str) -> list[ExtractedSection]:
    """Parse Markdown text into heading-scoped ExtractedSection entries."""
    sections: list[ExtractedSection] = []
    current_heading = ""
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_lines
        body = strip_reference_and_footer_noise("\n".join(current_lines))
        if body:
            sections.append(ExtractedSection(heading=current_heading, text=body))
        current_lines = []

    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                if _REFERENCE_SECTION_HEADING_RE.match(stripped) and sections:
                    break
                _flush()
                current_heading = heading[:200]
                continue
        current_lines.append(line)
    _flush()
    return sections


def extract_html(url: str, html: str) -> ExtractedPage:
    """Extract clean, section-structured text using trafilatura (with readability/BS4 fallback)."""
    soup = BeautifulSoup(html, "html.parser")
    domain = normalize_domain(url)
    title = _extract_title(soup, fallback_url=url)
    meta_desc = _extract_meta_description(soup)
    json_ld_snippets, ld_published = _extract_json_ld_snippets(soup)
    published_at = _extract_published_date(soup) or ld_published

    # Extract clickable links BEFORE pruning nav/boilerplate so useful subpage links are found
    links = _extract_links(soup, page_url=url, page_domain=domain)

    # Remove navbars, footers, reference lists, and boilerplate containers BEFORE extraction
    for tag in list(soup.find_all(True)):
        if tag.parent is None:
            continue
        if _is_boilerplate(tag):
            tag.decompose()

    cleaned_html_str = str(soup)
    traf_md = _extract_main_markdown_trafilatura(cleaned_html_str, url)

    root: Tag | BeautifulSoup = soup.body or soup
    for selector in (
        ("article", {}),
        ("main", {}),
        (None, {"role": "main"}),
        ("div", {"class": "page-column-1"}),
    ):
        tag_name, attrs = selector
        candidate = soup.find(tag_name, attrs=attrs) if tag_name else soup.find(attrs=attrs)
        if isinstance(candidate, Tag) and len(candidate.get_text(" ", strip=True).split()) >= 25:
            root = candidate
            break

    bs_sections: list[ExtractedSection] = []
    current_heading = ""
    current_blocks: list[str] = []
    seen_blocks: set[str] = set()

    def _flush() -> None:
        nonlocal current_blocks
        if current_blocks:
            joined = strip_reference_and_footer_noise(_join_markdown_blocks(current_blocks))
            if joined:
                bs_sections.append(
                    ExtractedSection(
                        heading=current_heading,
                        text=joined,
                    )
                )
            current_blocks = []

    image_count = 0
    block_tags = (
        "h1",
        "h2",
        "h3",
        "h4",
        "p",
        "li",
        "blockquote",
        "pre",
        "table",
        "dl",
        "figure",
        "img",
        "div",
    )
    skip_after_references = False
    for elem in root.find_all(block_tags):
        if skip_after_references:
            break
        if elem.name != "table" and elem.find_parent("table") is not None:
            continue
        if elem.name != "dl" and elem.find_parent("dl") is not None:
            continue
        if elem.name == "img" and elem.find_parent("figure") is not None:
            continue
        if (
            elem.name in ("p", "div")
            and elem.find_parent(("li", "blockquote", "figure")) is not None
        ):
            continue
        if elem.name == "div":
            br_count = len(elem.find_all("br"))
            has_block_children = elem.find(_BLOCK_CHILD_TAGS) is not None
            if has_block_children:
                if br_count < 4 or elem.find(["h1", "h2", "h3", "article", "main", "table"]):
                    continue
                direct_len = sum(
                    len(s.strip()) for s in elem.find_all(string=True, recursive=False)
                )
                if direct_len < 80:
                    continue
            if elem.find_parent(("p", "h1", "h2", "h3", "h4", "blockquote", "pre")) is not None:
                continue

        if elem.name in ("h1", "h2", "h3", "h4"):
            heading_text = _clean_text(elem.get_text(" ", strip=True))
            if heading_text and len(heading_text) <= 200:
                if _REFERENCE_SECTION_HEADING_RE.match(f"## {heading_text}") and (
                    bs_sections or current_blocks
                ):
                    _flush()
                    skip_after_references = True
                    continue
                _flush()
                current_heading = heading_text
            continue

        if elem.name in ("figure", "img"):
            if image_count >= 12:
                continue
            img_md = _extract_image_markdown(elem, url)
            if img_md and img_md not in seen_blocks:
                seen_blocks.add(img_md)
                current_blocks.append(img_md)
                image_count += 1
            continue

        if elem.name == "table":
            block_text = _format_table(elem)
        elif elem.name == "dl":
            block_text = _format_definition_list(elem)
        elif elem.name == "pre":
            block_text = _format_code_block(elem)
        elif elem.name == "blockquote":
            raw_q = _inline_to_markdown(elem, url)
            block_text = "\n".join(f"> {ln}" for ln in raw_q.splitlines() if ln.strip())
        elif elem.name == "li":
            raw = _inline_to_markdown(elem, url)
            block_text = f"- {raw}" if raw else ""
        elif elem.name == "p":
            block_text = _inline_to_markdown(elem, url)
        else:
            block_text = _text_preserving_br(elem)

        if not block_text:
            continue
        if elem.name == "div":
            if len(block_text) < 12 and not _HIGH_SIGNAL_SHORT_RE.search(block_text):
                continue
        elif elem.name not in ("pre", "blockquote", "table") and (
            len(block_text) < 15 and not _HIGH_SIGNAL_SHORT_RE.search(block_text)
        ):
            continue
        if block_text in seen_blocks:
            continue
        seen_blocks.add(block_text)
        current_blocks.append(block_text)

    _flush()

    # Prefer trafilatura/readability clean main-content extraction whenever it captured
    # substantive prose and didn't lose structured tables, rich figures/code, <dl> cards,
    # or multi-heading listicle outlines.
    traf_sections = _parse_markdown_to_sections(traf_md) if traf_md else []
    traf_words = sum(len(s.text.split()) for s in traf_sections)
    bs_words = sum(len(s.text.split()) for s in bs_sections)
    has_dl_cards = root.find("dl") is not None
    bs_headings = sum(1 for s in bs_sections if s.heading)
    traf_headings = sum(1 for s in traf_sections if s.heading)
    bs_joined = "\n".join(s.text for s in bs_sections)
    traf_joined = "\n".join(s.text for s in traf_sections)
    bs_has_table_pipes = "|" in bs_joined
    traf_has_table_pipes = "|" in traf_joined
    traf_lost_rich_md = (
        ("```" in bs_joined and "```" not in traf_joined)
        or ("![" in bs_joined and "![" not in traf_joined)
        or ("](" in bs_joined and "](" not in traf_joined)
    )
    use_traf = (
        bool(traf_sections)
        and traf_words >= 30
        and not (has_dl_cards and traf_words < bs_words)
        and not (bs_has_table_pipes and not traf_has_table_pipes)
        and not traf_lost_rich_md
        and not (bs_headings >= 5 and traf_headings < max(2, bs_headings // 2))
    )

    sections = traf_sections if use_traf else bs_sections

    # Fall back to clean full-body text if structured extraction only grabbed nav/list stubs
    extracted_words = sum(len(s.text.split()) for s in sections)
    if extracted_words < 35:
        fallback_lines: list[str] = []
        seen_fallback: set[str] = set()
        for raw_line in root.get_text("\n", strip=True).splitlines():
            line = _clean_text(raw_line)
            if not line or line in seen_fallback:
                continue
            if len(line) < 6 and not _HIGH_SIGNAL_SHORT_RE.search(line):
                continue
            seen_fallback.add(line)
            fallback_lines.append(line)
        fallback_text = strip_reference_and_footer_noise("\n".join(fallback_lines[:240]))
        if len(fallback_text.split()) > extracted_words + 15:
            sections = [ExtractedSection(heading=title, text=fallback_text)]
            extracted_words = len(fallback_text.split())

    # Append structured JSON-LD / meta description facts only when they add real substance
    structured_bits: list[str] = []
    existing_preview = " ".join(s.text[:400] for s in sections).lower()
    if extracted_words < 90 and meta_desc and meta_desc[:60].lower() not in existing_preview:
        structured_bits.append(meta_desc)
    for snippet in json_ld_snippets:
        is_rich_ld = snippet.startswith(("Q: ", "Price: ")) or len(snippet) >= 220
        if (is_rich_ld or extracted_words < 90) and snippet[:60].lower() not in existing_preview:
            structured_bits.append(snippet)
    if structured_bits:
        sections.append(
            ExtractedSection(
                heading="Structured Page Details",
                text="\n\n".join(structured_bits),
            )
        )

    full_parts = []
    outline: list[str] = []
    seen_outline: set[str] = set()
    for sec in sections:
        if sec.heading:
            full_parts.append(f"## {sec.heading}\n{sec.text}")
            if (
                sec.heading != "Structured Page Details"
                and sec.heading.lower() != title.lower()
                and sec.heading.lower() not in seen_outline
            ):
                seen_outline.add(sec.heading.lower())
                outline.append(sec.heading)
        else:
            full_parts.append(sec.text)
    full_text = strip_reference_and_footer_noise("\n\n".join(full_parts))
    word_count = len(full_text.split())

    blocked_reason = _detect_anti_bot(title, full_text, word_count)
    js_shell = _detect_js_shell(html, word_count)

    return ExtractedPage(
        url=url,
        domain=domain,
        title=title,
        published_at=published_at,
        text=full_text,
        sections=sections,
        outline=outline,
        links=links,
        word_count=word_count,
        blocked_reason=blocked_reason,
        looks_like_js_shell=js_shell,
    )


def extract_markdown(
    url: str,
    markdown: str,
    *,
    title: str = "",
    published_at: str | None = None,
    links: list[PageLink] | None = None,
) -> ExtractedPage:
    """Parse already-extracted Markdown (e.g. from Crawl4AI) into sections."""
    lines = markdown.splitlines()
    sections: list[ExtractedSection] = []
    current_heading = ""
    current_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_lines
        body = _clean_text("\n".join(current_lines))
        if body:
            sections.append(ExtractedSection(heading=current_heading, text=body))
        current_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                _flush()
                current_heading = heading[:200]
                continue
        current_lines.append(line)
    _flush()

    full_text = _clean_text(markdown)
    fallback_title = sections[0].heading if sections and sections[0].heading else url
    resolved_title = title.strip() or fallback_title
    outline = [
        s.heading for s in sections if s.heading and s.heading.lower() != resolved_title.lower()
    ]
    return ExtractedPage(
        url=url,
        domain=normalize_domain(url),
        title=resolved_title,
        published_at=published_at,
        text=full_text,
        sections=sections,
        outline=outline,
        links=links or [],
        word_count=len(full_text.split()),
    )
