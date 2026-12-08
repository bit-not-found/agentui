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
    r"share|social|breadcrumb|comment|promo|advert|ad|ads|menu|nav|footer|header)(?:$|[\s_-])",
    re.IGNORECASE,
)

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
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [_clean_text(cell.get_text(" ", strip=True)) for cell in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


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


def extract_html(url: str, html: str) -> ExtractedPage:
    """Extract clean, section-structured text, structured metadata, and clickable links."""
    soup = BeautifulSoup(html, "html.parser")
    domain = normalize_domain(url)
    title = _extract_title(soup, fallback_url=url)
    meta_desc = _extract_meta_description(soup)
    json_ld_snippets, ld_published = _extract_json_ld_snippets(soup)
    published_at = _extract_published_date(soup) or ld_published

    # Extract clickable links BEFORE pruning nav/boilerplate so useful subpage links are found
    links = _extract_links(soup, page_url=url, page_domain=domain)

    # Remove noise tags
    for tag in list(soup.find_all(True)):
        if tag.parent is None:
            continue
        if _is_boilerplate(tag):
            tag.decompose()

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

    sections: list[ExtractedSection] = []
    current_heading = ""
    current_blocks: list[str] = []
    seen_blocks: set[str] = set()

    def _flush() -> None:
        nonlocal current_blocks
        if current_blocks:
            sections.append(
                ExtractedSection(
                    heading=current_heading,
                    text="\n".join(current_blocks),
                )
            )
            current_blocks = []

    block_tags = ("h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre", "table", "dl", "div")
    for elem in root.find_all(block_tags):
        if elem.name != "table" and elem.find_parent("table") is not None:
            continue
        if elem.name != "dl" and elem.find_parent("dl") is not None:
            continue
        if elem.name in ("p", "div") and elem.find_parent("li") is not None:
            continue
        if elem.name == "div":
            # Only capture leaf divs (no nested block children) so card metrics like
            # "27° Hi", "RealFeel 33°", "Max UV Index 14.0" are extracted without duplication.
            if elem.find(_BLOCK_CHILD_TAGS) is not None:
                continue
            # Skip divs inside a <p> or heading already captured
            if elem.find_parent(("p", "h1", "h2", "h3", "h4", "blockquote", "pre")) is not None:
                continue

        if elem.name in ("h1", "h2", "h3", "h4"):
            heading_text = _clean_text(elem.get_text(" ", strip=True))
            if heading_text and len(heading_text) <= 200:
                _flush()
                current_heading = heading_text
            continue

        if elem.name == "table":
            block_text = _format_table(elem)
        elif elem.name == "dl":
            block_text = _format_definition_list(elem)
        elif elem.name == "li":
            raw = _clean_text(elem.get_text(" ", strip=True))
            block_text = f"- {raw}" if raw else ""
        else:
            block_text = _clean_text(elem.get_text(" ", strip=True))

        if not block_text:
            continue
        if elem.name == "div":
            # Keep leaf divs that look like real sentences, dates, metrics, or label/value pairs
            if len(block_text) < 12 and not _HIGH_SIGNAL_SHORT_RE.search(block_text):
                continue
        elif len(block_text) < 15 and not _HIGH_SIGNAL_SHORT_RE.search(block_text):
            continue
        if block_text in seen_blocks:
            continue
        seen_blocks.add(block_text)
        current_blocks.append(block_text)

    _flush()

    # Only fall back to raw container text if structured extraction produced almost nothing
    extracted_words = sum(len(s.text.split()) for s in sections)
    if extracted_words < 15 and not sections:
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
        if fallback_lines:
            sections = [ExtractedSection(heading=title, text="\n".join(fallback_lines[:200]))]

    # Append structured JSON-LD / meta description facts only when they add real substance
    # (avoid generic SEO blurbs outranking actual extracted page content).
    structured_bits: list[str] = []
    existing_preview = " ".join(s.text[:400] for s in sections).lower()
    if extracted_words < 90 and meta_desc and meta_desc[:60].lower() not in existing_preview:
        structured_bits.append(meta_desc)
    for snippet in json_ld_snippets:
        # Always keep FAQ Q&A, prices, and substantial article bodies; skip short SEO blurbs
        # when the main page already yielded rich body content.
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
    full_text = "\n\n".join(full_parts).strip()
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
