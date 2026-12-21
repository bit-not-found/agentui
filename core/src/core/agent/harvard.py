"""Harvard Referencing Guide Engine & Reputable Multi-Source Classifier for the LLM Council.

Ensures every Council Member and the Final Chairperson:
1. Prefer reputable, authoritative, peer-reviewed, institutional, and established journalism
   sources (scoring `.edu`/`.gov`/academic journals/wire services above generic blogs/farms).
2. Cite EVERY factual claim using strict Harvard inline citations: `(Author/Organisation, Year)`
   with automatic disambiguation `(Org, 2026a)`, `(Org, 2026b)` when multiple works share an
   author and year.
3. Append a complete, alphabetically sorted Harvard Reference List:
   `Author/Organisation (Year) *Title*. Available at: URL (Accessed: DD Month YYYY).`
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlparse

ReputabilityTier = Literal["tier1_authoritative", "tier2_reputable", "tier3_general"]

# Canonical organisation names for major reputable domains (for clean Harvard citations)
_KNOWN_ORGS: dict[str, str] = {
    "nature.com": "Nature",
    "science.org": "Science",
    "sciencedirect.com": "ScienceDirect",
    "springer.com": "Springer",
    "ieee.org": "IEEE",
    "ieeexplore.ieee.org": "IEEE",
    "acm.org": "ACM",
    "dl.acm.org": "ACM",
    "arxiv.org": "arXiv",
    "pubmed.ncbi.nlm.nih.gov": "PubMed",
    "ncbi.nlm.nih.gov": "NCBI",
    "nih.gov": "NIH",
    "who.int": "World Health Organization",
    "oecd.org": "OECD",
    "worldbank.org": "World Bank",
    "imf.org": "IMF",
    "un.org": "United Nations",
    "europa.eu": "European Union",
    "sec.gov": "US Securities and Exchange Commission",
    "nasa.gov": "NASA",
    "cdc.gov": "CDC",
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "bbc.com": "BBC News",
    "bbc.co.uk": "BBC News",
    "theguardian.com": "The Guardian",
    "nytimes.com": "The New York Times",
    "washingtonpost.com": "The Washington Post",
    "ft.com": "Financial Times",
    "economist.com": "The Economist",
    "bloomberg.com": "Bloomberg",
    "wsj.com": "The Wall Street Journal",
    "cnbc.com": "CNBC",
    "forbes.com": "Forbes",
    "techcrunch.com": "TechCrunch",
    "arstechnica.com": "Ars Technica",
    "theverge.com": "The Verge",
    "wired.com": "Wired",
    "technologyreview.com": "MIT Technology Review",
    "ign.com": "IGN",
    "gamespot.com": "GameSpot",
    "eurogamer.net": "Eurogamer",
    "pcgamer.com": "PC Gamer",
    "metacritic.com": "Metacritic",
    "rottentomatoes.com": "Rotten Tomatoes",
    "imdb.com": "IMDb",
    "kotaku.com": "Kotaku",
    "polygon.com": "Polygon",
    "github.com": "GitHub",
    "docs.python.org": "Python Software Foundation",
    "developer.mozilla.org": "MDN Web Docs",
    "wikipedia.org": "Wikipedia",
    "en.wikipedia.org": "Wikipedia",
    "britannica.com": "Encyclopaedia Britannica",
    "finance.yahoo.com": "Yahoo Finance",
    "tech.yahoo.com": "Yahoo Tech",
    "reddit.com": "Reddit",
    "substack.com": "Substack",
}

_TIER1_DOMAINS = frozenset(
    {
        "nature.com",
        "science.org",
        "sciencedirect.com",
        "springer.com",
        "ieee.org",
        "ieeexplore.ieee.org",
        "acm.org",
        "dl.acm.org",
        "arxiv.org",
        "pubmed.ncbi.nlm.nih.gov",
        "ncbi.nlm.nih.gov",
        "nih.gov",
        "who.int",
        "oecd.org",
        "worldbank.org",
        "imf.org",
        "un.org",
        "europa.eu",
        "sec.gov",
        "nasa.gov",
        "cdc.gov",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "ft.com",
        "economist.com",
        "nytimes.com",
        "washingtonpost.com",
        "wsj.com",
        "bloomberg.com",
        "technologyreview.com",
        "britannica.com",
    }
)

_TIER2_DOMAINS = frozenset(
    {
        "theguardian.com",
        "cnbc.com",
        "forbes.com",
        "techcrunch.com",
        "arstechnica.com",
        "theverge.com",
        "wired.com",
        "ign.com",
        "gamespot.com",
        "eurogamer.net",
        "pcgamer.com",
        "metacritic.com",
        "rottentomatoes.com",
        "kotaku.com",
        "polygon.com",
        "github.com",
        "docs.python.org",
        "developer.mozilla.org",
        "wikipedia.org",
        "en.wikipedia.org",
        "finance.yahoo.com",
        "tech.yahoo.com",
    }
)

_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_SITE_SUFFIX_RE = re.compile(r"\s*[\|\-–—:]\s*[^|\-–—:]{2,40}$")


@dataclass(frozen=True)
class HarvardSource:
    """Verified web/archive source formatted for strict Harvard referencing."""

    author_or_org: str
    year: str
    title: str
    url: str
    accessed_date: str
    domain: str
    reputability_tier: ReputabilityTier
    suffix: str = ""

    @property
    def inline_cite(self) -> str:
        """Return canonical Harvard inline citation, e.g. `(BBC News, 2026)` or `(IGN, 2026a)`."""
        return f"({self.author_or_org}, {self.year}{self.suffix})"

    def reference_entry(self) -> str:
        """Return canonical Harvard Reference List entry."""
        clean_title = " ".join(self.title.split()).strip().rstrip(".") or self.domain
        return (
            f"{self.author_or_org} ({self.year}{self.suffix}) *{clean_title}*. "
            f"Available at: {self.url} (Accessed: {self.accessed_date})."
        )


def classify_reputability(domain: str) -> tuple[ReputabilityTier, float]:
    """Classify a source domain's reputability tier with a balanced tiebreaker bonus.

    Note: Ranking prioritizes cross-search factual corroboration and topical relevance first;
    reputability acts as a balanced quality tiebreaker rather than blindly elevating loosely
    related scholarly domains over widely corroborated factual reporting.
    """
    d = domain.lower().removeprefix("www.")
    if not d:
        return "tier3_general", 0.0
    if (
        d in _TIER1_DOMAINS
        or d.endswith((".edu", ".gov", ".gov.uk", ".ac.uk", ".ac.za", ".edu.au"))
        or any(d.endswith("." + t1) for t1 in _TIER1_DOMAINS)
    ):
        return "tier1_authoritative", 0.22
    if (
        d in _TIER2_DOMAINS
        or d.endswith(".org")
        or any(d.endswith("." + t2) for t2 in _TIER2_DOMAINS)
    ):
        return "tier2_reputable", 0.12
    return "tier3_general", 0.0


_CORROB_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "against",
        "almost",
        "along",
        "already",
        "also",
        "although",
        "always",
        "among",
        "another",
        "around",
        "article",
        "available",
        "because",
        "before",
        "being",
        "between",
        "could",
        "during",
        "every",
        "first",
        "found",
        "from",
        "great",
        "have",
        "however",
        "including",
        "into",
        "just",
        "known",
        "large",
        "later",
        "least",
        "like",
        "made",
        "make",
        "many",
        "more",
        "most",
        "much",
        "need",
        "news",
        "often",
        "only",
        "other",
        "over",
        "page",
        "part",
        "people",
        "read",
        "recent",
        "report",
        "said",
        "same",
        "several",
        "should",
        "since",
        "some",
        "still",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "time",
        "today",
        "under",
        "using",
        "very",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "without",
        "would",
        "year",
        "years",
    }
)


def _extract_factual_tokens(text: str) -> set[str]:
    """Extract salient factual tokens (numbers/metrics + 4+ char topical words)."""
    tokens: set[str] = set()
    for raw in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9.%$+-]{1,}", text.lower()):
        cleaned = raw.strip(".,;:+-")
        if not cleaned or cleaned in _CORROB_STOPWORDS:
            continue
        has_digit = any(ch.isdigit() for ch in cleaned)
        if has_digit or len(cleaned) >= 4:
            tokens.add(cleaned)
    return tokens


def rank_sources_by_corroboration(
    evidence_store: dict[str, tuple[HarvardSource, str]],
    *,
    query: str,
    source_by_url: dict[str, HarvardSource] | None = None,
    url_hit_counts: dict[str, int] | None = None,
) -> list[tuple[str, HarvardSource, str, float, int]]:
    """Rank sources by cross-domain factual corroboration + topical relevance + quality.

    Instead of blindly elevating academic/scholar domains above everything else, scores each
    source by:
    1. How strongly its factual tokens (numbers, entities, key findings) are independently
       corroborated across OTHER distinct domains gathered across multiple searches.
    2. Direct topical relevance to the user's question and multi-search recurrence.
    3. Content depth and a mild reputability tiebreaker.

    Returns list of `(norm_url, harvard_source, snippet, score, corroborating_domain_count)`.
    """
    if not evidence_store:
        return []

    query_terms = _extract_factual_tokens(query)
    hit_counts = url_hit_counts or {}
    resolved_map = source_by_url or {}

    # 1. Extract factual tokens per source & map each token -> set of distinct domains
    per_url_tokens: dict[str, set[str]] = {}
    token_domains: dict[str, set[str]] = {}
    for norm_u, (orig_s, text) in evidence_store.items():
        hs = resolved_map.get(norm_u, orig_s)
        toks = _extract_factual_tokens(f"{hs.title} {text}")
        per_url_tokens[norm_u] = toks
        for t in toks:
            token_domains.setdefault(t, set()).add(hs.domain)

    # 2. Score each source by cross-domain factual consensus + topical fit + multi-search hits
    scored: list[tuple[str, HarvardSource, str, float, int]] = []
    for norm_u, (orig_s, text) in evidence_store.items():
        hs = resolved_map.get(norm_u, orig_s)
        toks = per_url_tokens[norm_u]
        peer_domain_overlap: dict[str, int] = {}
        corroborated_tok_count = 0
        for t in toks:
            others = token_domains.get(t, set()) - {hs.domain}
            if others:
                corroborated_tok_count += 1
                for od in others:
                    peer_domain_overlap[od] = peer_domain_overlap.get(od, 0) + 1

        # Count independent domains sharing >= 2 salient factual tokens with this source
        corrob_domains = sum(1 for cnt in peer_domain_overlap.values() if cnt >= 2)
        corrob_ratio = corroborated_tok_count / max(len(toks), 1)
        corrob_score = min(1.5, corrob_domains * 0.35) + corrob_ratio * 0.9

        # Direct topical relevance to the user's query
        rel_ratio = (
            sum(1 for qt in query_terms if qt in toks) / max(len(query_terms), 1)
            if query_terms
            else 0.5
        )
        # Multi-search recurrence bonus (source surfaced independently across multiple queries)
        recurrence_bonus = min(0.6, max(0, hit_counts.get(norm_u, 1) - 1) * 0.25)
        depth_bonus = min(0.35, len(text.strip()) / 1800.0)
        _tier, quality_tie = classify_reputability(hs.domain)

        total = corrob_score * 1.6 + rel_ratio * 2.0 + recurrence_bonus + depth_bonus + quality_tie
        scored.append((norm_u, hs, text, total, corrob_domains))

    scored.sort(key=lambda item: (-item[3], -item[4], -len(item[2])))
    return scored


def infer_organisation_name(domain: str, title: str = "") -> str:
    """Resolve a clean Harvard organisation name from a URL domain or page title."""
    d = domain.lower().removeprefix("www.")
    if d in _KNOWN_ORGS:
        return _KNOWN_ORGS[d]
    # Check parent domain match (e.g. "news.bbc.co.uk" -> "bbc.co.uk")
    parts = d.split(".")
    if len(parts) >= 3:
        parent2 = ".".join(parts[-2:])
        parent3 = ".".join(parts[-3:])
        if parent3 in _KNOWN_ORGS:
            return _KNOWN_ORGS[parent3]
        if parent2 in _KNOWN_ORGS:
            return _KNOWN_ORGS[parent2]

    # Try clean brand suffix from title if short & non-generic (e.g. "Article | Reuters")
    if " | " in title or " - " in title:
        tail = re.split(r"\s+[\|\-–—]\s+", title.strip())[-1].strip()
        if 2 <= len(tail) <= 32 and len(tail.split()) <= 4 and not tail.lower().startswith("http"):
            return tail

    # Fallback: humanize primary domain label (e.g., "arstechnica.com" -> "Arstechnica")
    label = parts[-2] if len(parts) >= 2 else (parts[0] if parts else "Unknown Source")
    if label in ("co", "com", "org", "gov", "ac", "edu") and len(parts) >= 3:
        label = parts[-3]
    words = [w.upper() if len(w) <= 3 else w.capitalize() for w in re.split(r"[-_]+", label) if w]
    return " ".join(words) or "Unknown Source"


def infer_publication_year(
    published_at: str | None,
    *,
    url: str = "",
    title: str = "",
    fallback_year: int | None = None,
) -> str:
    """Extract a 4-digit publication year from metadata, URL, or title (or 'n.d.')."""
    for candidate in (published_at or "", url, title):
        m = _YEAR_RE.search(candidate)
        if m:
            return m.group(1)
    return str(fallback_year) if fallback_year else "n.d."


def format_accessed_date(now: datetime.datetime | None = None) -> str:
    """Format access date in Harvard style, e.g. `17 December 2026`."""
    dt = now or datetime.datetime.now(datetime.UTC)
    return f"{dt.day} {dt.strftime('%B %Y')}"


def build_harvard_source(
    *,
    url: str,
    title: str,
    published_at: str | None = None,
    accessed_date: str | None = None,
    fallback_year: int | None = None,
) -> HarvardSource:
    """Build a normalized `HarvardSource` from raw URL/title/date metadata."""
    domain = (urlparse(url).hostname or url).lower().removeprefix("www.")
    tier, _bonus = classify_reputability(domain)
    org = infer_organisation_name(domain, title=title)
    clean_title = _SITE_SUFFIX_RE.sub("", title.strip()).strip() or title.strip() or domain
    year = infer_publication_year(
        published_at,
        url=url,
        title=title,
        fallback_year=fallback_year,
    )
    return HarvardSource(
        author_or_org=org,
        year=year,
        title=clean_title[:160],
        url=url,
        accessed_date=accessed_date or format_accessed_date(),
        domain=domain,
        reputability_tier=tier,
    )


def disambiguate_harvard_sources(sources: list[HarvardSource]) -> list[HarvardSource]:
    """Deduplicate by URL and assign `a`, `b`, `c` suffixes for identical `(Org, Year)` pairs."""
    unique: list[HarvardSource] = []
    seen_urls: set[str] = set()
    for s in sources:
        norm = s.url.rstrip("/")
        if norm in seen_urls:
            continue
        seen_urls.add(norm)
        unique.append(s)

    key_counts: dict[tuple[str, str], int] = {}
    for s in unique:
        key = (s.author_or_org.lower(), s.year)
        key_counts[key] = key_counts.get(key, 0) + 1

    key_seen: dict[tuple[str, str], int] = {}
    disambiguated: list[HarvardSource] = []
    for s in unique:
        key = (s.author_or_org.lower(), s.year)
        if key_counts[key] > 1:
            idx = key_seen.get(key, 0)
            key_seen[key] = idx + 1
            suffix = chr(ord("a") + (idx % 26))
            disambiguated.append(replace(s, suffix=suffix))
        else:
            disambiguated.append(replace(s, suffix=""))
    return disambiguated


def format_harvard_reference_list(sources: list[HarvardSource]) -> str:
    """Render an alphabetically sorted Harvard Reference List."""
    ordered = sorted(
        disambiguate_harvard_sources(sources),
        key=lambda s: (s.author_or_org.lower(), s.year, s.suffix, s.title.lower()),
    )
    return "\n".join(f"- {s.reference_entry()}" for s in ordered)
