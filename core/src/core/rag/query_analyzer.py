"""Query intelligence: recency detection, temporal date injection, complexity & snippet checks.

Inspired by Optimized Search (SearXNG + Vane/Perplexica v2.1.1), tailored for
local small-to-medium Ollama models (1.7B–4B) running on CPU.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True)
class DateTimeContext:
    iso: str
    date: str
    time: str
    day_name: str
    month_name: str
    year: int
    timezone_name: str
    tomorrow_date: str
    tomorrow_day: str
    yesterday_date: str
    yesterday_day: str

    @property
    def summary_line(self) -> str:
        return (
            f"Today is {self.date} ({self.day_name}, {self.month_name} {self.year}), "
            f"current local time {self.time} {self.timezone_name}. "
            f"Tomorrow is {self.tomorrow_date} ({self.tomorrow_day})."
        )


@dataclass(frozen=True)
class ComplexityTrigger:
    kind: str
    reason: str
    weight: str = "normal"


@dataclass(frozen=True)
class QueryAnalysis:
    original_query: str
    enriched_query: str
    token_count: int
    is_temporal: bool
    needs_fresh: bool
    fresh_reason: str
    fresh_confidence: float
    triggers: list[ComplexityTrigger] = field(default_factory=list)
    recommended_mode: str = "simple"  # "simple" or "deep"
    dt: DateTimeContext | None = None


@dataclass(frozen=True)
class SnippetAssessment:
    needs_full_fetch: bool
    reason: str
    confidence: float


def get_datetime_context(timezone_name: str | None = None) -> DateTimeContext:
    """Resolve current date/time in configured IANA timezone or local OS timezone."""
    now: datetime.datetime
    tz_label: str
    if timezone_name:
        try:
            tz = ZoneInfo(timezone_name)
            now = datetime.datetime.now(tz)
            tz_label = timezone_name
        except ZoneInfoNotFoundError:
            now = datetime.datetime.now().astimezone()
            tz_label = now.tzname() or "UTC"
    else:
        now = datetime.datetime.now().astimezone()
        tz_label = now.tzname() or "UTC"

    tomorrow = now + datetime.timedelta(days=1)
    yesterday = now - datetime.timedelta(days=1)
    return DateTimeContext(
        iso=now.isoformat(),
        date=now.strftime("%Y-%m-%d"),
        time=now.strftime("%H:%M:%S"),
        day_name=now.strftime("%A"),
        month_name=now.strftime("%B"),
        year=now.year,
        timezone_name=tz_label,
        tomorrow_date=tomorrow.strftime("%Y-%m-%d"),
        tomorrow_day=tomorrow.strftime("%A"),
        yesterday_date=yesterday.strftime("%Y-%m-%d"),
        yesterday_day=yesterday.strftime("%A"),
    )


def detect_recency_need(query: str, dt: DateTimeContext) -> tuple[bool, str, float]:
    """Organically detect whether a query requires fresh information beyond LLM training."""
    q = query.lower()

    # 1. Explicit recent/future years (2024+)
    years_found = re.findall(r"\b(20[2-9]\d)\b", q)
    recent_years = sorted({int(y) for y in years_found if int(y) >= 2024})
    if recent_years:
        year_str = ", ".join(str(y) for y in recent_years)
        return True, f"References {year_str} (post-cutoff)", 0.95

    # 2. Current-year references
    if re.search(rf"\b(this year|{dt.year}|in {dt.year})\b", q):
        return True, f"References current year ({dt.year})", 0.85

    # 3. High-confidence recency phrases
    high_patterns = [
        (
            r"\bjust\s+(announced|released|launched|shipped|dropped|published)\b",
            "just released",
            0.85,
        ),
        (r"\bbreaking\s+(news|story)\b", "breaking news", 0.85),
        (r"\bnew(?:ly)?\s+(released|launched|announced|discovered)\b", "newly announced", 0.80),
        (r"\bas\s+of\s+(today|now|(?:late|early)\s+\d{4})\b", "as of today/now", 0.80),
    ]
    for pat, reason, conf in high_patterns:
        if re.search(pat, q):
            return True, f"Recency indicator: {reason}", conf

    # 4. Medium-confidence recency indicators
    med_patterns = [
        (r"\bthe\s+latest\b", "the latest", 0.65),
        (r"\bwhat'?s\s+new\b", "what's new", 0.60),
        (r"\brecent(?:ly)?\b(?!.*(?:history|historically|ancient|old))", "recently", 0.55),
        (r"\bupdate\w*\s+(on|about|to|for)\b", "update on", 0.55),
        (r"\bthis\s+(week|month|quarter|weekend)\b", "this week/month/quarter", 0.60),
        (r"\b(since|after|post)\s+(20[2-9]\d|last\s+(year|month))\b", "post-recent date", 0.70),
        (r"\bupcoming\b", "upcoming", 0.55),
        (r"\bnow available\b", "now available", 0.70),
        (r"\bany\s+(news|updates?)\s+(on|about|regarding)\b", "news/updates", 0.60),
    ]
    for pat, reason, conf in med_patterns:
        if re.search(pat, q):
            return True, f"Recency indicator: {reason}", conf

    # 5. Live / time-sensitive domains
    live_patterns = [
        (r"\b(weather|forecast|temperature)\b", "live weather", 0.75),
        (
            r"\b(stock|share|crypto|bitcoin|rand|usd|exchange)\s+(price|rate|market|value)\b"
            r"|\b(bitcoin|crypto|stock|exchange)\s+price\b",
            "live price",
            0.65,
        ),
        (r"\b(today|tomorrow|tonight|yesterday)\b", "relative date", 0.75),
        (
            r"\b(?:live\s+score|box\s+score|final\s+score|match\s+score|game\s+score|"
            r"score\s+of\s+(?:the\s+)?(?:game|match)|"
            r"who\s+won\s+(?:the\s+|last\s+night'?s\s+)?(?:game|match)|"
            r"(?:nba|nfl|mlb|nhl|mls|epl|ufc|f1|premier\s+league|champions\s+league|la\s+liga|"
            r"bundesliga|serie\s+a|world\s+cup)\s+(?:scores?|standings|results?|match|game)|"
            r"(?:league\s+)?standings|leaderboard)\b",
            "sports/live score",
            0.60,
        ),
    ]
    for pat, reason, conf in live_patterns:
        if re.search(pat, q):
            return True, f"Time-sensitive topic: {reason}", conf

    return False, "", 0.0


def is_temporal_query(query: str) -> bool:
    patterns = (
        r"\btoday\b",
        r"\btomorrow\b",
        r"\byesterday\b",
        r"\btonight\b",
        r"\bthis\s+(week|month|year|weekend)\b",
        r"\bnext\s+(week|month|year)\b",
        r"\blast\s+(week|month|year)\b",
        r"\bnow\b",
        r"\bcurrent(?:ly)?\b",
        r"\blatest\b",
        r"\brecent(?:ly)?\b",
        r"\bupcoming\b",
        r"\bweather\b",
        r"\bforecast\b",
        r"\bnews\b",
        r"\b(?:live|final|box|match|game)\s+score\b",
        r"\bwhat\s+(day|date|time)\b",
    )
    q = query.lower()
    return any(re.search(p, q) for p in patterns)


_COMPARISON_RE = re.compile(
    r"\b(?:vs\.?|versus|compare|comparison|difference(?:s)?|better\s+than|alternative\s+to|"
    r"pros\s+and\s+cons)\b",
    re.IGNORECASE,
)

_CURRENT_ENTITY_REF_RE = re.compile(
    r"\b(?:current|currently|standard|latest|new|newest|modern)\b",
    re.IGNORECASE,
)

_CONVERSATIONAL_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:tell\s+me|explain|compare|find|search(?:\s+for)?|look\s+up|show\s+me|give\s+me|list)\s+"
    r"|please\s+(?:tell\s+me|explain|compare|find|search(?:\s+for)?|look\s+up|show\s+me|give\s+me|list)\s+"
    r"|i\s+(?:want|need|'d\s+like)\s+to\s+(?:know|find|see|compare|learn)\s+(?:about\s+)?"
    r"|(?:tell\s+me|show\s+me|give\s+me|find\s+me|search(?:\s+the\s+web|\s+online)?\s+for|look\s+up)\s+(?:about\s+)?"
    r"|what\s+(?:is|are|'s)\s+(?:the\s+)?"
    r"|how\s+(?:is|are|does|do)\s+"
    r")",
    re.IGNORECASE,
)


def inject_comparison_year(
    query: str,
    dt: DateTimeContext,
    *,
    original_prompt: str = "",
) -> str:
    """Inject current year into comparison queries referencing current/standard/latest/new."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return ""
    if re.search(r"\b20\d{2}\b", cleaned):
        return cleaned
    combined = f"{cleaned} {original_prompt}".strip()
    if _COMPARISON_RE.search(combined) and _CURRENT_ENTITY_REF_RE.search(combined):
        return f"{cleaned} {dt.year}"
    return cleaned


def sanitize_search_query(
    query: str,
    *,
    dt: DateTimeContext | None = None,
    max_words: int = 10,
) -> str:
    """Convert raw user sentences into a complete, standalone keyword query (no truncation)."""
    eff_dt = dt or get_datetime_context()
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return ""
    # Strip surrounding quotes and stacked conversational prefixes/trailing punctuation
    cleaned = cleaned.strip("\"'`")
    for _ in range(3):
        updated = _CONVERSATIONAL_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned or not updated:
            break
        cleaned = updated
    cleaned = re.sub(r"[?!]+$", "", cleaned).strip(" ,;:")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split()
    if len(words) > max_words:
        # Keep meaningful keywords instead of hard-chopping mid-sentence
        keywords: list[str] = []
        for w in words:
            w_norm = re.sub(r"^[^\w]+|[^\w]+$", "", w).lower()
            if not w_norm:
                continue
            if w_norm in _QUERY_STOPWORDS and len(words) > max_words:
                continue
            keywords.append(w.strip(",;:?!"))
            if len(keywords) >= max_words:
                break
        cleaned = " ".join(keywords) if keywords else " ".join(words[:max_words])
    cleaned = inject_comparison_year(cleaned, eff_dt, original_prompt=query)
    return cleaned.strip()


def enrich_temporal_query(query: str, dt: DateTimeContext, *, needs_fresh: bool) -> str:
    """Enrich search queries cleanly with target dates without confusing search engines."""
    q = query.lower()
    # Don't duplicate year if the query already contains an explicit 4-digit year
    has_year = bool(re.search(r"\b20\d{2}\b", q))

    if "tomorrow" in q and not has_year:
        return f"{query} {dt.tomorrow_day} {dt.month_name} {dt.year}"
    if "yesterday" in q and not has_year:
        return f"{query} {dt.yesterday_day} {dt.month_name} {dt.year}"
    if ("today" in q or "tonight" in q) and not has_year:
        return f"{query} {dt.month_name} {dt.year}"
    if needs_fresh and not has_year:
        return f"{query} {dt.year}"
    return inject_comparison_year(query, dt)


def analyze_query(query: str, *, timezone_name: str | None = None) -> QueryAnalysis:
    """Analyze recency, temporal intent, and complexity to choose search strategy."""
    dt = get_datetime_context(timezone_name)
    tokens = query.split()
    q = query.lower()
    temporal = is_temporal_query(query)
    needs_fresh, fresh_reason, fresh_conf = detect_recency_need(query, dt)

    triggers: list[ComplexityTrigger] = []
    if needs_fresh:
        triggers.append(ComplexityTrigger(kind="recency", reason=fresh_reason, weight="high"))

    comparative = {
        r"\bvs\b": "vs (comparison)",
        r"\bcompare\b": "compare",
        r"\bdifference\b": "difference",
        r"\bpros\b": "pros",
        r"\bcons\b": "cons",
        r"\bbetter\b": "better",
        r"\bversus\b": "versus",
        r"\balternative\b": "alternative",
    }
    for pat, label in comparative.items():
        if re.search(pat, q):
            triggers.append(ComplexityTrigger(kind="comparative", reason=f"Keyword: '{label}'"))

    interrogatives = {
        r"\bhow\s+(does|do|can|should|would|could)\b": "complex 'how'",
        r"\bwhy\s+(does|do|is|are|should|would|could)\b": "complex 'why'",
        r"\bwhat\s+are\s+the\s+(best|top|differences|pros|cons)\b": "complex 'what are'",
        r"\bexplain\s+(how|why|what)\b": "explain + interrogative",
    }
    for pat, label in interrogatives.items():
        if re.search(pat, q):
            triggers.append(ComplexityTrigger(kind="complex_interrogative", reason=label))

    reasoning_pats = {
        r"\bbest\b.*\bfor\b": "best for",
        r"\btop\s+\d+\b": "top N",
        r"\brecommend\w*\b": "recommend",
        r"\bshould\s+i\b": "should I",
        r"\bwhich\s+(is|are)\s+(better|best)\b": "which is better/best",
        r"\b(guide|tutorial|walkthrough)\b": "guide/tutorial",
        r"\bhow\s+to\b": "how to",
        r"\bsteps?\s+to\b": "steps to",
    }
    for pat, label in reasoning_pats.items():
        if re.search(pat, q):
            triggers.append(ComplexityTrigger(kind="reasoning", reason=label))

    if len(tokens) > 15:
        triggers.append(
            ComplexityTrigger(kind="token_count", reason=f"Query has {len(tokens)} tokens (>15)")
        )

    has_complexity = any(t.kind != "recency" for t in triggers)
    if needs_fresh and has_complexity:
        recommended = "deep"
    elif needs_fresh:
        recommended = "simple"
    elif has_complexity:
        recommended = "deep"
    else:
        recommended = "simple"

    enriched = enrich_temporal_query(query, dt, needs_fresh=needs_fresh)

    return QueryAnalysis(
        original_query=query,
        enriched_query=enriched,
        token_count=len(tokens),
        is_temporal=temporal,
        needs_fresh=needs_fresh,
        fresh_reason=fresh_reason,
        fresh_confidence=fresh_conf,
        triggers=triggers,
        recommended_mode=recommended,
        dt=dt,
    )


def assess_snippet_consistency(
    snippets: list[str],
    query: str,
    *,
    force_fetch: bool = False,
) -> SnippetAssessment:
    """Decide whether full page fetching is required (v2.1.1: always fetch for recency)."""
    if force_fetch:
        return SnippetAssessment(
            needs_full_fetch=True,
            reason="Forced full-fetch (recency/temporal query or always_full_fetch enabled)",
            confidence=1.0,
        )

    valid = [s.strip() for s in snippets if s and len(s.strip()) > 20]
    if not valid:
        return SnippetAssessment(
            needs_full_fetch=True,
            reason="Search snippets missing or too short",
            confidence=0.9,
        )

    if is_temporal_query(query):
        return SnippetAssessment(
            needs_full_fetch=True,
            reason="Temporal query — snippets may be stale",
            confidence=0.85,
        )

    avg_len = sum(len(s) for s in valid) / len(valid)
    if avg_len < 110:
        return SnippetAssessment(
            needs_full_fetch=True,
            reason=f"Short snippets (avg {int(avg_len)} chars < 110)",
            confidence=0.7,
        )

    combined = " ".join(valid).lower()
    contradict = (
        (r"\byes\b.*\bno\b", "yes/no contradiction"),
        (r"\btrue\b.*\bfalse\b", "true/false contradiction"),
        (r"\b(?:is|are)\s+not\b.*\b(?:is|are)\b", "negation flip"),
    )
    for pat, label in contradict:
        if re.search(pat, combined):
            return SnippetAssessment(
                needs_full_fetch=True,
                reason=f"Potential {label} across snippets",
                confidence=0.8,
            )

    uncertain = (
        r"\bmay\b",
        r"\bmight\b",
        r"\bcould\b",
        r"\bpossibly\b",
        r"\ballegedly\b",
        r"\breportedly\b",
        r"\bunconfirmed\b",
    )
    if sum(1 for p in uncertain if re.search(p, combined)) >= 2:
        return SnippetAssessment(
            needs_full_fetch=True,
            reason="High uncertainty language in snippets",
            confidence=0.65,
        )

    terms = {
        t.lower()
        for t in re.findall(r"\b[a-zA-Z]{4,}\b", query)
        if t.lower()
        not in {"what", "when", "where", "which", "how", "does", "that", "this", "with", "from"}
    }
    if terms:
        coverage = sum(1 for t in terms if t in combined) / len(terms)
        if coverage < 0.55:
            return SnippetAssessment(
                needs_full_fetch=True,
                reason=f"Low snippet term coverage ({int(coverage * 100)}%)",
                confidence=0.65,
            )

    return SnippetAssessment(
        needs_full_fetch=False,
        reason="Snippets are detailed and consistent",
        confidence=0.8,
    )


_BROAD_DISCOVERY_RE = re.compile(
    r"\b(what'?s\s+new|latest|news|new|best|top|upcoming|trending|recent|"
    r"compare|versus|vs|list|guide|releases?|highlights?|roundup|announcements?)\b",
    re.IGNORECASE,
)

_QUERY_WRAPPER_RE = re.compile(
    r"\b(what'?s\s+new\s+(?:in|with|for)|what\s+is\s+new\s+(?:in|with|for)|"
    r"tell\s+me\s+about|search\s+for|find\s+me|latest|newest|recent|upcoming|"
    r"best|top\s+\d*|top|new|20\d{2})\b",
    re.IGNORECASE,
)


_QUERY_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "whose",
        "whom",
        "that",
        "this",
        "these",
        "those",
        "with",
        "from",
        "into",
        "onto",
        "about",
        "over",
        "under",
        "between",
        "after",
        "before",
        "during",
        "does",
        "have",
        "has",
        "had",
        "were",
        "been",
        "being",
        "will",
        "would",
        "could",
        "should",
        "their",
        "there",
        "they",
        "them",
        "your",
        "yours",
        "ours",
        "just",
        "more",
        "most",
        "some",
        "many",
        "much",
        "very",
        "also",
        "only",
        "than",
        "then",
        "find",
        "search",
        "tell",
        "give",
        "show",
        "look",
        "need",
        "want",
        "make",
        "latest",
        "recent",
        "best",
        "good",
        "great",
        "angles",
        "everything",
    }
)


def extract_core_query_terms(query: str) -> list[str]:
    """Extract meaningful entity/topic terms (3+ chars or digits) for topical relevance checks."""
    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._+-]{1,}", query.lower())
    terms: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip("._+-")
        if not cleaned or cleaned in _QUERY_STOPWORDS:
            continue
        if len(cleaned) < 3 and not any(ch.isdigit() for ch in cleaned):
            continue
        if cleaned not in terms:
            terms.append(cleaned)
    return terms


def find_missing_query_terms(passages: list[object], *, query: str) -> tuple[float, list[str]]:
    """Compute topical coverage ratio and list of core query terms missing from passages."""
    terms = extract_core_query_terms(query)
    if not terms:
        return 1.0, []
    haystack = " ".join(
        f"{getattr(p, 'title', '')} {getattr(p, 'heading', '')} {getattr(p, 'content', '')}"
        for p in passages
    ).lower()
    missing = [t for t in terms if t not in haystack]
    matched = len(terms) - len(missing)
    return matched / len(terms), missing


def assess_search_sufficiency(
    passages: list[object],
    *,
    query: str,
) -> tuple[bool, str]:
    """Evaluate whether web search results are thin, single-source, OR off-topic and need retry."""
    if not passages:
        return True, "no passages found"

    coverage, missing_terms = find_missing_query_terms(passages, query=query)
    if len(extract_core_query_terms(query)) >= 2 and coverage < 0.50:
        sample = ", ".join(missing_terms[:3])
        return True, f"low topical relevance ({int(coverage * 100)}%, missing: {sample})"

    domains = {str(getattr(p, "domain", "") or "").lower() for p in passages}
    domains.discard("")
    full_count = sum(1 for p in passages if not bool(getattr(p, "is_snippet", False)))
    total_chars = sum(len(str(getattr(p, "content", "") or "").strip()) for p in passages)
    is_broad = bool(_BROAD_DISCOVERY_RE.search(query))

    if len(domains) < 2:
        return True, f"only {len(domains)} domain covered"
    if full_count == 0 and total_chars < 700:
        return True, "snippets only — fetching deeper articles"
    if is_broad and (len(domains) < 3 or full_count < 2 or total_chars < 450):
        return (
            True,
            f"broad query needs wider coverage ({len(domains)} domains, {full_count} full pages)",
        )
    return False, "sufficient relevant multi-source coverage"


def _strip_query_wrappers(query: str) -> str:
    core = _QUERY_WRAPPER_RE.sub(" ", query)
    core = re.sub(
        r"\b(from\s+all\s+angles|in\s+detail|everything\s+about)\b", " ", core, flags=re.I
    )
    core = re.sub(r"[^\w\s\-+#/.]", " ", core)
    core = " ".join(core.split()).strip()
    return core if len(core) >= 2 else " ".join(query.split()).strip()


def decompose_search_queries(
    query: str,
    *,
    dt: DateTimeContext | None = None,
    max_queries: int = 3,
) -> list[str]:
    """Split broad/multi-angle/comparative prompts into distinct focused queries (never 1 sweep)."""
    eff_dt = dt or get_datetime_context()
    cleaned = " ".join(query.split()).strip()
    if not cleaned:
        return []
    lower = cleaned.lower()
    core = _strip_query_wrappers(cleaned)
    year = str(eff_dt.year)
    candidates: list[str] = []

    # 1. Reception / reviews / "all angles" / short "Hows <X>" -> critic, player backlash, & updates
    if re.search(
        r"\b(reception|all\s+angles|critics?\s+vs\.?\s+(?:players?|fans?)|"
        r"how\s+(?:is|are)\s+.{2,40}\s+(?:received|doing|performing))\b"
        r"|^\s*how(?:'?s|\s+is|\s+are)\s+(?!you\b|it\s+going\b|your\b)[a-z0-9]",
        lower,
    ):
        subject = re.sub(
            r"\b(reception|reviews?|reactions?|critics?|players?|fans?|from\s+all\s+angles|"
            r"how'?s|hows|how\s+is|how\s+are|what\s+is|what\s+are|people\s+receiving|"
            r"score\s+discrepancy)\b",
            " ",
            core,
            flags=re.IGNORECASE,
        )
        subject = " ".join(subject.split()).strip() or core
        candidates.extend(
            [
                f"{subject} critic reviews metascore awards {year}",
                f"{subject} user score player backlash complaints {year}",
                f"{subject} sales figures launch performance {year}",
            ]
        )

    # 2. Explicit comparison ("X vs Y", "compare X and Y") -> specs/benchmarks + pros/cons
    elif re.search(r"\b(vs\.?|versus|compare|comparison|difference\s+between)\b", lower):
        candidates.extend(
            [
                f"{core} benchmarks specs comparison {year}",
                f"{core} pros cons user reviews verdict {year}",
            ]
        )

    # 3. Multi-clause conjunction ("X and Y", "X, Y, and Z") on substantive topics
    elif re.search(r",\s+and\s+|\band\b", lower) and len(cleaned.split()) >= 6:
        # Check for "topic ... for A and B" or "A, B, and C"
        split_parts = [
            " ".join(p.split()).strip(" ,;.")
            for p in re.split(r"\s*,\s*and\s+|\s*;\s*|\s+and\s+", cleaned, flags=re.IGNORECASE)
            if p and len(p.strip()) >= 3
        ]
        if len(split_parts) >= 2:
            lead_clean = sanitize_search_query(split_parts[0], dt=eff_dt, max_words=8)
            lead_words = lead_clean.split()
            prefix = " ".join(lead_words[:3]) if len(lead_words) >= 4 else ""
            if lead_clean:
                candidates.append(lead_clean)
            for sub in split_parts[1:max_queries]:
                sub_clean = sanitize_search_query(sub, dt=eff_dt, max_words=7)
                if not sub_clean:
                    continue
                # Carry leading subject prefix into short trailing clauses (e.g. "and battery life")
                if prefix and len(sub_clean.split()) <= 3:
                    candidates.append(
                        sanitize_search_query(f"{prefix} {sub_clean}", dt=eff_dt, max_words=9)
                    )
                else:
                    candidates.append(sub_clean)

    # 4. Broad discovery ("what's new in X", "best/top X") -> highlights + latest schedule/news
    elif _BROAD_DISCOVERY_RE.search(lower) and len(cleaned.split()) >= 3:
        candidates.append(sanitize_search_query(cleaned, dt=eff_dt, max_words=9))
        candidates.append(build_followup_search_query(cleaned, dt=eff_dt))

    if not candidates:
        return [sanitize_search_query(cleaned, dt=eff_dt, max_words=10)]

    deduped: list[str] = []
    seen: set[str] = set()
    for q in candidates:
        q_clean = inject_comparison_year(
            sanitize_search_query(q, dt=eff_dt, max_words=10),
            eff_dt,
            original_prompt=cleaned,
        )
        norm = " ".join(q_clean.lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(q_clean)
        if len(deduped) >= max_queries:
            break
    return deduped or [sanitize_search_query(cleaned, dt=eff_dt, max_words=10)]


def build_followup_search_query(
    original_query: str,
    *,
    dt: DateTimeContext,
) -> str:
    """Formulate a complementary Round 2 search query exploring a different angle."""
    cleaned = " ".join(original_query.split()).strip()
    lower = cleaned.lower()
    core = _strip_query_wrappers(cleaned)

    # Pick a genuinely complementary angle from Round 1 so SearXNG returns NEW domains
    if re.search(
        r"\b(reception|reviews?|reactions?|sentiment|opinions?|hardcore\s+fans?)\b", lower
    ):
        if re.search(r"\b(backlash|complaints?|criticisms?|user\s+score|negative)\b", lower):
            followup = f"{core} critic reviews awards sales performance {dt.year}"
        else:
            followup = f"{core} user score player backlash complaints criticisms {dt.year}"
    elif re.search(r"\b(vs|versus|compare|difference|alternative)\b", lower):
        followup = f"{core} benchmark review comparison {dt.year}"
    elif re.search(r"\b(best|top)\b", lower):
        followup = f"{core} latest releases schedule news {dt.month_name} {dt.year}"
    elif re.search(r"\b(what'?s\s+new|latest|news|new|recent|upcoming|releases?)\b", lower):
        followup = f"{core} new releases lineup announcements {dt.month_name} {dt.year}"
    else:
        followup = f"{core} complete guide details {dt.year}"

    # Guarantee distinct query and concise length (<= 10 tokens)
    tokens = followup.split()[:10]
    candidate = " ".join(tokens).strip()
    if candidate.lower() == lower:
        candidate = f"{core} latest updates overview {dt.year}"
    return candidate


def build_adjusted_search_query(
    original_query: str,
    *,
    dt: DateTimeContext,
    prior_queries: list[str] | None = None,
    attempt: int = 1,
    missing_terms: list[str] | None = None,
) -> str:
    """Build a genuinely DIFFERENT adjusted search query when prior hits were thin/off-topic."""
    prior_norm = {" ".join(q.lower().split()) for q in (prior_queries or []) if q}
    core = _strip_query_wrappers(original_query)
    core_terms = extract_core_query_terms(original_query)
    missing = [t for t in (missing_terms or []) if t]

    candidates: list[str] = []
    if attempt == 1:
        if missing:
            # Anchor directly on core entity + the exact terms that were missing!
            anchor = " ".join(core_terms[:4] + [t for t in missing[:3] if t not in core_terms[:4]])
            has_yr = bool(re.search(r"\b20\d{2}\b", anchor))
            candidates.append(anchor if has_yr else f"{anchor} {dt.year}")
        candidates.append(build_followup_search_query(original_query, dt=dt))
        candidates.append(f"{core} detailed analysis breakdown {dt.year}")
    else:
        # Attempt 2+: strip verbosity down to crisp entity keywords + discussion/official angles
        tight = " ".join((core_terms[:5] + missing[:2])[:6]) or core
        has_yr = bool(re.search(r"\b20\d{2}\b", tight))
        yr_sfx = "" if has_yr else f" {dt.year}"
        candidates.append(f"{tight} review discussion reddit{yr_sfx}")
        candidates.append(f"{tight} official facts summary{yr_sfx}")
        candidates.append(f"{core} latest updates {dt.month_name} {dt.year}")

    for cand in candidates:
        compact = " ".join(cand.split()[:10]).strip()
        norm = compact.lower()
        if compact and norm not in prior_norm:
            return compact

    fallback = f"{core} {dt.month_name} {dt.year} overview"
    return " ".join(fallback.split()[:10]).strip()
