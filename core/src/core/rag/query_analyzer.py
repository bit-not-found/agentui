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
            r"\b(stock|share|crypto|bitcoin|rand|usd|exchange)\s*(price|rate|market)?\b",
            "live price",
            0.65,
        ),
        (r"\b(today|tomorrow|tonight|yesterday)\b", "relative date", 0.75),
        (r"\b(score|standings|match|game)\b", "sports/live score", 0.55),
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
        r"\bscore\b",
        r"\bwhat\s+(day|date|time)\b",
    )
    q = query.lower()
    return any(re.search(p, q) for p in patterns)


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
    return query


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
