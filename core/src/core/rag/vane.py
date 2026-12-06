"""Optional Vane (Perplexica) deep-search client with exponential backoff retry."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

VANE_SOURCE_MAP: dict[str, str] = {
    "web": "web",
    "academia": "academic",
    "academic": "academic",
    "social": "discussions",
    "discussions": "discussions",
}

OPTIMIZATION_MAP: dict[str, str] = {
    "quick": "speed",
    "speed": "speed",
    "balanced": "balanced",
    "quality": "quality",
}


@dataclass(frozen=True)
class VaneSource:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class VaneSearchResult:
    ok: bool
    message: str
    sources: list[VaneSource] = field(default_factory=list)
    error: str | None = None


class VaneClient:
    """Async client for a self-hosted Vane / Perplexica deep search backend."""

    def __init__(
        self,
        *,
        base_url: str,
        chat_provider_id: str,
        chat_model_key: str,
        embedding_provider_id: str,
        embedding_model_key: str,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        system_instructions: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._chat_provider_id = chat_provider_id
        self._chat_model_key = chat_model_key
        self._embedding_provider_id = embedding_provider_id
        self._embedding_model_key = embedding_model_key
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._system_instructions = system_instructions
        self._http_client = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self._base_url and self._chat_provider_id and self._embedding_provider_id)

    async def search(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        depth: str = "balanced",
    ) -> VaneSearchResult:
        if not self.is_configured:
            return VaneSearchResult(
                ok=False,
                message="",
                error="Vane provider IDs are not configured",
            )

        mapped_sources: list[str] = []
        for s in sources or ["web"]:
            mapped = VANE_SOURCE_MAP.get(s.strip().lower())
            if mapped and mapped not in mapped_sources:
                mapped_sources.append(mapped)
        if not mapped_sources:
            mapped_sources = ["web"]

        payload: dict[str, Any] = {
            "query": query,
            "sources": mapped_sources,
            "optimizationMode": OPTIMIZATION_MAP.get(depth.lower(), "balanced"),
            "stream": False,
            "chatModel": {
                "providerId": self._chat_provider_id,
                "key": self._chat_model_key,
            },
            "embeddingModel": {
                "providerId": self._embedding_provider_id,
                "key": self._embedding_model_key,
            },
        }
        if self._system_instructions:
            payload["systemInstructions"] = self._system_instructions

        is_local = urlparse(self._base_url).hostname in {"127.0.0.1", "localhost", "::1"}
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            trust_env=not is_local,
            timeout=httpx.Timeout(self._timeout),
        )
        try:
            last_error = "unknown error"
            for attempt in range(self._max_retries + 1):
                try:
                    resp = await client.post(
                        f"{self._base_url}/api/search",
                        json=payload,
                        headers={"Content-Type": "application/json"},
                    )
                    if 400 <= resp.status_code < 500:
                        return VaneSearchResult(
                            ok=False,
                            message="",
                            error=f"Vane HTTP {resp.status_code}",
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    sources_out: list[VaneSource] = []
                    for item in data.get("sources", []):
                        if not isinstance(item, dict):
                            continue
                        meta = item.get("metadata") or {}
                        url = str(meta.get("url") or "").strip()
                        title = str(meta.get("title") or url or "Untitled").strip()
                        snippet = str(item.get("content") or "")[:500].strip()
                        if url:
                            sources_out.append(VaneSource(title=title, url=url, snippet=snippet))
                    return VaneSearchResult(
                        ok=True,
                        message=str(data.get("message") or "").strip(),
                        sources=sources_out,
                    )
                except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < self._max_retries:
                        await asyncio.sleep(2**attempt)
            return VaneSearchResult(ok=False, message="", error=last_error)
        finally:
            if owns_client:
                await client.aclose()
