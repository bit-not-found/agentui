"""Async Ollama HTTP/NDJSON client backed by httpx."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from core.llm.adapter import build_unload_payload

logger = logging.getLogger(__name__)


class OllamaError(Exception):
    """Error returned by Ollama or caused by Ollama connectivity failures."""

    def __init__(self, message: str, *, status_code: int = 502, code: str = "ollama_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class OllamaClient:
    """Thin async client for Ollama's native REST and NDJSON streaming API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            trust_env=False,
            timeout=httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0),
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @staticmethod
    def _extract_error_message(response: httpx.Response, body: bytes) -> str:
        try:
            parsed = json.loads(body.decode("utf-8", errors="replace"))
            if isinstance(parsed, dict) and parsed.get("error"):
                return str(parsed["error"])
        except json.JSONDecodeError:
            pass
        text = body.decode("utf-8", errors="replace").strip()
        return text or f"Ollama HTTP {response.status_code}"

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        try:
            response = await self._client.request(
                method,
                path,
                json=json_body,
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self._base_url}: {exc}",
                status_code=503,
                code="ollama_unreachable",
            ) from exc

        if response.status_code >= 400:
            msg = self._extract_error_message(response, response.content)
            raise OllamaError(msg, status_code=response.status_code, code="ollama_http_error")

        if not response.content:
            return {}
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise OllamaError(
                f"Invalid JSON returned by Ollama {path}",
                status_code=502,
                code="ollama_invalid_json",
            ) from exc
        if isinstance(data, dict) and data.get("error"):
            raise OllamaError(str(data["error"]), status_code=400, code="ollama_error")
        return data

    async def version(self) -> str:
        data = await self._request_json("GET", "/api/version", timeout=5.0)
        return str(data.get("version", "unknown"))

    async def tags(self) -> list[dict[str, Any]]:
        data = await self._request_json("GET", "/api/tags", timeout=10.0)
        models = data.get("models")
        return models if isinstance(models, list) else []

    async def show(self, model: str) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            "/api/show",
            json_body={"model": model},
            timeout=10.0,
        )

    async def ps(self) -> list[dict[str, Any]]:
        data = await self._request_json("GET", "/api/ps", timeout=10.0)
        models = data.get("models")
        return models if isinstance(models, list) else []

    async def delete(self, model: str) -> None:
        await self._request_json(
            "DELETE",
            "/api/delete",
            json_body={"model": model},
            timeout=30.0,
        )

    async def unload(self, model: str) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            "/api/chat",
            json_body=build_unload_payload(model),
            timeout=30.0,
        )

    async def embed(
        self,
        model: str,
        inputs: list[str],
        *,
        keep_alive: str | int = "5m",
        timeout: float = 20.0,
    ) -> list[list[float]]:
        """Generate dense semantic embeddings via Ollama `/api/embed`."""
        if not inputs:
            return []
        data = await self._request_json(
            "POST",
            "/api/embed",
            json_body={
                "model": model,
                "input": inputs,
                "truncate": True,
                "keep_alive": keep_alive,
            },
            timeout=timeout,
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise OllamaError(
                "Ollama /api/embed returned invalid embeddings payload",
                status_code=502,
                code="ollama_invalid_embed",
            )
        return [[float(x) for x in vec] for vec in embeddings if isinstance(vec, list)]

    async def pull_stream(
        self,
        name: str,
        *,
        insecure: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        payload = {"model": name, "stream": True, "insecure": insecure}
        try:
            async with self._client.stream("POST", "/api/pull", json=payload) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    msg = self._extract_error_message(response, body)
                    raise OllamaError(
                        msg,
                        status_code=response.status_code,
                        code="ollama_pull_error",
                    )
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    chunk = json.loads(stripped)
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise OllamaError(
                            str(chunk["error"]),
                            status_code=400,
                            code="ollama_pull_error",
                        )
                    yield chunk
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Ollama pull stream failed: {exc}",
                status_code=503,
                code="ollama_stream_error",
            ) from exc

    async def chat_stream(
        self,
        payload: dict[str, Any],
        *,
        on_response_open: Callable[[httpx.Response], None] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream NDJSON chunks from Ollama `/api/chat`.

        `on_response_open` receives the live `httpx.Response` so a caller can
        immediately close the upstream socket on cancellation.
        """
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                if on_response_open is not None:
                    on_response_open(response)
                if response.status_code >= 400:
                    body = await response.aread()
                    msg = self._extract_error_message(response, body)
                    raise OllamaError(
                        msg,
                        status_code=response.status_code,
                        code="ollama_chat_error",
                    )
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        chunk = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise OllamaError(
                            "Invalid NDJSON chunk received from Ollama",
                            status_code=502,
                            code="ollama_invalid_chunk",
                        ) from exc
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise OllamaError(
                            str(chunk["error"]),
                            status_code=400,
                            code="ollama_chat_error",
                        )
                    yield chunk
        except httpx.StreamClosed:
            logger.debug("Upstream Ollama chat stream closed")
            return
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Ollama chat stream failed: {exc}",
                status_code=503,
                code="ollama_stream_error",
            ) from exc
