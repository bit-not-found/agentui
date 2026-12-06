"""Model management service: lists models, capabilities, loaded state, pull/unload/delete."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from core.llm.adapter import ModelCapabilities, parse_capabilities
from core.llm.ollama import OllamaClient, OllamaError
from core.schemas import ModelInfo, RunningModelInfo

logger = logging.getLogger(__name__)


class ModelManager:
    """High-level wrapper over Ollama model APIs with capability caching."""

    def __init__(self, ollama: OllamaClient) -> None:
        self._ollama = ollama
        self._caps_cache: dict[str, ModelCapabilities] = {}

    def invalidate_cache(self, model: str | None = None) -> None:
        if model is None:
            self._caps_cache.clear()
        else:
            self._caps_cache.pop(model, None)

    async def get_capabilities(
        self,
        model: str,
        *,
        tags_entry: dict[str, Any] | None = None,
    ) -> ModelCapabilities:
        """Resolve and cache capabilities for a model via `/api/show`."""
        cached = self._caps_cache.get(model)
        if cached is not None:
            return cached

        show_payload: dict[str, Any] | None = None
        try:
            show_payload = await self._ollama.show(model)
        except OllamaError as exc:
            logger.warning(
                "Could not inspect capabilities for model=%s (%s)",
                model,
                exc.code,
            )

        caps = parse_capabilities(show_payload=show_payload, tags_entry=tags_entry)
        if show_payload is not None or tags_entry is not None:
            self._caps_cache[model] = caps
        return caps

    async def list_running(self) -> list[RunningModelInfo]:
        raw_ps = await self._ollama.ps()
        return [self._to_running_info(item) for item in raw_ps]

    async def list_models(self) -> list[ModelInfo]:
        tags_raw, ps_raw = await asyncio.gather(
            self._ollama.tags(),
            self._ollama.ps(),
        )
        running_by_name: dict[str, RunningModelInfo] = {}
        for item in ps_raw:
            info = self._to_running_info(item)
            running_by_name[info.name] = info
            running_by_name[info.model] = info

        models: list[ModelInfo] = []
        for entry in tags_raw:
            name = str(entry.get("name") or entry.get("model") or "")
            model_id = str(entry.get("model") or name)
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}

            # Ollama 0.40+ includes capabilities on /api/tags; fall back to /api/show if absent.
            if "capabilities" in entry:
                caps = parse_capabilities(show_payload=None, tags_entry=entry)
                self._caps_cache.setdefault(name, caps)
            else:
                caps = await self.get_capabilities(name, tags_entry=entry)

            running = running_by_name.get(name) or running_by_name.get(model_id)
            models.append(
                ModelInfo(
                    name=name,
                    model=model_id,
                    size=int(entry.get("size") or 0),
                    digest=str(entry.get("digest") or ""),
                    modified_at=entry.get("modified_at"),
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                    quantization_level=details.get("quantization_level"),
                    context_length=caps.context_length,
                    capabilities=caps.capabilities,
                    supports_thinking=caps.supports_thinking,
                    supports_tools=caps.supports_tools,
                    loaded=running is not None,
                    running=running,
                )
            )
        return models

    async def pull_model(
        self,
        name: str,
        *,
        insecure: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        try:
            async for chunk in self._ollama.pull_stream(name, insecure=insecure):
                yield chunk
        finally:
            self.invalidate_cache(name)

    async def delete_model(self, name: str) -> None:
        await self._ollama.delete(name)
        self.invalidate_cache(name)

    async def unload_model(self, name: str) -> dict[str, Any]:
        return await self._ollama.unload(name)

    @staticmethod
    def _to_running_info(item: dict[str, Any]) -> RunningModelInfo:
        name = str(item.get("name") or item.get("model") or "")
        return RunningModelInfo(
            name=name,
            model=str(item.get("model") or name),
            size=int(item.get("size") or 0),
            size_vram=int(item.get("size_vram") or 0),
            digest=str(item.get("digest") or ""),
            context_length=item.get("context_length"),
            expires_at=item.get("expires_at"),
            runner=item.get("runner"),
        )
