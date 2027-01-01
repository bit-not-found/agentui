"""Ollama-style resident ASR manager: FIFO job queue, RAM keep-alive, warmup, and SSE pull."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio

from core.asr.audio import ffmpeg_is_available, normalize_audio_to_wav
from core.asr.backends import (
    default_backends,
    detect_best_device,
    detect_cpu_threads,
    is_repo_cached_locally,
    pull_model_files,
    resolve_hf_token,
)
from core.asr.base import (
    ASRBackend,
    ASRBackendType,
    ASRError,
    ASRModelSpec,
    ASRModelStatus,
    ASRRuntimeStatusResponse,
    ASRStateResponse,
    CreateASRModelRequest,
    RunningASRModelInfo,
    TranscribeResult,
    UpdateASRConfigRequest,
)
from core.asr.catalog import WHISPER_COMMON_LANGUAGES, default_builtin_models

logger = logging.getLogger(__name__)


def _slugify_model_id(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.strip().lower()).strip("-._")
    if not slug or not slug[0].isalnum():
        slug = f"asr-{slug or 'custom'}"
    return slug[:80]


@dataclass
class _LoadedEntry:
    spec: ASRModelSpec
    backend: ASRBackend
    handle: Any
    device: str
    compute_type: str
    loaded_at: float
    last_used_at: float
    jobs_completed: int = 0
    total_processing_ms: float = 0.0
    total_audio_seconds: float = 0.0


@dataclass
class _ASRJob:
    kind: str  # "transcribe" | "load" | "unload"
    enqueued_at: float
    future: asyncio.Future[Any]
    fn: Callable[[], Any]
    model_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ASRService:
    """Resident-in-memory local ASR service with FIFO job queue and Ollama-style pull/ps."""

    def __init__(
        self,
        *,
        default_model_id: str = "cohere-transcribe-2-nano",
        device: str = "auto",
        cpu_threads: int = 0,
        cpu_int8: bool = False,
        preload_on_startup: bool = True,
        keep_alive_seconds: int = 0,
        require_local_cache: bool | None = None,
        max_audio_mb: int = 25,
        max_duration_seconds: int = 300,
        max_loaded_models: int = 1,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        models_path: Path | None = None,
        state_path: Path | None = None,
        backends: dict[ASRBackendType, ASRBackend] | None = None,
        builtin_models: list[ASRModelSpec] | None = None,
    ) -> None:
        self._device_pref = device
        self._cpu_threads = detect_cpu_threads(cpu_threads)
        self._cpu_int8 = cpu_int8
        self._preload_on_startup = preload_on_startup
        self._keep_alive_seconds = max(0, keep_alive_seconds)
        # Default to strict local-first caching for real backends (so /transcribe never
        # silently stalls downloading gigabytes), while injected test backends skip disk checks.
        self._require_local_cache = (
            (backends is None) if require_local_cache is None else require_local_cache
        )
        self._max_audio_mb = max_audio_mb
        self._max_duration_seconds = max_duration_seconds
        self._max_loaded_models = max(1, max_loaded_models)
        self._cache_dir = cache_dir
        self._hf_token = hf_token
        self._models_path = models_path
        self._state_path = state_path

        self._backends: dict[ASRBackendType, ASRBackend] = (
            dict(backends) if backends is not None else default_backends()
        )
        self._builtin_ids: set[str] = set()
        self._models: dict[str, ASRModelSpec] = {}
        for spec in builtin_models or default_builtin_models():
            self._models[spec.id] = spec
            self._builtin_ids.add(spec.id)

        self._load_custom_models_from_disk()

        self._active_model_id: str = (
            default_model_id if default_model_id in self._models else next(iter(self._models))
        )
        self._language_by_model: dict[str, str] = {}
        self._transcript_mode_by_model: dict[str, str] = {}
        self._load_state_from_disk()

        # LRU cache of resident models in RAM/VRAM: model_id -> _LoadedEntry
        self._loaded: OrderedDict[str, _LoadedEntry] = OrderedDict()

        # Dedicated FIFO worker queue & background tasks
        self._job_queue: asyncio.Queue[_ASRJob | None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._warmup_task: asyncio.Task[None] | None = None
        self._warming_model_id: str | None = None
        self._active_downloads: set[str] = set()
        self._in_flight_jobs: int = 0

    def register_backend(self, backend: ASRBackend) -> None:
        """Register or replace a pluggable ASR backend implementation."""
        self._backends[backend.backend_type] = backend

    # ------------------------------------------------------------------
    # Lifecycle: Worker Queue, Background Warmup, Keep-Alive Reaper
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the dedicated FIFO ASR worker queue and optionally warm the default model."""
        if self._worker_task is None or self._worker_task.done():
            self._job_queue = asyncio.Queue()
            self._worker_task = asyncio.create_task(self._worker_loop(), name="asr-worker")

        if self._keep_alive_seconds > 0 and (self._reaper_task is None or self._reaper_task.done()):
            self._reaper_task = asyncio.create_task(self._keep_alive_loop(), name="asr-reaper")

        if self._preload_on_startup:
            self._schedule_startup_warmup()

    def _schedule_startup_warmup(self) -> None:
        """Warm the active downloaded model into RAM in the background without blocking boot."""
        target = self._pick_startup_warmup_model()
        if target is None:
            return
        self.schedule_warmup(target.id)

    def _pick_startup_warmup_model(self) -> ASRModelSpec | None:
        active = self._models.get(self._active_model_id)
        if active is not None and self._can_warmup_locally(active):
            return active
        # Fallback: if active model isn't downloaded yet, warm the first recommended cached model
        for spec in self._models.values():
            if spec.recommended and self._can_warmup_locally(spec):
                return spec
        return None

    def _can_warmup_locally(self, spec: ASRModelSpec) -> bool:
        if spec.backend == "openai_compatible":
            return False
        backend = self._backends.get(spec.backend)
        if backend is None:
            return False
        ok, _err, _hint = backend.check_runtime()
        if not ok:
            return False
        return not (
            self._require_local_cache
            and not is_repo_cached_locally(spec.repo_id, cache_dir=self._cache_dir)
        )

    async def unload_if_idle(self, *, min_idle_seconds: float = 30.0) -> list[str]:
        """Cooperatively free resident ASR RAM if idle and no transcription jobs are queued."""
        if not self._loaded or self._queue_depth() > 0 or self._active_downloads:
            return []
        now = time.time()
        idle_ids = [
            mid
            for mid, entry in list(self._loaded.items())
            if (now - entry.last_used_at) >= min_idle_seconds
        ]
        freed: list[str] = []
        for mid in idle_ids:
            freed.extend(await self.unload_model(mid))
        return freed

    def schedule_warmup(self, model_id: str) -> None:
        """Schedule a non-blocking background warmup of `model_id` into RAM."""
        spec = self._models.get(model_id)
        if spec is None or model_id in self._loaded or not self._can_warmup_locally(spec):
            return
        if self._warmup_task is not None and not self._warmup_task.done():
            return

        self._warming_model_id = model_id

        async def _run() -> None:
            try:
                t0 = time.perf_counter()
                await self.load_model(model_id, allow_download=False)
                logger.info(
                    "Resident ASR model warm in RAM model=%s elapsed_ms=%.0f",
                    model_id,
                    (time.perf_counter() - t0) * 1000.0,
                )
            except Exception as exc:
                logger.warning("Background ASR warmup skipped model=%s: %s", model_id, exc)
            finally:
                if self._warming_model_id == model_id:
                    self._warming_model_id = None

        try:
            self._warmup_task = asyncio.create_task(_run(), name=f"asr-warmup-{model_id}")
        except RuntimeError:
            self._warming_model_id = None

    async def _worker_loop(self) -> None:
        assert self._job_queue is not None
        while True:
            job = await self._job_queue.get()
            if job is None:
                self._job_queue.task_done()
                break
            self._in_flight_jobs += 1
            try:
                wait_ms = (time.perf_counter() - job.enqueued_at) * 1000.0
                job.meta["queue_wait_ms"] = round(wait_ms, 1)
                result = await anyio.to_thread.run_sync(job.fn)
                if not job.future.done():
                    job.future.set_result(result)
            except BaseException as exc:
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._in_flight_jobs = max(0, self._in_flight_jobs - 1)
                self._job_queue.task_done()

    async def _keep_alive_loop(self) -> None:
        while True:
            await asyncio.sleep(min(30, max(5, self._keep_alive_seconds // 4 or 5)))
            if self._keep_alive_seconds <= 0 or not self._loaded:
                continue
            now = time.time()
            stale_ids = [
                mid
                for mid, entry in list(self._loaded.items())
                if (now - entry.last_used_at) >= self._keep_alive_seconds
            ]
            for mid in stale_ids:
                with contextlib.suppress(Exception):
                    await self.unload_model(mid)

    async def _submit_job(
        self,
        kind: str,
        fn: Callable[[], Any],
        *,
        model_id: str | None = None,
    ) -> tuple[Any, float]:
        if self._worker_task is None or self._worker_task.done():
            self._job_queue = asyncio.Queue()
            self._worker_task = asyncio.create_task(self._worker_loop(), name="asr-worker")
        assert self._job_queue is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        job = _ASRJob(
            kind=kind,
            enqueued_at=time.perf_counter(),
            future=fut,
            fn=fn,
            model_id=model_id,
        )
        await self._job_queue.put(job)
        result = await fut
        return result, float(job.meta.get("queue_wait_ms", 0.0))

    # ------------------------------------------------------------------
    # Disk Persistence (Custom Models & Preferences)
    # ------------------------------------------------------------------

    def _load_custom_models_from_disk(self) -> None:
        if self._models_path is None or not self._models_path.exists():
            return
        try:
            raw = json.loads(self._models_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                entry["custom"] = True
                spec = ASRModelSpec.model_validate(entry)
                if spec.id not in self._builtin_ids:
                    self._models[spec.id] = spec
        except Exception as exc:
            logger.warning("Failed to load custom ASR models from %s: %s", self._models_path, exc)

    def _save_custom_models_to_disk(self) -> None:
        if self._models_path is None:
            return
        custom_specs = [
            spec.model_dump(mode="json")
            for spec in self._models.values()
            if spec.custom and spec.id not in self._builtin_ids
        ]
        self._models_path.parent.mkdir(parents=True, exist_ok=True)
        self._models_path.write_text(json.dumps(custom_specs, indent=2) + "\n", encoding="utf-8")

    def _load_state_from_disk(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            saved_active = raw.get("active_model_id")
            if isinstance(saved_active, str) and saved_active in self._models:
                self._active_model_id = saved_active
            langs = raw.get("language_by_model")
            if isinstance(langs, dict):
                self._language_by_model = {
                    str(k): str(v) for k, v in langs.items() if isinstance(v, str)
                }
            modes = raw.get("transcript_mode_by_model")
            if isinstance(modes, dict):
                self._transcript_mode_by_model = {
                    str(k): str(v) for k, v in modes.items() if v in {"clean", "verbatim"}
                }
        except Exception as exc:
            logger.warning("Failed to load ASR state from %s: %s", self._state_path, exc)

    def _save_state_to_disk(self) -> None:
        if self._state_path is None:
            return
        payload = {
            "active_model_id": self._active_model_id,
            "language_by_model": self._language_by_model,
            "transcript_mode_by_model": self._transcript_mode_by_model,
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Catalog Inspection & Configuration
    # ------------------------------------------------------------------

    def _get_spec(self, model_id: str) -> ASRModelSpec:
        spec = self._models.get(model_id)
        if spec is None:
            # Also allow matching by repo_id (handy for /v1/audio/transcriptions clients!)
            for candidate in self._models.values():
                if candidate.repo_id == model_id:
                    return candidate
            raise ASRError(
                f"Unknown ASR model '{model_id}'.",
                code="asr_model_not_found",
                status_code=404,
            )
        return spec

    def _get_backend(self, spec: ASRModelSpec) -> ASRBackend:
        backend = self._backends.get(spec.backend)
        if backend is None:
            raise ASRError(
                f"ASR backend '{spec.backend}' is not registered.",
                code="asr_backend_missing",
                status_code=500,
            )
        return backend

    def _is_model_cached(self, spec: ASRModelSpec) -> bool:
        if spec.backend == "openai_compatible":
            return True
        if not self._require_local_cache:
            return True
        return is_repo_cached_locally(spec.repo_id, cache_dir=self._cache_dir)

    def _status_for(self, spec: ASRModelSpec) -> ASRModelStatus:
        backend = self._backends.get(spec.backend)
        if backend is None:
            runtime_ok, runtime_err, install_hint = (
                False,
                f"Backend '{spec.backend}' is not registered.",
                None,
            )
        else:
            runtime_ok, runtime_err, install_hint = backend.check_runtime()
            if spec.backend == "openai_compatible" and not spec.endpoint_url:
                runtime_ok = False
                runtime_err = "endpoint_url is not configured"

        cached = (
            False
            if spec.backend == "openai_compatible"
            else is_repo_cached_locally(spec.repo_id, cache_dir=self._cache_dir)
        )
        selected_lang = self._language_by_model.get(spec.id, spec.default_language)
        selected_mode = (
            self._transcript_mode_by_model.get(spec.id, spec.default_transcript_mode)
            if spec.supports_transcript_mode
            else None
        )

        return ASRModelStatus(
            **spec.model_dump(),
            active=(spec.id == self._active_model_id),
            loaded=(spec.id in self._loaded),
            cached_locally=cached,
            pulling=(spec.id in self._active_downloads),
            runtime_available=runtime_ok,
            runtime_error=runtime_err,
            install_hint=install_hint,
            selected_language=selected_lang,
            selected_transcript_mode=selected_mode,
        )

    def _queue_depth(self) -> int:
        qsize = self._job_queue.qsize() if self._job_queue is not None else 0
        return qsize + self._in_flight_jobs

    def get_state(self) -> ASRStateResponse:
        """Return active ASR model, runtime readiness, queue state, and full model catalog."""
        return ASRStateResponse(
            active_model_id=self._active_model_id,
            device=detect_best_device(self._device_pref),
            cpu_threads=self._cpu_threads,
            ffmpeg_available=ffmpeg_is_available(),
            hf_authenticated=resolve_hf_token(self._hf_token) is not None,
            warming_up=self._warming_model_id is not None,
            warming_model_id=self._warming_model_id,
            queue_depth=self._queue_depth(),
            loaded_model_ids=list(self._loaded.keys()),
            models=[self._status_for(spec) for spec in self._models.values()],
        )

    def get_ps(self) -> ASRRuntimeStatusResponse:
        """Return Ollama-style live resident model & queue metrics."""
        now = time.time()
        running: list[RunningASRModelInfo] = []
        for entry in self._loaded.values():
            avg_ms = (
                round(entry.total_processing_ms / entry.jobs_completed, 1)
                if entry.jobs_completed > 0
                else None
            )
            avg_rtf = (
                round((entry.total_processing_ms / 1000.0) / entry.total_audio_seconds, 3)
                if entry.total_audio_seconds > 0
                else None
            )
            running.append(
                RunningASRModelInfo(
                    model_id=entry.spec.id,
                    name=entry.spec.name,
                    repo_id=entry.spec.repo_id,
                    backend=entry.spec.backend,
                    device=entry.device,
                    compute_type=entry.compute_type,
                    loaded_at=int(entry.loaded_at),
                    last_used_at=int(entry.last_used_at),
                    idle_seconds=round(max(0.0, now - entry.last_used_at), 1),
                    keep_alive_seconds=self._keep_alive_seconds,
                    jobs_completed=entry.jobs_completed,
                    avg_processing_ms=avg_ms,
                    avg_rtf=avg_rtf,
                )
            )
        return ASRRuntimeStatusResponse(
            device=detect_best_device(self._device_pref),
            cpu_threads=self._cpu_threads,
            queue_depth=self._queue_depth(),
            warming_up=self._warming_model_id is not None,
            warming_model_id=self._warming_model_id,
            active_downloads=sorted(self._active_downloads),
            models=running,
        )

    def update_config(self, body: UpdateASRConfigRequest) -> ASRStateResponse:
        """Update and persist the active ASR model, language, or transcript mode."""
        target_id = body.active_model_id or self._active_model_id
        spec = self._get_spec(target_id)
        switched = body.active_model_id is not None and spec.id != self._active_model_id
        if body.active_model_id is not None:
            self._active_model_id = spec.id
        if body.language is not None:
            clean_lang = body.language.strip()
            if clean_lang:
                self._language_by_model[spec.id] = clean_lang
            else:
                self._language_by_model.pop(spec.id, None)
        if body.transcript_mode is not None:
            if not spec.supports_transcript_mode:
                raise ASRError(
                    f"Model '{spec.id}' does not support transcript_mode.",
                    code="asr_unsupported_option",
                    status_code=400,
                )
            self._transcript_mode_by_model[spec.id] = body.transcript_mode
        self._save_state_to_disk()
        logger.info(
            "Updated ASR config active_model=%s language=%s mode=%s",
            self._active_model_id,
            self._language_by_model.get(self._active_model_id),
            self._transcript_mode_by_model.get(self._active_model_id),
        )
        # Pre-warm newly selected cached model into RAM asynchronously so it's hot before Mic click
        if switched and self._preload_on_startup:
            self.schedule_warmup(spec.id)
        return self.get_state()

    def register_custom_model(self, body: CreateASRModelRequest) -> ASRModelStatus:
        """Register and persist a custom modular ASR model."""
        model_id = _slugify_model_id(body.id or body.name)
        if model_id in self._builtin_ids:
            raise ASRError(
                f"Cannot overwrite built-in ASR model '{model_id}'. Choose another ID.",
                code="asr_model_conflict",
                status_code=409,
            )
        if body.backend == "openai_compatible" and not body.endpoint_url:
            raise ASRError(
                "Custom openai_compatible ASR models require 'endpoint_url'.",
                code="asr_config_invalid",
                status_code=400,
            )
        languages = list(body.languages) if body.languages else list(WHISPER_COMMON_LANGUAGES)
        homepage = body.homepage_url
        if not homepage and "/" in body.repo_id and body.backend != "openai_compatible":
            homepage = f"https://huggingface.co/{body.repo_id}"
        spec = ASRModelSpec(
            id=model_id,
            name=body.name.strip(),
            repo_id=body.repo_id.strip(),
            backend=body.backend,
            use_case=body.use_case.strip(),
            description=body.description.strip(),
            size_label=body.size_label.strip(),
            homepage_url=homepage,
            supports_auto_language=body.supports_auto_language,
            default_language=body.default_language,
            languages=languages,
            supports_transcript_mode=body.supports_transcript_mode,
            default_transcript_mode=body.default_transcript_mode,
            endpoint_url=body.endpoint_url.strip() if body.endpoint_url else None,
            api_key_env=body.api_key_env.strip() if body.api_key_env else None,
            compute_type=body.compute_type.strip() if body.compute_type else None,
            custom=True,
            recommended=False,
        )
        self._models[spec.id] = spec
        self._save_custom_models_to_disk()
        logger.info("Registered custom ASR model id=%s backend=%s", spec.id, spec.backend)
        return self._status_for(spec)

    async def delete_custom_model(self, model_id: str) -> None:
        """Delete a user-registered custom ASR model and unload it if loaded."""
        spec = self._get_spec(model_id)
        if not spec.custom or model_id in self._builtin_ids:
            raise ASRError(
                f"Built-in ASR model '{model_id}' cannot be deleted.",
                code="asr_builtin_protected",
                status_code=400,
            )
        await self.unload_model(model_id)
        self._models.pop(model_id, None)
        self._language_by_model.pop(model_id, None)
        self._transcript_mode_by_model.pop(model_id, None)
        if self._active_model_id == model_id:
            self._active_model_id = next(iter(self._models))
            self._save_state_to_disk()
        self._save_custom_models_to_disk()
        logger.info("Deleted custom ASR model id=%s", model_id)

    # ------------------------------------------------------------------
    # Ollama-Style Non-Blocking Model Pull (SSE Progress Stream)
    # ------------------------------------------------------------------

    async def pull_model_stream(
        self,
        model_id: str,
        *,
        auto_load: bool = True,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Download a model locally outside the inference queue and yield SSE progress tuples."""
        spec = self._get_spec(model_id)
        if spec.id in self._active_downloads:
            raise ASRError(
                f"{spec.name} is already downloading.",
                code="asr_pull_in_progress",
                status_code=409,
            )

        self._active_downloads.add(spec.id)
        loop = asyncio.get_running_loop()
        progress_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def _on_progress(payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(progress_queue.put_nowait, ("pull.progress", payload))

        async def _download_runner() -> None:
            try:
                await anyio.to_thread.run_sync(
                    lambda: pull_model_files(
                        spec,
                        cache_dir=self._cache_dir,
                        hf_token=self._hf_token,
                        on_progress=_on_progress,
                    )
                )
                if auto_load and spec.id == self._active_model_id:
                    loop.call_soon_threadsafe(
                        progress_queue.put_nowait,
                        (
                            "pull.progress",
                            {
                                "model_id": spec.id,
                                "status": f"Warming {spec.name} into RAM…",
                                "percent": 100.0,
                            },
                        ),
                    )
                    with contextlib.suppress(Exception):
                        await self.load_model(spec.id, allow_download=False)
                loop.call_soon_threadsafe(
                    progress_queue.put_nowait,
                    ("pull.done", {"model_id": spec.id, "status": "success"}),
                )
            except ASRError as exc:
                err_payload: dict[str, Any] = {
                    "model_id": spec.id,
                    "code": exc.code,
                    "message": exc.message,
                }
                if exc.install_hint:
                    err_payload["install_hint"] = exc.install_hint
                loop.call_soon_threadsafe(progress_queue.put_nowait, ("error", err_payload))
            except Exception as exc:
                loop.call_soon_threadsafe(
                    progress_queue.put_nowait,
                    {
                        "model_id": spec.id,
                        "code": "asr_download_failed",
                        "message": str(exc),
                    }
                    if False
                    else (
                        "error",
                        {
                            "model_id": spec.id,
                            "code": "asr_download_failed",
                            "message": str(exc),
                        },
                    ),
                )
            finally:
                self._active_downloads.discard(spec.id)
                loop.call_soon_threadsafe(progress_queue.put_nowait, None)

        task = asyncio.create_task(_download_runner(), name=f"asr-pull-{spec.id}")
        try:
            while True:
                item = await progress_queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                # Let background download finish cleanly or clear state on cancellation
                with contextlib.suppress(Exception):
                    await task

    # ------------------------------------------------------------------
    # Resident RAM Cache (LRU) & Worker Execution
    # ------------------------------------------------------------------

    def _evict_lru_if_needed(self, *, keep_id: str | None = None) -> None:
        while len(self._loaded) >= self._max_loaded_models:
            evict_id = next(iter(self._loaded))
            if evict_id == keep_id and len(self._loaded) == 1:
                break
            entry = self._loaded.pop(evict_id)
            try:
                entry.backend.unload(entry.handle)
            except Exception as exc:
                logger.warning("Error unloading ASR model id=%s: %s", evict_id, exc)
            logger.info("Evicted ASR model from memory id=%s", evict_id)

    def _invoke_backend_load(
        self,
        backend: ASRBackend,
        spec: ASRModelSpec,
        *,
        local_files_only: bool,
    ) -> Any:
        load_kwargs: dict[str, Any] = {
            "device": self._device_pref,
            "cache_dir": self._cache_dir,
        }
        try:
            sig = inspect.signature(backend.load)
            params = sig.parameters
            if "hf_token" in params:
                load_kwargs["hf_token"] = self._hf_token
            if "local_files_only" in params:
                load_kwargs["local_files_only"] = local_files_only
            if "cpu_threads" in params:
                load_kwargs["cpu_threads"] = self._cpu_threads
            if "cpu_int8" in params:
                load_kwargs["cpu_int8"] = self._cpu_int8
        except (TypeError, ValueError):
            pass
        return backend.load(spec, **load_kwargs)

    def _ensure_loaded_sync(
        self,
        spec: ASRModelSpec,
        *,
        allow_download: bool = False,
    ) -> tuple[_LoadedEntry, bool]:
        if spec.id in self._loaded:
            self._loaded.move_to_end(spec.id)
            return self._loaded[spec.id], True

        backend = self._get_backend(spec)
        if not allow_download and not self._is_model_cached(spec):
            raise ASRError(
                f"{spec.name} is not downloaded locally yet. Pull it first in Voice Transcribe "
                f"so it stays ready in RAM for instant transcription.",
                code="asr_model_not_downloaded",
                status_code=409,
            )

        self._evict_lru_if_needed(keep_id=spec.id)
        try:
            handle = self._invoke_backend_load(
                backend,
                spec,
                local_files_only=(not allow_download and self._require_local_cache),
            )
            backend.warmup(handle, spec)
        except ASRError:
            raise
        except Exception as exc:
            raise ASRError(
                f"Failed to load {spec.name}: {exc}",
                code="asr_model_load_failed",
                status_code=500,
            ) from exc

        now = time.time()
        entry = _LoadedEntry(
            spec=spec,
            backend=backend,
            handle=handle,
            device=str(getattr(handle, "device", detect_best_device(self._device_pref))),
            compute_type=str(getattr(handle, "compute_type", spec.compute_type or "float32")),
            loaded_at=now,
            last_used_at=now,
        )
        self._loaded[spec.id] = entry
        return entry, False

    async def load_model(
        self,
        model_id: str,
        *,
        allow_download: bool = True,
    ) -> ASRModelStatus:
        """Load and warm an ASR model into resident RAM via the worker queue."""
        spec = self._get_spec(model_id)
        await self._submit_job(
            "load",
            lambda: self._ensure_loaded_sync(spec, allow_download=allow_download),
            model_id=spec.id,
        )
        return self._status_for(spec)

    async def unload_model(self, model_id: str | None = None) -> list[str]:
        """Unload one model (or all models if `model_id` is None) from RAM/VRAM."""

        def _do_unload() -> list[str]:
            unloaded: list[str] = []
            targets = [model_id] if model_id is not None else list(self._loaded.keys())
            for tid in targets:
                if tid in self._loaded:
                    entry = self._loaded.pop(tid)
                    entry.backend.unload(entry.handle)
                    unloaded.append(tid)
                    logger.info("Unloaded ASR model id=%s", tid)
            return unloaded

        if self._worker_task is not None and not self._worker_task.done():
            unloaded, _ = await self._submit_job("unload", _do_unload, model_id=model_id)
            return list(unloaded)
        return await anyio.to_thread.run_sync(_do_unload)

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "recording.webm",
        content_type: str | None = None,
        model_id: str | None = None,
        language: str | None = None,
        transcript_mode: str | None = None,
        auto_download: bool = False,
    ) -> TranscribeResult:
        """Normalize audio and execute transcription via the resident FIFO ASR worker queue."""
        target_id = model_id or self._active_model_id
        spec = self._get_spec(target_id)
        effective_lang = (
            language
            if language is not None and language.strip()
            else self._language_by_model.get(spec.id, spec.default_language)
        )
        effective_mode = (
            transcript_mode
            if transcript_mode in {"clean", "verbatim"}
            else self._transcript_mode_by_model.get(spec.id, spec.default_transcript_mode)
        )
        if not spec.supports_transcript_mode:
            effective_mode = None

        # Fail fast if model isn't downloaded locally yet (avoid silently stalling in queue)
        if not auto_download and spec.id not in self._loaded and not self._is_model_cached(spec):
            raise ASRError(
                f"{spec.name} is not downloaded locally yet. Click Pull in Voice Transcribe "
                f"to download it once (or switch to a downloaded model).",
                code="asr_model_not_downloaded",
                status_code=409,
            )

        normalized = await anyio.to_thread.run_sync(
            lambda: normalize_audio_to_wav(
                audio_bytes,
                filename=filename,
                content_type=content_type,
                max_audio_mb=self._max_audio_mb,
                max_duration_seconds=self._max_duration_seconds,
            )
        )
        try:

            def _run_job() -> tuple[str, str | None, float, bool, str]:
                t_exec = time.perf_counter()
                entry, was_warm = self._ensure_loaded_sync(spec, allow_download=auto_download)
                try:
                    text, detected_lang = entry.backend.transcribe(
                        entry.handle,
                        normalized.wav_path,
                        spec,
                        language=effective_lang,
                        transcript_mode=effective_mode,
                    )
                except ASRError:
                    raise
                except Exception as exc:
                    raise ASRError(
                        f"{spec.name} transcription failed: {exc}",
                        code="asr_inference_failed",
                        status_code=500,
                    ) from exc
                exec_ms = round((time.perf_counter() - t_exec) * 1000.0, 1)
                entry.last_used_at = time.time()
                entry.jobs_completed += 1
                entry.total_processing_ms += exec_ms
                entry.total_audio_seconds += normalized.duration_seconds
                return text, detected_lang, exec_ms, was_warm, entry.device

            (
                (text, detected_lang, exec_ms, was_warm, device),
                queue_wait_ms,
            ) = await self._submit_job("transcribe", _run_job, model_id=spec.id)
        finally:
            normalized.cleanup()

        # Never log transcript text at INFO level (AGENTS.md rule #3).
        logger.info(
            "Transcribed audio model=%s backend=%s warm=%s duration_s=%.2f "
            "peak=%.4f queue_ms=%.1f processing_ms=%.1f chars=%d",
            spec.id,
            spec.backend,
            was_warm,
            normalized.duration_seconds,
            normalized.peak_amplitude,
            queue_wait_ms,
            exec_ms,
            len(text),
        )
        if not text.strip() and normalized.is_silent:
            raise ASRError(
                "Microphone captured silence (0% audio level). Check that your mic is unmuted "
                "and selected as the default system input device, or upload an audio clip.",
                code="asr_silent_audio",
                status_code=422,
            )
        return TranscribeResult(
            text=text,
            model_id=spec.id,
            model_name=spec.name,
            backend=spec.backend,
            language=effective_lang,
            detected_language=detected_lang,
            transcript_mode=effective_mode,
            duration_seconds=round(normalized.duration_seconds, 2),
            processing_ms=exec_ms,
            queue_wait_ms=queue_wait_ms,
            was_warm=was_warm,
            device=device,
        )

    async def close(self) -> None:
        """Stop worker/reaper tasks and release all resident ASR models on shutdown."""
        for task in (self._warmup_task, self._reaper_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._warmup_task = None
        self._reaper_task = None

        await self.unload_model(None)

        if self._worker_task is not None and not self._worker_task.done():
            if self._job_queue is not None:
                await self._job_queue.put(None)
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._worker_task
        self._worker_task = None
        self._job_queue = None
