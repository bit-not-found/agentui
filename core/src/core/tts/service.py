"""Ollama-style resident local TTS service: FIFO queue, RAM keep-alive, SSE stream & voices."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio

from core.asr.audio import ffmpeg_is_available, normalize_audio_to_wav
from core.asr.backends import detect_best_device, detect_cpu_threads
from core.tts.backends import (
    default_tts_backends,
    espeak_is_available,
    is_tts_repo_cached_locally,
    pcm16_duration_seconds,
    pcm16_to_wav_bytes,
    pull_tts_model_files,
)
from core.tts.base import (
    CreateTTSModelRequest,
    RunningTTSModelInfo,
    TTSBackend,
    TTSBackendType,
    TTSError,
    TTSModelSpec,
    TTSModelStatus,
    TTSRuntimeStatusResponse,
    TTSStateResponse,
    TTSVoiceInfo,
    UpdateTTSConfigRequest,
)
from core.tts.catalog import AFRICA_TTS_LANGUAGES, default_builtin_tts_models
from core.tts.text_chunker import clean_text_for_speech, split_into_realtime_chunks

logger = logging.getLogger(__name__)


def _slugify_id(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.strip().lower()).strip("-._")
    if not slug or not slug[0].isalnum():
        slug = f"tts-{slug or 'custom'}"
    return slug[:80]


@dataclass
class _LoadedTTSEntry:
    spec: TTSModelSpec
    backend: TTSBackend
    handle: Any
    device: str
    sample_rate: int
    loaded_at: float
    last_used_at: float
    jobs_completed: int = 0
    total_processing_ms: float = 0.0
    total_audio_seconds: float = 0.0


@dataclass
class _TTSJob:
    kind: str
    enqueued_at: float
    future: asyncio.Future[Any]
    fn: Callable[[], Any]
    model_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthesizedAudio:
    wav_bytes: bytes
    sample_rate: int
    duration_seconds: float
    processing_ms: float
    queue_wait_ms: float
    was_warm: bool
    model_id: str
    model_name: str
    language: str


class TTSService:
    """Resident-in-memory local TTS manager with FIFO worker queue and real-time chunk streaming."""

    def __init__(
        self,
        *,
        default_model_id: str = "africa-tts",
        device: str = "auto",
        cpu_threads: int = 0,
        quantize: bool = False,
        preload_on_startup: bool = True,
        keep_alive_seconds: int = 0,
        require_local_cache: bool | None = None,
        max_loaded_models: int = 1,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        models_path: Path | None = None,
        state_path: Path | None = None,
        voices_dir: Path | None = None,
        backends: dict[TTSBackendType, TTSBackend] | None = None,
        builtin_models: list[TTSModelSpec] | None = None,
    ) -> None:
        self._device_pref = device
        self._cpu_threads = detect_cpu_threads(cpu_threads)
        self._quantize = quantize
        self._preload_on_startup = preload_on_startup
        self._keep_alive_seconds = max(0, keep_alive_seconds)
        self._require_local_cache = (
            (backends is None) if require_local_cache is None else require_local_cache
        )
        self._max_loaded_models = max(1, max_loaded_models)
        self._cache_dir = cache_dir
        self._hf_token = hf_token
        self._models_path = models_path
        self._state_path = state_path
        self._voices_dir = voices_dir

        self._backends: dict[TTSBackendType, TTSBackend] = (
            dict(backends) if backends is not None else default_tts_backends()
        )
        self._builtin_ids: set[str] = set()
        self._models: dict[str, TTSModelSpec] = {}
        for spec in builtin_models or default_builtin_tts_models():
            self._models[spec.id] = spec
            self._builtin_ids.add(spec.id)

        self._load_custom_models_from_disk()

        self._active_model_id: str = (
            default_model_id if default_model_id in self._models else next(iter(self._models))
        )
        self._language_by_model: dict[str, str] = {}
        self._voice_by_model: dict[str, str] = {}
        self._speed: float = 1.0
        self._auto_read: bool = False
        self._voices: dict[str, TTSVoiceInfo] = {}
        self._load_state_from_disk()
        self._load_voices_from_disk()

        self._loaded: OrderedDict[str, _LoadedTTSEntry] = OrderedDict()

        self._job_queue: asyncio.Queue[_TTSJob | None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._warmup_task: asyncio.Task[None] | None = None
        self._warming_model_id: str | None = None
        self._active_downloads: set[str] = set()
        self._in_flight_jobs: int = 0

    def register_backend(self, backend: TTSBackend) -> None:
        self._backends[backend.backend_type] = backend

    # ------------------------------------------------------------------
    # Lifecycle & Worker Queue
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the dedicated FIFO TTS worker queue and optional background warmup."""
        if self._worker_task is None or self._worker_task.done():
            self._job_queue = asyncio.Queue()
            self._worker_task = asyncio.create_task(self._worker_loop(), name="tts-worker")

        if self._keep_alive_seconds > 0 and (self._reaper_task is None or self._reaper_task.done()):
            self._reaper_task = asyncio.create_task(self._keep_alive_loop(), name="tts-reaper")

        if self._preload_on_startup:
            self._schedule_startup_warmup()

    def _can_warmup_locally(self, spec: TTSModelSpec) -> bool:
        if spec.backend == "openai_compatible":
            return False
        backend = self._backends.get(spec.backend)
        if backend is None:
            return False
        ok, _err, _hint = backend.check_runtime()
        if not ok:
            return False
        if spec.backend == "espeak_instant":
            return False
        return not (
            self._require_local_cache
            and not is_tts_repo_cached_locally(spec, cache_dir=self._cache_dir)
        )

    async def unload_if_idle(self, *, min_idle_seconds: float = 30.0) -> list[str]:
        """Cooperatively free resident TTS RAM if idle and no speech jobs are active."""
        if not self._loaded or self._queue_depth() > 0 or self._active_downloads:
            return []
        now = time.time()
        idle_ids = [
            mid
            for mid, entry in list(self._loaded.items())
            if entry.spec.backend != "espeak_instant"
            and (now - entry.last_used_at) >= min_idle_seconds
        ]
        freed: list[str] = []
        for mid in idle_ids:
            freed.extend(await self.unload_model(mid))
        return freed

    def _schedule_startup_warmup(self) -> None:
        active = self._models.get(self._active_model_id)
        if active is not None and self._can_warmup_locally(active):
            self.schedule_warmup(active.id)
            return
        for spec in self._models.values():
            if spec.recommended and self._can_warmup_locally(spec):
                self.schedule_warmup(spec.id)
                return

    def schedule_warmup(self, model_id: str) -> None:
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
                    "Resident TTS model warm in RAM model=%s elapsed_ms=%.0f",
                    model_id,
                    (time.perf_counter() - t0) * 1000.0,
                )
            except Exception as exc:
                logger.warning("Background TTS warmup skipped model=%s: %s", model_id, exc)
            finally:
                if self._warming_model_id == model_id:
                    self._warming_model_id = None

        try:
            self._warmup_task = asyncio.create_task(_run(), name=f"tts-warmup-{model_id}")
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
            stale = [
                mid
                for mid, entry in list(self._loaded.items())
                if (now - entry.last_used_at) >= self._keep_alive_seconds
            ]
            for mid in stale:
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
            self._worker_task = asyncio.create_task(self._worker_loop(), name="tts-worker")
        assert self._job_queue is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        job = _TTSJob(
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
    # Disk Persistence (Models, Preferences, Reference Voices)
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
                spec = TTSModelSpec.model_validate(entry)
                if spec.id not in self._builtin_ids:
                    self._models[spec.id] = spec
        except Exception as exc:
            logger.warning("Failed to load custom TTS models from %s: %s", self._models_path, exc)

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
            if saved_active == "africa-tts-turbo" and "africa-tts" in self._models:
                saved_active = "africa-tts"
            if isinstance(saved_active, str) and saved_active in self._models:
                self._active_model_id = saved_active
            langs = raw.get("language_by_model")
            if isinstance(langs, dict):
                self._language_by_model = {
                    str(k): str(v) for k, v in langs.items() if isinstance(v, str)
                }
                if (
                    "africa-tts-turbo" in self._language_by_model
                    and "africa-tts" not in self._language_by_model
                ):
                    self._language_by_model["africa-tts"] = self._language_by_model[
                        "africa-tts-turbo"
                    ]
            voices = raw.get("voice_by_model")
            if isinstance(voices, dict):
                self._voice_by_model = {
                    str(k): str(v) for k, v in voices.items() if isinstance(v, str) and v
                }
                if (
                    "africa-tts-turbo" in self._voice_by_model
                    and "africa-tts" not in self._voice_by_model
                ):
                    self._voice_by_model["africa-tts"] = self._voice_by_model["africa-tts-turbo"]
            speed = raw.get("speed")
            if isinstance(speed, (int, float)) and 0.5 <= float(speed) <= 2.0:
                self._speed = float(speed)
            auto_read = raw.get("auto_read")
            if isinstance(auto_read, bool):
                self._auto_read = auto_read
        except Exception as exc:
            logger.warning("Failed to load TTS state from %s: %s", self._state_path, exc)

    def _save_state_to_disk(self) -> None:
        if self._state_path is None:
            return
        payload = {
            "active_model_id": self._active_model_id,
            "language_by_model": self._language_by_model,
            "voice_by_model": self._voice_by_model,
            "speed": self._speed,
            "auto_read": self._auto_read,
        }
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _voices_index_path(self) -> Path | None:
        if self._voices_dir is None:
            return None
        return self._voices_dir / "voices.json"

    def _load_voices_from_disk(self) -> None:
        idx_path = self._voices_index_path()
        if idx_path is None or not idx_path.exists():
            return
        try:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                voice = TTSVoiceInfo.model_validate(entry)
                if self._voices_dir is not None and (self._voices_dir / voice.filename).is_file():
                    self._voices[voice.id] = voice
        except Exception as exc:
            logger.warning("Failed to load TTS reference voices: %s", exc)

    def _save_voices_to_disk(self) -> None:
        idx_path = self._voices_index_path()
        if idx_path is None:
            return
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        data = [v.model_dump(mode="json") for v in self._voices.values()]
        idx_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    async def save_reference_voice(
        self,
        audio_bytes: bytes,
        *,
        name: str,
        filename: str = "voice.wav",
        content_type: str | None = None,
    ) -> TTSVoiceInfo:
        """Validate & store a 3–30s reference audio clip for zero-shot voice cloning."""
        if self._voices_dir is None:
            raise TTSError("Reference voice storage is not configured.", status_code=500)
        clean_name = name.strip()[:60] or Path(filename).stem[:60] or "Custom Voice"
        try:
            normalized = await anyio.to_thread.run_sync(
                lambda: normalize_audio_to_wav(
                    audio_bytes,
                    filename=filename,
                    content_type=content_type,
                    max_audio_mb=15,
                    max_duration_seconds=30,
                )
            )
        except Exception as exc:
            raise TTSError(
                f"Invalid reference voice clip: {exc}",
                code="tts_invalid_voice",
                status_code=400,
            ) from exc

        try:
            voice_id = f"voice_{uuid.uuid4().hex[:10]}"
            dest_name = f"{voice_id}.wav"
            self._voices_dir.mkdir(parents=True, exist_ok=True)
            dest_path = self._voices_dir / dest_name
            dest_path.write_bytes(normalized.wav_path.read_bytes())
            info = TTSVoiceInfo(
                id=voice_id,
                name=clean_name,
                filename=dest_name,
                duration_seconds=round(normalized.duration_seconds, 2),
                created_at=int(time.time()),
            )
            self._voices[voice_id] = info
            self._save_voices_to_disk()
            logger.info(
                "Saved TTS reference voice id=%s duration_s=%.2f", voice_id, info.duration_seconds
            )
            return info
        finally:
            normalized.cleanup()

    def delete_reference_voice(self, voice_id: str) -> None:
        voice = self._voices.pop(voice_id, None)
        if voice is None:
            raise TTSError(
                f"Reference voice '{voice_id}' not found.",
                code="tts_voice_not_found",
                status_code=404,
            )
        if self._voices_dir is not None:
            with contextlib.suppress(OSError):
                (self._voices_dir / voice.filename).unlink(missing_ok=True)
        for mid, vid in list(self._voice_by_model.items()):
            if vid == voice_id:
                self._voice_by_model.pop(mid, None)
        self._save_voices_to_disk()
        self._save_state_to_disk()

    def _resolve_voice_path(self, voice_id: str | None) -> Path | None:
        if not voice_id or voice_id in {"default", "none"}:
            return None
        info = self._voices.get(voice_id)
        if info is None or self._voices_dir is None:
            return None
        path = self._voices_dir / info.filename
        return path if path.is_file() else None

    # ------------------------------------------------------------------
    # Catalog Inspection & Configuration
    # ------------------------------------------------------------------

    def _get_spec(self, model_id: str) -> TTSModelSpec:
        if model_id == "africa-tts-turbo" and "africa-tts" in self._models:
            return self._models["africa-tts"]
        spec = self._models.get(model_id)
        if spec is None:
            for candidate in self._models.values():
                if candidate.repo_id == model_id or candidate.model_variant == model_id:
                    return candidate
            raise TTSError(
                f"Unknown TTS model '{model_id}'.",
                code="tts_model_not_found",
                status_code=404,
            )
        return spec

    def _get_backend(self, spec: TTSModelSpec) -> TTSBackend:
        backend = self._backends.get(spec.backend)
        if backend is None:
            raise TTSError(
                f"TTS backend '{spec.backend}' is not registered.",
                code="tts_backend_missing",
                status_code=500,
            )
        return backend

    def _is_model_cached(self, spec: TTSModelSpec) -> bool:
        if spec.backend in {"openai_compatible", "espeak_instant"}:
            return True
        if not self._require_local_cache:
            return True
        return is_tts_repo_cached_locally(spec, cache_dir=self._cache_dir)

    def _status_for(self, spec: TTSModelSpec) -> TTSModelStatus:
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
            else is_tts_repo_cached_locally(spec, cache_dir=self._cache_dir)
        )
        selected_lang = self._language_by_model.get(spec.id, spec.default_language)
        selected_voice = self._voice_by_model.get(spec.id)

        return TTSModelStatus(
            **spec.model_dump(),
            active=(spec.id == self._active_model_id),
            loaded=(spec.id in self._loaded),
            cached_locally=cached,
            pulling=(spec.id in self._active_downloads),
            runtime_available=runtime_ok,
            runtime_error=runtime_err,
            install_hint=install_hint,
            selected_language=selected_lang,
            selected_voice_id=selected_voice,
        )

    def _queue_depth(self) -> int:
        qsize = self._job_queue.qsize() if self._job_queue is not None else 0
        return qsize + self._in_flight_jobs

    def get_state(self) -> TTSStateResponse:
        return TTSStateResponse(
            active_model_id=self._active_model_id,
            device=detect_best_device(self._device_pref),
            cpu_threads=self._cpu_threads,
            espeak_available=espeak_is_available(),
            ffmpeg_available=ffmpeg_is_available(),
            auto_read=self._auto_read,
            speed=self._speed,
            warming_up=self._warming_model_id is not None,
            warming_model_id=self._warming_model_id,
            queue_depth=self._queue_depth(),
            loaded_model_ids=list(self._loaded.keys()),
            voices=list(self._voices.values()),
            models=[self._status_for(spec) for spec in self._models.values()],
        )

    def get_ps(self) -> TTSRuntimeStatusResponse:
        now = time.time()
        running: list[RunningTTSModelInfo] = []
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
                RunningTTSModelInfo(
                    model_id=entry.spec.id,
                    name=entry.spec.name,
                    repo_id=entry.spec.repo_id,
                    backend=entry.spec.backend,
                    device=entry.device,
                    sample_rate=entry.sample_rate,
                    loaded_at=int(entry.loaded_at),
                    last_used_at=int(entry.last_used_at),
                    idle_seconds=round(max(0.0, now - entry.last_used_at), 1),
                    keep_alive_seconds=self._keep_alive_seconds,
                    jobs_completed=entry.jobs_completed,
                    avg_processing_ms=avg_ms,
                    avg_rtf=avg_rtf,
                )
            )
        return TTSRuntimeStatusResponse(
            device=detect_best_device(self._device_pref),
            cpu_threads=self._cpu_threads,
            queue_depth=self._queue_depth(),
            warming_up=self._warming_model_id is not None,
            warming_model_id=self._warming_model_id,
            active_downloads=sorted(self._active_downloads),
            models=running,
        )

    def update_config(self, body: UpdateTTSConfigRequest) -> TTSStateResponse:
        target_id = body.active_model_id or self._active_model_id
        spec = self._get_spec(target_id)
        switched = body.active_model_id is not None and spec.id != self._active_model_id
        if body.active_model_id is not None:
            self._active_model_id = spec.id
        if body.language is not None:
            clean_lang = body.language.strip()
            if clean_lang:
                self._language_by_model[spec.id] = clean_lang
        if body.voice_id is not None:
            clean_vid = body.voice_id.strip()
            if not clean_vid or clean_vid == "default":
                self._voice_by_model.pop(spec.id, None)
            elif clean_vid in self._voices:
                self._voice_by_model[spec.id] = clean_vid
            else:
                raise TTSError(
                    f"Unknown reference voice '{clean_vid}'.",
                    code="tts_voice_not_found",
                    status_code=404,
                )
        if body.speed is not None:
            self._speed = round(float(body.speed), 2)
        if body.auto_read is not None:
            self._auto_read = body.auto_read
        self._save_state_to_disk()
        logger.info(
            "Updated TTS config active_model=%s language=%s auto_read=%s speed=%.2f",
            self._active_model_id,
            self._language_by_model.get(self._active_model_id),
            self._auto_read,
            self._speed,
        )
        if switched and self._preload_on_startup:
            self.schedule_warmup(spec.id)
        return self.get_state()

    def register_custom_model(self, body: CreateTTSModelRequest) -> TTSModelStatus:
        model_id = _slugify_id(body.id or body.name)
        if model_id in self._builtin_ids:
            raise TTSError(
                f"Cannot overwrite built-in TTS model '{model_id}'. Choose another ID.",
                code="tts_model_conflict",
                status_code=409,
            )
        if body.backend == "openai_compatible" and not body.endpoint_url:
            raise TTSError(
                "Custom openai_compatible TTS models require 'endpoint_url'.",
                code="tts_config_invalid",
                status_code=400,
            )
        languages = list(body.languages) if body.languages else list(AFRICA_TTS_LANGUAGES)
        homepage = body.homepage_url
        if not homepage and "/" in body.repo_id and body.backend != "openai_compatible":
            homepage = f"https://huggingface.co/{body.repo_id}"
        spec = TTSModelSpec(
            id=model_id,
            name=body.name.strip(),
            repo_id=body.repo_id.strip(),
            model_variant=(body.model_variant or body.repo_id).strip(),
            backend=body.backend,
            use_case=body.use_case.strip(),
            description=body.description.strip(),
            size_label=body.size_label.strip(),
            homepage_url=homepage,
            sample_rate=body.sample_rate,
            default_language=body.default_language,
            languages=languages,
            supports_voice_cloning=body.supports_voice_cloning,
            supports_streaming=True,
            endpoint_url=body.endpoint_url.strip() if body.endpoint_url else None,
            api_key_env=body.api_key_env.strip() if body.api_key_env else None,
            custom=True,
            recommended=False,
        )
        self._models[spec.id] = spec
        self._save_custom_models_to_disk()
        logger.info("Registered custom TTS model id=%s backend=%s", spec.id, spec.backend)
        return self._status_for(spec)

    async def delete_custom_model(self, model_id: str) -> None:
        spec = self._get_spec(model_id)
        if not spec.custom or model_id in self._builtin_ids:
            raise TTSError(
                f"Built-in TTS model '{model_id}' cannot be deleted.",
                code="tts_builtin_protected",
                status_code=400,
            )
        await self.unload_model(model_id)
        self._models.pop(model_id, None)
        self._language_by_model.pop(model_id, None)
        self._voice_by_model.pop(model_id, None)
        if self._active_model_id == model_id:
            self._active_model_id = next(iter(self._models))
            self._save_state_to_disk()
        self._save_custom_models_to_disk()

    # ------------------------------------------------------------------
    # Non-Blocking Ollama-Style Pull
    # ------------------------------------------------------------------

    async def pull_model_stream(
        self,
        model_id: str,
        *,
        auto_load: bool = True,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        spec = self._get_spec(model_id)
        if spec.id in self._active_downloads:
            raise TTSError(
                f"{spec.name} is already downloading.",
                code="tts_pull_in_progress",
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
                    lambda: pull_tts_model_files(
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
            except TTSError as exc:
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
                    (
                        "error",
                        {
                            "model_id": spec.id,
                            "code": "tts_download_failed",
                            "message": str(exc),
                        },
                    ),
                )
            finally:
                self._active_downloads.discard(spec.id)
                loop.call_soon_threadsafe(progress_queue.put_nowait, None)

        task = asyncio.create_task(_download_runner(), name=f"tts-pull-{spec.id}")
        try:
            while True:
                item = await progress_queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                with contextlib.suppress(Exception):
                    await task

    # ------------------------------------------------------------------
    # Resident RAM Cache & Synthesis Execution
    # ------------------------------------------------------------------

    def _evict_lru_if_needed(self, *, keep_id: str | None = None) -> None:
        while len(self._loaded) >= self._max_loaded_models:
            evict_id = next(iter(self._loaded))
            if evict_id == keep_id and len(self._loaded) == 1:
                break
            entry = self._loaded.pop(evict_id)
            with contextlib.suppress(Exception):
                entry.backend.unload(entry.handle)
            logger.info("Evicted TTS model from memory id=%s", evict_id)

    def _invoke_backend_load(
        self,
        backend: TTSBackend,
        spec: TTSModelSpec,
        *,
        local_files_only: bool,
    ) -> Any:
        load_kwargs: dict[str, Any] = {
            "device": self._device_pref,
            "cache_dir": self._cache_dir,
        }
        try:
            params = inspect.signature(backend.load).parameters
            if "hf_token" in params:
                load_kwargs["hf_token"] = self._hf_token
            if "local_files_only" in params:
                load_kwargs["local_files_only"] = local_files_only
            if "cpu_threads" in params:
                load_kwargs["cpu_threads"] = self._cpu_threads
            if "quantize" in params:
                load_kwargs["quantize"] = self._quantize
        except (TypeError, ValueError):
            pass
        return backend.load(spec, **load_kwargs)

    def _ensure_loaded_sync(
        self,
        spec: TTSModelSpec,
        *,
        allow_download: bool = False,
    ) -> tuple[_LoadedTTSEntry, bool]:
        if spec.id in self._loaded:
            self._loaded.move_to_end(spec.id)
            return self._loaded[spec.id], True

        backend = self._get_backend(spec)
        ok, err, hint = backend.check_runtime()
        if not ok:
            raise TTSError(
                f"Cannot load {spec.name}: {err}",
                code="tts_runtime_missing",
                status_code=503,
                install_hint=hint,
            )

        if not allow_download and not self._is_model_cached(spec):
            raise TTSError(
                f"{spec.name} is not downloaded locally yet. Click Pull in Speech (TTS) "
                f"to download it once so it stays hot in RAM.",
                code="tts_model_not_downloaded",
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
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(
                f"Failed to load {spec.name}: {exc}",
                code="tts_model_load_failed",
                status_code=500,
            ) from exc

        now = time.time()
        entry = _LoadedTTSEntry(
            spec=spec,
            backend=backend,
            handle=handle,
            device=str(getattr(handle, "device", detect_best_device(self._device_pref))),
            sample_rate=int(getattr(handle, "sample_rate", spec.sample_rate) or spec.sample_rate),
            loaded_at=now,
            last_used_at=now,
        )
        self._loaded[spec.id] = entry
        return entry, False

    async def load_model(
        self,
        model_id: str,
        *,
        allow_download: bool = False,
    ) -> TTSModelStatus:
        spec = self._get_spec(model_id)
        await self._submit_job(
            "load",
            lambda: self._ensure_loaded_sync(spec, allow_download=allow_download),
            model_id=spec.id,
        )
        return self._status_for(spec)

    async def unload_model(self, model_id: str | None = None) -> list[str]:
        def _do_unload() -> list[str]:
            unloaded: list[str] = []
            targets = [model_id] if model_id is not None else list(self._loaded.keys())
            for tid in targets:
                if tid in self._loaded:
                    entry = self._loaded.pop(tid)
                    entry.backend.unload(entry.handle)
                    unloaded.append(tid)
                    logger.info("Unloaded TTS model id=%s", tid)
            return unloaded

        if self._worker_task is not None and not self._worker_task.done():
            unloaded, _ = await self._submit_job("unload", _do_unload, model_id=model_id)
            return list(unloaded)
        return await anyio.to_thread.run_sync(_do_unload)

    def _preflight_synthesis(
        self,
        *,
        model_id: str | None,
        language: str | None,
        voice_id: str | None,
        speed: float | None,
        auto_download: bool,
    ) -> tuple[TTSModelSpec, str, Path | None, float]:
        spec = self._get_spec(model_id or self._active_model_id)
        backend = self._get_backend(spec)
        ok, err, hint = backend.check_runtime()
        if not ok:
            raise TTSError(
                f"Cannot run {spec.name}: {err}",
                code="tts_runtime_missing",
                status_code=503,
                install_hint=hint,
            )
        if not auto_download and spec.id not in self._loaded and not self._is_model_cached(spec):
            raise TTSError(
                f"{spec.name} is not downloaded locally yet. Open Speech (TTS) in the top bar "
                f"and click Pull to download it once.",
                code="tts_model_not_downloaded",
                status_code=409,
            )
        eff_lang = (
            language.strip()
            if language and language.strip()
            else self._language_by_model.get(spec.id, spec.default_language)
        )
        eff_voice_id = voice_id if voice_id is not None else self._voice_by_model.get(spec.id)
        voice_path = self._resolve_voice_path(eff_voice_id)
        eff_speed = float(speed) if speed is not None else self._speed
        return spec, eff_lang, voice_path, eff_speed

    async def synthesize_wav(
        self,
        text: str,
        *,
        model_id: str | None = None,
        language: str | None = None,
        voice_id: str | None = None,
        speed: float | None = None,
        clean_markdown: bool = True,
        auto_download: bool = False,
    ) -> SynthesizedAudio:
        """Synthesize text into a WAV buffer via the resident FIFO TTS worker queue."""
        cleaned = clean_text_for_speech(text) if clean_markdown else " ".join(text.split())
        if not cleaned:
            raise TTSError(
                "Nothing speakable found in input text.", code="tts_empty_text", status_code=400
            )

        spec, eff_lang, voice_path, eff_speed = self._preflight_synthesis(
            model_id=model_id,
            language=language,
            voice_id=voice_id,
            speed=speed,
            auto_download=auto_download,
        )

        def _run_job() -> tuple[bytes, int, float, float, bool]:
            t0 = time.perf_counter()
            entry, was_warm = self._ensure_loaded_sync(spec, allow_download=auto_download)
            try:
                pcm_bytes, sr = entry.backend.synthesize_pcm(
                    entry.handle,
                    cleaned,
                    spec,
                    language=eff_lang,
                    voice_path=voice_path,
                    speed=eff_speed,
                )
            except TTSError:
                raise
            except Exception as exc:
                raise TTSError(
                    f"{spec.name} synthesis failed: {exc}",
                    code="tts_inference_failed",
                    status_code=500,
                ) from exc
            exec_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            dur_s = pcm16_duration_seconds(pcm_bytes, sr)
            entry.last_used_at = time.time()
            entry.jobs_completed += 1
            entry.total_processing_ms += exec_ms
            entry.total_audio_seconds += dur_s
            return pcm16_to_wav_bytes(pcm_bytes, sr), sr, dur_s, exec_ms, was_warm

        (wav_bytes, sr, dur_s, exec_ms, was_warm), queue_wait_ms = await self._submit_job(
            "synthesize",
            _run_job,
            model_id=spec.id,
        )

        # Never log spoken text at INFO level (AGENTS.md rule #3).
        logger.info(
            "Synthesized TTS model=%s lang=%s warm=%s chars=%d duration_s=%.2f "
            "queue_ms=%.1f processing_ms=%.1f",
            spec.id,
            eff_lang,
            was_warm,
            len(cleaned),
            dur_s,
            queue_wait_ms,
            exec_ms,
        )
        return SynthesizedAudio(
            wav_bytes=wav_bytes,
            sample_rate=sr,
            duration_seconds=round(dur_s, 2),
            processing_ms=exec_ms,
            queue_wait_ms=queue_wait_ms,
            was_warm=was_warm,
            model_id=spec.id,
            model_name=spec.name,
            language=eff_lang,
        )

    async def stream_sentence_events(
        self,
        text: str,
        *,
        model_id: str | None = None,
        language: str | None = None,
        voice_id: str | None = None,
        speed: float | None = None,
        clean_markdown: bool = True,
        auto_download: bool = False,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield progressive real-time sentence WAV chunks over SSE for fast Time-To-First-Audio."""
        chunks = split_into_realtime_chunks(text, clean_markdown=clean_markdown)
        if not chunks:
            raise TTSError(
                "Nothing speakable found in input text.", code="tts_empty_text", status_code=400
            )

        spec, eff_lang, voice_path, eff_speed = self._preflight_synthesis(
            model_id=model_id,
            language=language,
            voice_id=voice_id,
            speed=speed,
            auto_download=auto_download,
        )

        yield (
            "tts.start",
            {
                "model_id": spec.id,
                "model_name": spec.name,
                "language": eff_lang,
                "total_chunks": len(chunks),
            },
        )

        total_audio_s = 0.0
        total_ms = 0.0
        for idx, chunk_text in enumerate(chunks):

            def _synth_chunk(ct: str = chunk_text) -> tuple[bytes, int, float, float, bool]:
                t0 = time.perf_counter()
                entry, was_warm = self._ensure_loaded_sync(spec, allow_download=auto_download)
                pcm_parts: list[bytes] = []
                sr = entry.sample_rate
                try:
                    for pcm_piece, piece_sr in entry.backend.stream_pcm(
                        entry.handle,
                        ct,
                        spec,
                        language=eff_lang,
                        voice_path=voice_path,
                        speed=eff_speed,
                    ):
                        if pcm_piece:
                            pcm_parts.append(pcm_piece)
                            sr = piece_sr
                except TTSError:
                    raise
                except Exception as exc:
                    raise TTSError(
                        f"{spec.name} streaming synthesis failed: {exc}",
                        code="tts_inference_failed",
                        status_code=500,
                    ) from exc
                pcm_bytes = b"".join(pcm_parts)
                exec_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                dur_s = pcm16_duration_seconds(pcm_bytes, sr)
                entry.last_used_at = time.time()
                entry.jobs_completed += 1
                entry.total_processing_ms += exec_ms
                entry.total_audio_seconds += dur_s
                return pcm16_to_wav_bytes(pcm_bytes, sr), sr, dur_s, exec_ms, was_warm

            (wav_bytes, sr, dur_s, exec_ms, was_warm), queue_wait_ms = await self._submit_job(
                "stream_chunk",
                _synth_chunk,
                model_id=spec.id,
            )
            total_audio_s += dur_s
            total_ms += exec_ms
            yield (
                "tts.chunk",
                {
                    "index": idx,
                    "total": len(chunks),
                    "model_id": spec.id,
                    "language": eff_lang,
                    "sample_rate": sr,
                    "duration_seconds": round(dur_s, 2),
                    "processing_ms": exec_ms,
                    "queue_wait_ms": queue_wait_ms,
                    "was_warm": was_warm,
                    "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
                    "mime": "audio/wav",
                },
            )

        logger.info(
            "Streamed TTS model=%s lang=%s chunks=%d duration_s=%.2f processing_ms=%.1f",
            spec.id,
            eff_lang,
            len(chunks),
            total_audio_s,
            total_ms,
        )
        yield (
            "tts.done",
            {
                "model_id": spec.id,
                "language": eff_lang,
                "chunks": len(chunks),
                "duration_seconds": round(total_audio_s, 2),
                "processing_ms": round(total_ms, 1),
            },
        )

    async def stream_pcm_realtime(
        self,
        text: str,
        *,
        model_id: str | None = None,
        language: str | None = None,
        voice_id: str | None = None,
        speed: float | None = None,
        clean_markdown: bool = True,
        auto_download: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> tuple[TTSModelSpec, str, int, AsyncIterator[bytes]]:
        """True sub-sentence real-time PCM16 streaming for ~150-220ms TTFA in Web Audio API.

        Streams raw 16-bit mono PCM chunks straight out of the model's frame generator
        as each ~80ms frame is synthesized, stopping immediately when `cancel_event` is set.
        """
        chunks = split_into_realtime_chunks(text, clean_markdown=clean_markdown)
        if not chunks:
            raise TTSError(
                "Nothing speakable found in input text.",
                code="tts_empty_text",
                status_code=400,
            )

        spec, eff_lang, voice_path, eff_speed = self._preflight_synthesis(
            model_id=model_id,
            language=language,
            voice_id=voice_id,
            speed=speed,
            auto_download=auto_download,
        )
        cancel = cancel_event or threading.Event()
        sample_rate = spec.sample_rate
        if spec.id in self._loaded:
            sample_rate = self._loaded[spec.id].sample_rate

        async def _pcm_generator() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            frame_q: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(maxsize=32)

            def _put_safe(item: bytes | Exception | None) -> None:
                try:
                    fut = asyncio.run_coroutine_threadsafe(frame_q.put(item), loop)
                    fut.result(timeout=5.0)
                except Exception:
                    cancel.set()

            def _produce_all() -> None:
                t0 = time.perf_counter()
                first_frame_ms: float | None = None
                total_bytes = 0
                sr_used = sample_rate
                try:
                    entry, _was_warm = self._ensure_loaded_sync(
                        spec,
                        allow_download=auto_download,
                    )
                    sr_used = entry.sample_rate
                    pause_pcm = b"\x00" * (int(0.14 * sr_used) * 2)
                    for idx, chunk_text in enumerate(chunks):
                        if cancel.is_set():
                            break
                        for pcm_piece, piece_sr in entry.backend.stream_pcm(
                            entry.handle,
                            chunk_text,
                            spec,
                            language=eff_lang,
                            voice_path=voice_path,
                            speed=eff_speed,
                        ):
                            if cancel.is_set():
                                break
                            if not pcm_piece:
                                continue
                            sr_used = piece_sr
                            if first_frame_ms is None:
                                first_frame_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            total_bytes += len(pcm_piece)
                            _put_safe(pcm_piece)
                        if not cancel.is_set() and idx < len(chunks) - 1 and total_bytes > 0:
                            total_bytes += len(pause_pcm)
                            _put_safe(pause_pcm)

                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    dur_s = pcm16_duration_seconds(b"\x00" * total_bytes, sr_used)
                    entry.last_used_at = time.time()
                    entry.jobs_completed += 1
                    entry.total_processing_ms += elapsed_ms
                    entry.total_audio_seconds += dur_s
                    logger.info(
                        "Streamed raw PCM TTS model=%s lang=%s ttfa_ms=%s "
                        "duration_s=%.2f processing_ms=%.1f cancelled=%s",
                        spec.id,
                        eff_lang,
                        first_frame_ms,
                        dur_s,
                        elapsed_ms,
                        cancel.is_set(),
                    )
                except Exception as exc:
                    _put_safe(exc)
                finally:
                    _put_safe(None)

            job_task = asyncio.create_task(
                self._submit_job("stream_pcm", _produce_all, model_id=spec.id)
            )
            try:
                while True:
                    item = await frame_q.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield item
            finally:
                cancel.set()
                # Drain any blocked producer put before awaiting job completion
                while not frame_q.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        frame_q.get_nowait()
                with contextlib.suppress(Exception):
                    await job_task

        return spec, eff_lang, sample_rate, _pcm_generator()

    async def close(self) -> None:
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
