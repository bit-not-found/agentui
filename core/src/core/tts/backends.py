"""Pluggable local TTS backends (AfricaTTS FlowLM, PocketTTS 18M, eSpeak-NG Instant, HTTP)."""

from __future__ import annotations

import gc
import importlib.util
import inspect
import io
import logging
import os
import shutil
import struct
import subprocess
import tempfile
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from core.asr.backends import (
    _hf_hub_cache_dir,
    detect_best_device,
    is_repo_cached_locally,
    resolve_hf_token,
    resolve_local_snapshot_dir,
)
from core.tts.base import TTSBackend, TTSBackendType, TTSError, TTSModelSpec

logger = logging.getLogger(__name__)

# Language aliases so users can pass ISO-639-1 ("en", "sw", "yo") or ISO-639-3 ("eng", "swh")
_LANG_FALLBACK_ALIASES: dict[str, list[str]] = {
    "en": ["eng", "en"],
    "eng": ["eng", "en"],
    "sw": ["swh", "swa", "sw"],
    "swa": ["swh", "swa", "sw"],
    "swh": ["swh", "swa", "sw"],
    "yo": ["yor", "yo"],
    "yor": ["yor", "yo"],
    "ha": ["hau", "ha"],
    "hau": ["hau", "ha"],
    "ig": ["ibo", "ig"],
    "ibo": ["ibo", "ig"],
    "zu": ["zul", "zu"],
    "zul": ["zul", "zu"],
    "xh": ["xho", "xh"],
    "xho": ["xho", "xh"],
    "lg": ["lug", "lg"],
    "lug": ["lug", "lg"],
    "am": ["amh", "am"],
    "amh": ["amh", "am"],
    "so": ["som", "so"],
    "som": ["som", "so"],
    "om": ["orm", "om"],
    "rw": ["kin", "rw"],
    "sn": ["sna", "sn"],
    "ln": ["lin", "ln"],
    "af": ["afr", "af"],
    "tn": ["tsn", "tn"],
    "st": ["sot", "st"],
    "wo": ["wol", "wo"],
    "bm": ["bam", "bm"],
    "ee": ["ewe", "ee"],
    "ny": ["nya", "ny"],
    "mg": ["mlg", "mg"],
    "ki": ["kik", "ki"],
    "ti": ["tir", "ti"],
}

_ESPEAK_VOICE_MAP: dict[str, str] = {
    "en": "en-us",
    "eng": "en-us",
    "en-gb": "en-gb",
    "sw": "sw",
    "swh": "sw",
    "af": "af",
    "fr": "fr",
    "de": "de",
    "es": "es",
    "pt": "pt",
}


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def espeak_is_available() -> bool:
    """Return True if `espeak-ng` or `espeak` is installed on PATH."""
    return shutil.which("espeak-ng") is not None or shutil.which("espeak") is not None


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit PCM bytes into a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def pcm16_duration_seconds(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> float:
    """Return playback duration in seconds for 16-bit PCM audio."""
    bytes_per_sec = max(1, sample_rate * channels * 2)
    return len(pcm_bytes) / float(bytes_per_sec)


def audio_array_to_pcm16(audio: Any) -> bytes:
    """Convert a float32/int16 numpy array, torch.Tensor, or sequence into 16-bit mono PCM."""
    if isinstance(audio, (bytes, bytearray)):
        if len(audio) >= 12 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
            with wave.open(io.BytesIO(audio), "rb") as wf:
                return wf.readframes(wf.getnframes())
        return bytes(audio)

    if hasattr(audio, "detach") and hasattr(audio, "cpu"):
        audio = audio.detach().cpu().numpy()

    try:
        import numpy as np

        arr = np.asarray(audio)
        if arr.ndim > 1:
            arr = arr.reshape(-1) if min(arr.shape) == 1 else arr.mean(axis=0)
        if arr.size == 0:
            return b""
        if np.issubdtype(arr.dtype, np.integer):
            return arr.astype("<i2", copy=False).tobytes()
        clipped = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()
    except ImportError:
        samples = [max(-1.0, min(1.0, float(x))) for x in audio]
        return struct.pack(f"<{len(samples)}h", *[int(x * 32767.0) for x in samples])


def _wrap_tts_exception(exc: Exception, spec: TTSModelSpec, *, phase: str) -> TTSError:
    if isinstance(exc, TTSError):
        return exc

    cls_name = type(exc).__name__
    msg = str(exc).strip() or cls_name
    lower = msg.lower()

    if "espeak" in lower:
        return TTSError(
            f"{spec.name} requires `espeak-ng` installed on your system for English speech: {msg}",
            code="tts_espeak_missing",
            status_code=503,
            install_hint="sudo pacman -S espeak-ng  (or sudo apt install espeak-ng)",
        )

    is_gated = (
        cls_name in {"GatedRepoError", "HfHubHTTPError"}
        and ("gated" in lower or "401" in lower or "403" in lower)
    ) or "cannot access gated repo" in lower
    if is_gated:
        repo_url = spec.homepage_url or f"https://huggingface.co/{spec.repo_id}"
        return TTSError(
            f"{spec.name} ({spec.repo_id}) requires Hugging Face login. "
            f"Accept terms at {repo_url}, then run `hf auth login`.",
            code="tts_gated_repo",
            status_code=403,
            install_hint="cd core && uv run --no-sync hf auth login",
        )

    is_network = (
        cls_name
        in {
            "LocalEntryNotFoundError",
            "ConnectionError",
            "ConnectError",
            "ReadTimeout",
            "TimeoutError",
        }
        or "local_files_only" in lower
        or "connection refused" in lower
    )
    if is_network:
        return TTSError(
            f"Could not download {spec.name} ({spec.repo_id}) from Hugging Face: {msg}",
            code="tts_download_failed",
            status_code=503,
        )

    return TTSError(
        f"{spec.name} failed during {phase}: {msg}",
        code="tts_inference_failed",
        status_code=500,
    )


def _resolve_africa_snapshot(repo_id: str, cache_dir: Path | None = None) -> Path | None:
    """Find cached AfriSpeech snapshot across current and former (`africa-tts-turbo`) repo IDs."""
    snap = resolve_local_snapshot_dir(repo_id, cache_dir=cache_dir)
    if snap is not None:
        return snap
    if repo_id == "AfriSpeech/africa-tts":
        return resolve_local_snapshot_dir("AfriSpeech/africa-tts-turbo", cache_dir=cache_dir)
    if repo_id == "AfriSpeech/africa-tts-turbo":
        return resolve_local_snapshot_dir("AfriSpeech/africa-tts", cache_dir=cache_dir)
    return None


def _is_pocket_tts_cached(spec: TTSModelSpec, cache_dir: Path | None = None) -> bool:
    """Check if Kyutai's Pocket TTS model weights exist in the HuggingFace cache.

    Pocket TTS stores per-language checkpoints under nested commit-pinned paths:
    ``models--kyutai--pocket-tts[-without-voice-cloning]/snapshots/<sha>/languages/<variant>/model.safetensors``.
    """
    hub_dir = _hf_hub_cache_dir(cache_dir)
    variant = (spec.model_variant or "english_18m_2026-10").strip()
    candidate_repos = [
        spec.repo_id,
        "kyutai/pocket-tts-without-voice-cloning",
        "kyutai/pocket-tts",
    ]
    seen: set[str] = set()
    for repo_id in candidate_repos:
        if not repo_id or repo_id in seen:
            continue
        seen.add(repo_id)
        if is_repo_cached_locally(repo_id, cache_dir=cache_dir):
            return True
        snaps = hub_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if not snaps.is_dir():
            continue
        try:
            for snap in snaps.iterdir():
                if not snap.is_dir():
                    continue
                if variant:
                    nested = snap / "languages" / variant / "model.safetensors"
                    if nested.exists():
                        return True
                elif any(snap.glob("languages/*/model.safetensors")):
                    return True
        except OSError:
            continue
    return False


def is_tts_repo_cached_locally(
    spec_or_repo: TTSModelSpec | str,
    cache_dir: Path | None = None,
) -> bool:
    """Return True if a TTS model is locally ready without needing a network download."""
    if isinstance(spec_or_repo, TTSModelSpec):
        if spec_or_repo.backend == "espeak_instant":
            return espeak_is_available()
        if spec_or_repo.backend == "openai_compatible":
            return True
        if spec_or_repo.backend == "africa_tts":
            return _resolve_africa_snapshot(spec_or_repo.repo_id, cache_dir=cache_dir) is not None
        if spec_or_repo.backend == "pocket_tts":
            return _is_pocket_tts_cached(spec_or_repo, cache_dir=cache_dir)
        return is_repo_cached_locally(spec_or_repo.repo_id, cache_dir=cache_dir)
    return _resolve_africa_snapshot(spec_or_repo, cache_dir=cache_dir) is not None


def pull_tts_model_files(
    spec: TTSModelSpec,
    *,
    cache_dir: Path | None = None,
    hf_token: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Download a Hugging Face TTS model locally with live progress callbacks (Ollama pull)."""
    if spec.backend in {"openai_compatible", "espeak_instant"}:
        raise TTSError(
            f"{spec.name} does not require a Hugging Face download.",
            code="tts_pull_not_applicable",
            status_code=400,
        )
    if spec.backend == "pocket_tts":
        # Pocket TTS downloads its exact compact weights (~36 MB for 18M) via its own config
        if not _module_available("pocket_tts"):
            raise TTSError(
                "Missing Python package: pocket-tts",
                code="tts_runtime_missing",
                status_code=503,
                install_hint="cd core && uv sync --extra voice",
            )
        emit = on_progress or (lambda _evt: None)
        emit(
            {
                "model_id": spec.id,
                "status": f"Downloading {spec.name} ({spec.model_variant})…",
                "percent": 15.0,
            }
        )
        try:
            from pocket_tts import TTSModel

            model = TTSModel.load_model(language=spec.model_variant)
            # Also fetch the default built-in voice prompt ("alba")
            model.get_state_for_audio_prompt("alba")
            del model
            gc.collect()
            emit({"model_id": spec.id, "status": f"Downloaded {spec.name}", "percent": 100.0})
            return Path.home() / ".cache" / "huggingface" / "hub"
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="model download") from exc

    if not _module_available("huggingface_hub"):
        raise TTSError(
            "Missing Python package: huggingface-hub",
            code="tts_runtime_missing",
            status_code=503,
            install_hint="cd core && uv sync --extra voice",
        )
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, hf_hub_download

    token = resolve_hf_token(hf_token)
    emit = on_progress or (lambda _evt: None)
    emit({"model_id": spec.id, "status": f"Checking {spec.repo_id}…", "percent": 0.0})

    try:
        api = HfApi(token=token)
        info = api.model_info(spec.repo_id, files_metadata=True)
        siblings = list(info.siblings or [])
        if spec.backend == "africa_tts":
            allow = ("config.yaml", "model.safetensors", "tokenizer.json", "voices/*.wav")
            selected = [
                s for s in siblings if any(fnmatch(s.rfilename, pat) for pat in allow)
            ] or siblings
        else:
            ignore = ("*.msgpack", "*.h5", "*.ot", "*.md", ".gitattributes")
            selected = [
                s for s in siblings if not any(fnmatch(s.rfilename, pat) for pat in ignore)
            ] or siblings

        total_bytes = sum(int(s.size or 0) for s in selected)
        completed_bytes = 0
        last_dir: Path | None = None

        for idx, sib in enumerate(selected, start=1):
            fsize = int(sib.size or 0)
            pct = round((completed_bytes / total_bytes) * 100.0, 1) if total_bytes > 0 else 0.0
            emit(
                {
                    "model_id": spec.id,
                    "status": f"Downloading {sib.rfilename} ({idx}/{len(selected)})",
                    "file": sib.rfilename,
                    "completed": completed_bytes,
                    "total": total_bytes,
                    "percent": pct,
                }
            )
            dl_kwargs: dict[str, Any] = {
                "repo_id": spec.repo_id,
                "filename": sib.rfilename,
            }
            if cache_dir is not None:
                dl_kwargs["cache_dir"] = str(cache_dir)
            if token:
                dl_kwargs["token"] = token
            downloaded = Path(hf_hub_download(**dl_kwargs))
            last_dir = downloaded.parent
            completed_bytes += fsize
            pct_after = (
                round((completed_bytes / total_bytes) * 100.0, 1)
                if total_bytes > 0
                else round((idx / max(len(selected), 1)) * 100.0, 1)
            )
            emit(
                {
                    "model_id": spec.id,
                    "status": f"Downloaded {sib.rfilename}",
                    "file": sib.rfilename,
                    "completed": completed_bytes,
                    "total": total_bytes,
                    "percent": min(pct_after, 100.0),
                }
            )

        snap = _resolve_africa_snapshot(spec.repo_id, cache_dir=cache_dir) or last_dir
        if snap is None:
            raise TTSError(
                f"Download finished for {spec.repo_id}, but no weights were found.",
                code="tts_download_failed",
                status_code=500,
            )
        return snap
    except Exception as exc:
        raise _wrap_tts_exception(exc, spec, phase="model download") from exc


@dataclass
class _AfricaTTSHandle:
    engine: Any
    device: str
    sample_rate: int


@dataclass
class _PocketTTSHandle:
    model: Any
    voice_state: Any
    device: str
    sample_rate: int


@dataclass
class _EspeakHandle:
    binary: str
    device: str = "cpu"
    sample_rate: int = 22050


class AfricaTTSBackend(TTSBackend):
    """AfriSpeech/africa-tts backend with true 80ms frame streaming & voice-state pre-caching."""

    backend_type: TTSBackendType = "africa_tts"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        if not _module_available("africa_tts"):
            return (
                False,
                "Missing Python package: africa-tts",
                "cd core && uv sync --extra voice",
            )
        return True, None, None

    def load(
        self,
        spec: TTSModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        quantize: bool = False,
    ) -> _AfricaTTSHandle:
        del hf_token
        ok, err, hint = self.check_runtime()
        if not ok:
            raise TTSError(
                f"Cannot load {spec.name}: {err}",
                code="tts_runtime_missing",
                status_code=503,
                install_hint=hint,
            )

        resolved_device = detect_best_device(device)
        if resolved_device == "cpu" and _module_available("torch"):
            try:
                import torch

                torch.set_num_threads(max(1, cpu_threads))
            except Exception:
                pass

        from africa_tts import AfricaTTS

        local_snap = _resolve_africa_snapshot(spec.repo_id, cache_dir=cache_dir)
        target = str(local_snap) if local_snap is not None else (spec.model_variant or spec.id)

        logger.info(
            "Loading AfricaTTS model=%s local=%s device=%s threads=%d quantize=%s",
            spec.repo_id,
            local_snap is not None,
            resolved_device,
            cpu_threads,
            quantize,
        )
        try:
            if quantize and local_snap is not None and resolved_device == "cpu":
                engine = self._load_quantized_local(local_snap, resolved_device)
            else:
                load_fn = AfricaTTS.load
                kwargs: dict[str, Any] = {}
                try:
                    params = inspect.signature(load_fn).parameters
                    if "device" in params:
                        kwargs["device"] = resolved_device
                    if "download" in params:
                        kwargs["download"] = not (local_files_only or local_snap is not None)
                except (TypeError, ValueError):
                    pass
                engine = load_fn(target, **kwargs)
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="model loading") from exc

        sr = int(getattr(engine, "sample_rate", spec.sample_rate) or spec.sample_rate)
        return _AfricaTTSHandle(engine=engine, device=resolved_device, sample_rate=sr)

    def _load_quantized_local(self, folder: Path, device: str) -> Any:
        """Load AfricaTTS with Pocket TTS native dynamic INT8 quantization (~130ms TTFA)."""
        import yaml
        from africa_tts.tts import AfricaTTS, _TorchEngine
        from pocket_tts import TTSModel

        cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        cfg["weights_path"] = str(folder / "model.safetensors")
        cfg["flow_lm"]["lookup_table"]["tokenizer_path"] = str(folder / "tokenizer.json")
        fd, local_cfg = tempfile.mkstemp(suffix=".yaml")
        os.close(fd)
        try:
            Path(local_cfg).write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            torch_eng = object.__new__(_TorchEngine)
            torch_eng.model = TTSModel.load_model(config=local_cfg, temp=0.3, quantize=True)
            torch_eng._states = {}
        finally:
            Path(local_cfg).unlink(missing_ok=True)
        return AfricaTTS(torch_eng, folder, device)

    def warmup(self, handle: _AfricaTTSHandle, spec: TTSModelSpec) -> None:
        """Pre-encode default voice prompt state and prime Mimi/FlowLM streaming kernels."""
        try:
            warm_lang = "eng" if espeak_is_available() else "swh"
            warm_text = "Hi." if warm_lang == "eng" else "Jambo."
            default_voice_fn = getattr(handle.engine, "default_voice", None)
            inner_engine = getattr(handle.engine, "engine", None)
            if callable(default_voice_fn) and inner_engine is not None:
                vpath = default_voice_fn(warm_lang)
                state_fn = getattr(inner_engine, "_state", None)
                if callable(state_fn):
                    state_fn(vpath)
            for _ in self.stream_pcm(handle, warm_text, spec, language=warm_lang):
                break
        except Exception:
            pass

    def unload(self, handle: Any) -> None:
        del handle
        gc.collect()
        if _module_available("torch"):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _resolve_candidates(self, language: str) -> list[str]:
        return _LANG_FALLBACK_ALIASES.get(language.lower(), [language])

    def _call_generate(
        self,
        handle: _AfricaTTSHandle,
        text: str,
        *,
        language: str,
        voice_path: Path | None,
    ) -> tuple[Any, int]:
        gen_fn = getattr(handle.engine, "generate", None) or getattr(
            handle.engine, "synthesize", None
        )
        if not callable(gen_fn):
            raise TTSError(
                "Installed africa-tts engine does not expose generate().",
                code="tts_runtime_incompatible",
                status_code=500,
            )

        candidates = self._resolve_candidates(language)
        last_exc: Exception | None = None

        try:
            params = inspect.signature(gen_fn).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            accepts_var_kw = True

        for lang_code in candidates:
            kwargs: dict[str, Any] = {}
            if "lang" in params or accepts_var_kw:
                kwargs["lang"] = lang_code
            elif "language" in params:
                kwargs["language"] = lang_code

            if voice_path is not None:
                if "voice" in params or accepts_var_kw:
                    kwargs["voice"] = str(voice_path)
                elif "speaker_wav" in params:
                    kwargs["speaker_wav"] = str(voice_path)

            try:
                out = gen_fn(text, **kwargs)
                if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], int):
                    return out[0], out[1]
                return out, handle.sample_rate
            except (KeyError, ValueError) as exc:
                last_exc = exc
                continue

        assert last_exc is not None
        raise last_exc

    def synthesize_pcm(
        self,
        handle: _AfricaTTSHandle,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        del speed
        if language.lower() in {"en", "eng"} and not espeak_is_available():
            raise TTSError(
                "English synthesis in Africa TTS requires `espeak-ng` installed on your system. "
                "Install it once, or switch to any African language (e.g. Swahili swh, Twi, "
                "Yoruba, Zulu, Luganda) which use built-in africa-g2p.",
                code="tts_espeak_missing",
                status_code=503,
                install_hint="sudo pacman -S espeak-ng",
            )
        try:
            audio, sr = self._call_generate(
                handle,
                text,
                language=language,
                voice_path=voice_path,
            )
            return audio_array_to_pcm16(audio), sr
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="synthesis") from exc

    def stream_pcm(
        self,
        handle: _AfricaTTSHandle,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> Iterator[tuple[bytes, int]]:
        if language.lower() in {"en", "eng"} and not espeak_is_available():
            raise TTSError(
                "English synthesis in Africa TTS requires `espeak-ng` installed on your system.",
                code="tts_espeak_missing",
                status_code=503,
                install_hint="sudo pacman -S espeak-ng",
            )
        stream_fn = getattr(handle.engine, "stream", None) or getattr(
            handle.engine, "generate_stream", None
        )
        if callable(stream_fn):
            last_exc: Exception | None = None
            for lang_code in self._resolve_candidates(language):
                kwargs: dict[str, Any] = {"lang": lang_code}
                if voice_path is not None:
                    kwargs["voice"] = str(voice_path)
                try:
                    yielded = False
                    for piece in stream_fn(text, **kwargs):
                        pcm = audio_array_to_pcm16(piece)
                        if pcm:
                            yielded = True
                            yield pcm, handle.sample_rate
                    if yielded:
                        return
                except (KeyError, ValueError) as exc:
                    last_exc = exc
                    continue
                except Exception as exc:
                    raise _wrap_tts_exception(exc, spec, phase="streaming") from exc
            if last_exc is not None:
                raise _wrap_tts_exception(last_exc, spec, phase="streaming") from last_exc

        yield self.synthesize_pcm(
            handle,
            text,
            spec,
            language=language,
            voice_path=voice_path,
            speed=speed,
        )


class PocketTTSBackend(TTSBackend):
    """Kyutai Pocket TTS ultra-fast 18M English FlowLM backend (~36 MB, sub-150ms TTFA)."""

    backend_type: TTSBackendType = "pocket_tts"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        if not _module_available("pocket_tts"):
            return (
                False,
                "Missing Python package: pocket-tts",
                "cd core && uv sync --extra voice",
            )
        return True, None, None

    def load(
        self,
        spec: TTSModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        quantize: bool = False,
    ) -> _PocketTTSHandle:
        del cache_dir, hf_token, local_files_only
        ok, err, hint = self.check_runtime()
        if not ok:
            raise TTSError(
                f"Cannot load {spec.name}: {err}",
                code="tts_runtime_missing",
                status_code=503,
                install_hint=hint,
            )
        resolved_device = detect_best_device(device)
        if resolved_device == "cpu" and _module_available("torch"):
            try:
                import torch

                torch.set_num_threads(max(1, cpu_threads))
            except Exception:
                pass

        try:
            from pocket_tts import TTSModel

            model = TTSModel.load_model(
                language=spec.model_variant or "english_18m_2026-10",
                quantize=quantize and resolved_device == "cpu",
            )
            if resolved_device != "cpu":
                model = model.to(resolved_device)
            voice_state = model.get_state_for_audio_prompt("alba")
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="model loading") from exc

        sr = int(getattr(model, "sample_rate", spec.sample_rate) or spec.sample_rate)
        return _PocketTTSHandle(
            model=model,
            voice_state=voice_state,
            device=resolved_device,
            sample_rate=sr,
        )

    def warmup(self, handle: _PocketTTSHandle, spec: TTSModelSpec) -> None:
        del spec
        try:
            for _ in handle.model.generate_audio_stream(handle.voice_state, "Hi."):
                break
        except Exception:
            pass

    def unload(self, handle: Any) -> None:
        del handle
        gc.collect()

    def synthesize_pcm(
        self,
        handle: _PocketTTSHandle,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        del language, voice_path, speed
        try:
            audio = handle.model.generate_audio(handle.voice_state, text)
            return audio_array_to_pcm16(audio), handle.sample_rate
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="synthesis") from exc

    def stream_pcm(
        self,
        handle: _PocketTTSHandle,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> Iterator[tuple[bytes, int]]:
        del language, voice_path, speed
        try:
            for chunk in handle.model.generate_audio_stream(handle.voice_state, text):
                pcm = audio_array_to_pcm16(chunk)
                if pcm:
                    yield pcm, handle.sample_rate
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="streaming") from exc


class EspeakInstantBackend(TTSBackend):
    """Zero-load native espeak-ng engine (~50ms TTFA, 0 MB RAM, always ready offline)."""

    backend_type: TTSBackendType = "espeak_instant"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        if not espeak_is_available():
            return (
                False,
                "System binary `espeak-ng` is not installed.",
                "sudo pacman -S espeak-ng  (or sudo apt install espeak-ng)",
            )
        return True, None, None

    def load(
        self,
        spec: TTSModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        quantize: bool = False,
    ) -> _EspeakHandle:
        del device, cache_dir, hf_token, local_files_only, cpu_threads, quantize
        binary = shutil.which("espeak-ng") or shutil.which("espeak")
        if not binary:
            raise TTSError(
                "System binary `espeak-ng` is not installed.",
                code="tts_espeak_missing",
                status_code=503,
                install_hint="sudo pacman -S espeak-ng",
            )
        return _EspeakHandle(binary=binary, device="cpu", sample_rate=spec.sample_rate or 22050)

    def synthesize_pcm(
        self,
        handle: _EspeakHandle,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        del voice_path
        voice_code = _ESPEAK_VOICE_MAP.get(language.lower(), language or "en-us")
        wpm = max(110, min(320, int(175 * max(0.5, min(2.0, speed)))))
        try:
            proc = subprocess.run(
                [handle.binary, "-v", voice_code, "-s", str(wpm), "--stdout", text],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                stderr = proc.stderr.decode("utf-8", errors="ignore").strip()[:200]
                raise TTSError(
                    f"espeak-ng synthesis failed: {stderr or 'no audio produced'}",
                    code="tts_inference_failed",
                    status_code=500,
                )
            with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
                return wf.readframes(wf.getnframes()), wf.getframerate()
        except TTSError:
            raise
        except Exception as exc:
            raise _wrap_tts_exception(exc, spec, phase="espeak synthesis") from exc

    def stream_pcm(
        self,
        handle: _EspeakHandle,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> Iterator[tuple[bytes, int]]:
        del voice_path
        voice_code = _ESPEAK_VOICE_MAP.get(language.lower(), language or "en-us")
        wpm = max(110, min(320, int(175 * max(0.5, min(2.0, speed)))))
        proc = subprocess.Popen(
            [handle.binary, "-v", voice_code, "-s", str(wpm), "--stdout", text],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        header_buf = bytearray()
        header_parsed = False
        sr = handle.sample_rate or 22050
        carry = b""
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                if not header_parsed:
                    header_buf.extend(chunk)
                    data_idx = header_buf.find(b"data")
                    if data_idx == -1 or len(header_buf) < data_idx + 8:
                        if len(header_buf) > 512:
                            raise TTSError(
                                "Unexpected espeak-ng WAV header.",
                                code="tts_inference_failed",
                                status_code=500,
                            )
                        continue
                    if len(header_buf) >= 28 and header_buf[:4] == b"RIFF":
                        sr = int.from_bytes(header_buf[24:28], "little") or sr
                    payload = bytes(header_buf[data_idx + 8 :])
                    header_parsed = True
                else:
                    payload = chunk

                if carry:
                    payload = carry + payload
                    carry = b""
                if len(payload) % 2 == 1:
                    carry = payload[-1:]
                    payload = payload[:-1]
                if payload:
                    yield payload, sr
            proc.wait(timeout=10)
            if proc.returncode not in (0, None):
                stderr = (
                    proc.stderr.read().decode("utf-8", errors="ignore").strip()[:200]
                    if proc.stderr
                    else ""
                )
                raise TTSError(
                    f"espeak-ng streaming failed: {stderr or 'process exited with error'}",
                    code="tts_inference_failed",
                    status_code=500,
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


class OpenAICompatibleTTSBackend(TTSBackend):
    """Modular HTTP backend for local/remote OpenAI-compatible /v1/audio/speech servers."""

    backend_type: TTSBackendType = "openai_compatible"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        return True, None, None

    def load(
        self,
        spec: TTSModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        quantize: bool = False,
    ) -> str:
        del device, cache_dir, hf_token, local_files_only, cpu_threads, quantize
        if not spec.endpoint_url:
            raise TTSError(
                f"Model '{spec.id}' requires endpoint_url for openai_compatible backend.",
                code="tts_config_invalid",
                status_code=400,
            )
        url = spec.endpoint_url.rstrip("/")
        if not url.endswith("/audio/speech"):
            url = f"{url}/audio/speech" if url.endswith("/v1") else f"{url}/v1/audio/speech"
        return url

    def synthesize_pcm(
        self,
        handle: str,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        del voice_path
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if spec.api_key_env:
            token = os.environ.get(spec.api_key_env)
            if token:
                headers["Authorization"] = f"Bearer {token}"

        payload = {
            "model": spec.repo_id,
            "input": text,
            "voice": language or "default",
            "response_format": "wav",
            "speed": speed,
        }
        try:
            with httpx.Client(timeout=120.0, trust_env=False) as client:
                resp = client.post(handle, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise TTSError(
                f"Failed to reach TTS endpoint '{handle}': {exc}",
                code="tts_endpoint_unreachable",
                status_code=502,
            ) from exc

        if resp.status_code >= 400:
            raise TTSError(
                f"TTS endpoint returned HTTP {resp.status_code}: {resp.text[:300]}",
                code="tts_endpoint_error",
                status_code=502,
            )
        raw = resp.content
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            with wave.open(io.BytesIO(raw), "rb") as wf:
                return wf.readframes(wf.getnframes()), wf.getframerate()
        return audio_array_to_pcm16(raw), spec.sample_rate


def default_tts_backends() -> dict[TTSBackendType, TTSBackend]:
    """Instantiate the default modular TTS backends."""
    backends: list[TTSBackend] = [
        AfricaTTSBackend(),
        PocketTTSBackend(),
        EspeakInstantBackend(),
        OpenAICompatibleTTSBackend(),
    ]
    return {b.backend_type: b for b in backends}
