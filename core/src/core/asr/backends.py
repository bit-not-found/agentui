"""Pluggable ASR inference backends optimized for fast local CPU/GPU execution."""

from __future__ import annotations

import gc
import importlib.util
import inspect
import json
import logging
import os
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from core.asr.audio import TARGET_SAMPLE_RATE, read_wav_float32
from core.asr.base import ASRBackend, ASRBackendType, ASRError, ASRModelSpec

logger = logging.getLogger(__name__)

# Maximum audio window per Whisper forward pass (30 seconds at 16 kHz)
WHISPER_CHUNK_SECONDS = 30
WHISPER_CHUNK_SAMPLES = TARGET_SAMPLE_RATE * WHISPER_CHUNK_SECONDS

# Only engage Silero VAD on longer recordings where silence trimming pays for ONNX overhead.
VAD_MIN_DURATION_SECONDS = 8.0

_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin")
_FASTER_WHISPER_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
    "language_map.json",
]


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def detect_best_device(requested: str = "auto") -> str:
    """Resolve `auto` to `cuda`, `mps`, or `cpu` without failing when torch is absent."""
    req = (requested or "auto").strip().lower()
    if req in {"cpu", "cuda", "mps"}:
        return req
    if not _module_available("torch"):
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        return "cpu"
    return "cpu"


def detect_cpu_threads(requested: int = 0) -> int:
    """Pick optimal physical CPU core count for AVX2/CTranslate2/PyTorch matmuls.

    On hyperthreaded laptop CPUs (e.g. 2C/4T i5-7300U), matching physical cores avoids
    AVX2/L2 cache thrashing and speeds up both weight load and inference significantly.
    """
    if requested > 0:
        return requested
    # Linux sysfs physical core detection
    try:
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.is_dir():
            core_pairs: set[tuple[str, str]] = set()
            for cpu_dir in cpu_root.glob("cpu[0-9]*"):
                pkg_file = cpu_dir / "topology" / "physical_package_id"
                core_file = cpu_dir / "topology" / "core_id"
                if pkg_file.is_file() and core_file.is_file():
                    core_pairs.add(
                        (
                            pkg_file.read_text(encoding="utf-8").strip(),
                            core_file.read_text(encoding="utf-8").strip(),
                        )
                    )
            if core_pairs:
                return max(1, min(len(core_pairs), 8))
    except OSError:
        pass
    logical = os.cpu_count() or 2
    return max(1, min(logical // 2 if logical >= 4 else logical, 8))


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Return configured Hugging Face token from config, env, or `~/.cache/huggingface/token`."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_key in ("CORE_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    if _module_available("huggingface_hub"):
        try:
            from huggingface_hub import get_token

            tok = get_token()
            if tok and tok.strip():
                return tok.strip()
        except Exception:
            pass
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        try:
            tok = token_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except OSError:
            pass
    return None


def _hf_hub_cache_dir(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return cache_dir
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub).expanduser()
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_local_snapshot_dir(repo_id: str, cache_dir: Path | None = None) -> Path | None:
    """Return the local HuggingFace snapshot directory if it contains actual model weights."""
    if not repo_id or "/" not in repo_id:
        return None
    repo_folder = _hf_hub_cache_dir(cache_dir) / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_folder / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    try:
        # Prefer the revision named in refs/main if present and valid
        ordered_snaps: list[Path] = []
        ref_main = repo_folder / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            if rev and (snapshots_dir / rev).is_dir():
                ordered_snaps.append(snapshots_dir / rev)
        for snap in sorted(snapshots_dir.iterdir(), reverse=True):
            if snap.is_dir() and snap not in ordered_snaps:
                ordered_snaps.append(snap)
        for snap in ordered_snaps:
            for item in snap.iterdir():
                if item.name.endswith(_WEIGHT_FILE_SUFFIXES):
                    return snap
    except OSError:
        return None
    return None


def is_repo_cached_locally(repo_id: str, cache_dir: Path | None = None) -> bool:
    """Return True only if a HuggingFace snapshot with actual weight files exists on disk."""
    return resolve_local_snapshot_dir(repo_id, cache_dir=cache_dir) is not None


def _wrap_asr_exception(exc: Exception, spec: ASRModelSpec, *, phase: str) -> ASRError:
    """Convert raw HuggingFace / PyTorch / CTranslate2 errors into clean structured ASRError."""
    if isinstance(exc, ASRError):
        return exc

    cls_name = type(exc).__name__
    msg = str(exc).strip() or cls_name
    lower = msg.lower()

    is_gated = (
        cls_name in {"GatedRepoError", "HfHubHTTPError"}
        and (
            "gated" in lower
            or "401" in lower
            or "403" in lower
            or "access to model" in lower
            or "restricted" in lower
        )
    ) or (
        "cannot access gated repo" in lower
        or "gated repo" in lower
        or "401 client error" in lower
        or "403 client error" in lower
    )
    if is_gated:
        repo_url = spec.homepage_url or f"https://huggingface.co/{spec.repo_id}"
        return ASRError(
            f"{spec.name} ({spec.repo_id}) requires Hugging Face access approval. "
            f"Accept the model terms at {repo_url}, then log in locally.",
            code="asr_gated_repo",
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
        or "failed to resolve" in lower
        or "max retries exceeded" in lower
    )
    if is_network:
        return ASRError(
            f"Could not download {spec.name} ({spec.repo_id}) from Hugging Face: {msg}",
            code="asr_download_failed",
            status_code=503,
        )

    return ASRError(
        f"{spec.name} failed during {phase}: {msg}",
        code="asr_inference_failed",
        status_code=500,
    )


def pull_model_files(
    spec: ASRModelSpec,
    *,
    cache_dir: Path | None = None,
    hf_token: str | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Download a Hugging Face ASR model locally with live progress callbacks (Ollama pull)."""
    if spec.backend == "openai_compatible":
        raise ASRError(
            f"{spec.name} is an external HTTP endpoint and does not need a local download.",
            code="asr_pull_not_applicable",
            status_code=400,
        )
    if not _module_available("huggingface_hub"):
        raise ASRError(
            "Missing Python package: huggingface-hub",
            code="asr_runtime_missing",
            status_code=503,
            install_hint="cd core && uv sync --extra asr",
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

        if spec.backend == "faster_whisper":
            patterns = _FASTER_WHISPER_PATTERNS
            selected = [s for s in siblings if any(fnmatch(s.rfilename, pat) for pat in patterns)]
        else:
            ignore = ("*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*", "*.onnx")
            selected = [s for s in siblings if not any(fnmatch(s.rfilename, pat) for pat in ignore)]

        if not selected:
            selected = siblings

        total_bytes = sum(int(s.size or 0) for s in selected)
        completed_bytes = 0
        last_local_path: Path | None = None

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
            last_local_path = downloaded.parent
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

        snap = resolve_local_snapshot_dir(spec.repo_id, cache_dir=cache_dir) or last_local_path
        if snap is None:
            raise ASRError(
                f"Download finished for {spec.repo_id}, but no model weights were found.",
                code="asr_download_failed",
                status_code=500,
            )
        return snap
    except Exception as exc:
        raise _wrap_asr_exception(exc, spec, phase="model download") from exc


def _load_numpy_audio(wav_path: Path) -> tuple[Any, int]:
    """Read a normalized 16kHz mono WAV as a 1D float32 numpy array."""
    import numpy as np

    samples, sample_rate = read_wav_float32(wav_path)
    return np.asarray(samples, dtype=np.float32), sample_rate


def _wav_duration_seconds(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            return (wf.getnframes() / float(rate)) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _load_language_map_from_dir(snapshot_dir: Path) -> dict[str, str]:
    """Read `language_map.json` from a local model snapshot directory if present."""
    map_path = snapshot_dir / "language_map.json"
    if not map_path.is_file():
        return {}
    try:
        raw = json.loads(map_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
    except Exception:
        return {}
    return {}


def _try_load_repo_language_map(
    repo_id: str,
    *,
    cache_dir: Path | None = None,
    hf_token: str | None = None,
    local_files_only: bool = False,
) -> dict[str, str]:
    """Best-effort fetch of optional `language_map.json` from local snapshot or HF Hub."""
    snap = resolve_local_snapshot_dir(repo_id, cache_dir=cache_dir)
    if snap is not None:
        local_map = _load_language_map_from_dir(snap)
        if local_map or local_files_only:
            return local_map
    if local_files_only or not _module_available("huggingface_hub"):
        return {}
    try:
        from huggingface_hub import hf_hub_download

        kwargs: dict[str, Any] = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        if hf_token:
            kwargs["token"] = hf_token
        path = hf_hub_download(repo_id=repo_id, filename="language_map.json", **kwargs)
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
    except Exception:
        return {}
    return {}


def _configure_torch_cpu(cpu_threads: int) -> None:
    try:
        import torch

        torch.set_num_threads(max(1, cpu_threads))
    except Exception:
        pass


def _from_pretrained_with_dtype(
    model_cls: Any,
    source: str,
    *,
    dtype: Any,
    extra_kwargs: dict[str, Any],
) -> Any:
    """Call `from_pretrained` using v5 `dtype=` with fallback to legacy `torch_dtype=`."""
    try:
        return model_cls.from_pretrained(
            source,
            dtype=dtype,
            low_cpu_mem_usage=True,
            **extra_kwargs,
        )
    except TypeError:
        return model_cls.from_pretrained(
            source,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            **extra_kwargs,
        )


def _release_torch_memory(handle: Any) -> None:
    """Best-effort free of PyTorch model references and GPU cache."""
    del handle
    gc.collect()
    if _module_available("torch"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


@dataclass
class _TransformersHandle:
    processor: Any
    model: Any
    device: str
    dtype: Any
    compute_type: str
    language_map: dict[str, str]


@dataclass
class _FasterWhisperHandle:
    model: Any
    device: str
    compute_type: str
    language_map: dict[str, str]


def _resolve_sunflower_language_code(
    spec: ASRModelSpec,
    language_map: dict[str, str],
    language: str | None,
) -> str | None:
    """Map user language code (e.g. 'lug', 'ach', 'swa') to Whisper/repo token code."""
    if not language or language == "auto":
        return None
    if language in language_map:
        return language_map[language]
    lower = language.lower()
    if lower in language_map:
        return language_map[lower]
    for opt in spec.languages:
        if opt.code.lower() == lower:
            if opt.whisper_code:
                return opt.whisper_code
            return opt.code
    return language


def _build_whisper_forced_decoder_ids(
    processor: Any,
    language_code: str | None,
) -> list[tuple[int, int]] | None:
    """Build Whisper forced_decoder_ids cleanly across Transformers versions."""
    if not language_code or language_code == "auto":
        return None
    get_prompt_ids = getattr(processor, "get_decoder_prompt_ids", None)
    if callable(get_prompt_ids):
        try:
            ids = get_prompt_ids(language=language_code, task="transcribe")
            if ids:
                return ids
        except Exception:
            pass
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        token_candidates = [f"<|{language_code}|>", language_code]
        for cand in token_candidates:
            try:
                tok_id = tokenizer.convert_tokens_to_ids(cand)
                unk_id = getattr(tokenizer, "unk_token_id", None)
                if isinstance(tok_id, int) and tok_id >= 0 and tok_id != unk_id:
                    transcribe_id = tokenizer.convert_tokens_to_ids("<|transcribe|>")
                    notimestamps_id = tokenizer.convert_tokens_to_ids("<|notimestamps|>")
                    forced: list[tuple[int, int]] = [(1, tok_id)]
                    if isinstance(transcribe_id, int) and transcribe_id >= 0:
                        forced.append((2, transcribe_id))
                    if isinstance(notimestamps_id, int) and notimestamps_id >= 0:
                        forced.append((3, notimestamps_id))
                    return forced
            except Exception:
                continue
    return None


class SunflowerWhisperBackend(ASRBackend):
    """HuggingFace Transformers backend tuned for Sunbird/SunflowerASR-51-african-languages."""

    backend_type: ASRBackendType = "sunflower_whisper"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        missing = [m for m in ("torch", "transformers", "numpy") if not _module_available(m)]
        if missing:
            return (
                False,
                f"Missing Python packages: {', '.join(missing)}",
                "cd core && uv sync --extra asr",
            )
        return True, None, None

    def load(
        self,
        spec: ASRModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        cpu_int8: bool = False,
    ) -> _TransformersHandle:
        del cpu_int8
        ok, err, hint = self.check_runtime()
        if not ok:
            raise ASRError(
                f"Cannot load {spec.name}: {err}",
                code="asr_runtime_missing",
                status_code=503,
                install_hint=hint,
            )
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        resolved_device = detect_best_device(device)
        if resolved_device == "cpu":
            _configure_torch_cpu(cpu_threads)
        dtype = torch.float16 if resolved_device == "cuda" else torch.float32
        token = resolve_hf_token(hf_token)

        local_snap = resolve_local_snapshot_dir(spec.repo_id, cache_dir=cache_dir)
        use_local = local_files_only or local_snap is not None
        source = str(local_snap) if local_snap is not None else spec.repo_id

        kwargs: dict[str, Any] = {}
        if use_local:
            kwargs["local_files_only"] = True
        else:
            if cache_dir is not None:
                kwargs["cache_dir"] = str(cache_dir)
            if token:
                kwargs["token"] = token

        logger.info(
            "Loading Sunflower ASR model=%s device=%s local=%s threads=%d",
            spec.repo_id,
            resolved_device,
            use_local,
            cpu_threads,
        )
        try:
            processor = WhisperProcessor.from_pretrained(source, **kwargs)
            model = _from_pretrained_with_dtype(
                WhisperForConditionalGeneration,
                source,
                dtype=dtype,
                extra_kwargs=kwargs,
            )
            model.to(resolved_device)
            model.eval()
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="model loading") from exc

        lang_map = _try_load_repo_language_map(
            spec.repo_id,
            cache_dir=cache_dir,
            hf_token=token,
            local_files_only=use_local,
        )
        return _TransformersHandle(
            processor=processor,
            model=model,
            device=resolved_device,
            dtype=dtype,
            compute_type="float16" if resolved_device == "cuda" else "float32",
            language_map=lang_map,
        )

    def warmup(self, handle: _TransformersHandle, spec: ASRModelSpec) -> None:
        del spec
        try:
            import numpy as np
            import torch

            silence = np.zeros(TARGET_SAMPLE_RATE // 4, dtype=np.float32)
            features = handle.processor(
                silence,
                sampling_rate=TARGET_SAMPLE_RATE,
                return_tensors="pt",
            ).input_features.to(handle.device, dtype=handle.dtype)
            with torch.inference_mode():
                handle.model.generate(features, max_new_tokens=4, num_beams=1, do_sample=False)
        except Exception:
            pass

    def unload(self, handle: Any) -> None:
        _release_torch_memory(handle)

    def transcribe(
        self,
        handle: _TransformersHandle,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        del transcript_mode
        import torch

        try:
            audio_np, sample_rate = _load_numpy_audio(wav_path)
            mapped_lang = _resolve_sunflower_language_code(spec, handle.language_map, language)
            forced_ids = _build_whisper_forced_decoder_ids(handle.processor, mapped_lang)

            chunks = [
                audio_np[start : start + WHISPER_CHUNK_SAMPLES]
                for start in range(0, max(len(audio_np), 1), WHISPER_CHUNK_SAMPLES)
            ]
            texts: list[str] = []

            with torch.inference_mode():
                for chunk in chunks:
                    if len(chunk) == 0:
                        continue
                    features = handle.processor(
                        chunk,
                        sampling_rate=sample_rate,
                        return_tensors="pt",
                    ).input_features.to(handle.device, dtype=handle.dtype)

                    gen_kwargs: dict[str, Any] = {
                        "num_beams": 1,
                        "do_sample": False,
                    }
                    if forced_ids is not None:
                        gen_kwargs["forced_decoder_ids"] = forced_ids
                    else:
                        gen_kwargs["task"] = "transcribe"

                    predicted_ids = handle.model.generate(features, **gen_kwargs)
                    decoded = handle.processor.batch_decode(
                        predicted_ids,
                        skip_special_tokens=True,
                    )
                    part = (decoded[0] if decoded else "").strip()
                    if part:
                        texts.append(part)

            return " ".join(texts).strip(), language if language and language != "auto" else None
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="transcription") from exc


_COHERE_SUPPORTED_LANGS = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)
_COHERE_LANG_ALIASES: dict[str, str] = {
    "eng": "en",
    "english": "en",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "spa": "es",
    "spanish": "es",
    "por": "pt",
    "portuguese": "pt",
    "ita": "it",
    "italian": "it",
    "nld": "nl",
    "dut": "nl",
    "dutch": "nl",
    "pol": "pl",
    "polish": "pl",
    "ara": "ar",
    "arabic": "ar",
    "ell": "el",
    "gre": "el",
    "greek": "el",
    "jpn": "ja",
    "japanese": "ja",
    "kor": "ko",
    "korean": "ko",
    "vie": "vi",
    "vietnamese": "vi",
    "zho": "zh",
    "chi": "zh",
    "chinese": "zh",
}


def _normalize_cohere_language(language: str | None) -> str | None:
    """Normalize language codes to Cohere's supported 2-letter set (or None for auto-detect)."""
    if not language:
        return None
    cleaned = language.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    if cleaned in _COHERE_SUPPORTED_LANGS:
        return cleaned
    mapped = _COHERE_LANG_ALIASES.get(cleaned)
    if mapped:
        return mapped
    # Handle BCP-47 tags like "en-US", "fr-FR"
    base = cleaned.split("-", 1)[0].split("_", 1)[0]
    if base in _COHERE_SUPPORTED_LANGS:
        return base
    return _COHERE_LANG_ALIASES.get(base)


def _condition_audio_for_asr(audio_np: Any) -> tuple[Any, float]:
    """Remove DC offset and gently normalize quiet laptop mic audio for accurate ASR."""
    import numpy as np

    arr = np.asarray(audio_np, dtype=np.float32)
    if arr.size == 0:
        return arr, 0.0
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    # Gently lift quiet laptop mic recordings without blowing up pure background hiss
    if 0.001 <= peak < 0.18:
        gain = min(12.0, 0.55 / peak)
        arr = np.clip(arr * gain, -1.0, 1.0).astype(np.float32)
    return arr, peak


class CohereTranscribeBackend(ASRBackend):
    """HuggingFace Transformers backend for CohereLabs/cohere-transcribe-2.0-nano."""

    backend_type: ASRBackendType = "cohere_transcribe"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        missing = [m for m in ("torch", "transformers", "numpy") if not _module_available(m)]
        if missing:
            return (
                False,
                f"Missing Python packages: {', '.join(missing)} (requires transformers>=5.27.0)",
                "cd core && uv sync --extra voice",
            )
        return True, None, None

    def load(
        self,
        spec: ASRModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        cpu_int8: bool = False,
    ) -> _TransformersHandle:
        ok, err, hint = self.check_runtime()
        if not ok:
            raise ASRError(
                f"Cannot load {spec.name}: {err}",
                code="asr_runtime_missing",
                status_code=503,
                install_hint=hint,
            )
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        resolved_device = detect_best_device(device)
        if resolved_device == "cpu":
            _configure_torch_cpu(cpu_threads)
        dtype = torch.float16 if resolved_device == "cuda" else torch.float32
        token = resolve_hf_token(hf_token)

        local_snap = resolve_local_snapshot_dir(spec.repo_id, cache_dir=cache_dir)
        use_local = local_files_only or local_snap is not None
        source = str(local_snap) if local_snap is not None else spec.repo_id

        kwargs: dict[str, Any] = {}
        if use_local:
            kwargs["local_files_only"] = True
        else:
            if cache_dir is not None:
                kwargs["cache_dir"] = str(cache_dir)
            if token:
                kwargs["token"] = token

        logger.info(
            "Loading Cohere Transcribe model=%s device=%s local=%s threads=%d int8=%s",
            spec.repo_id,
            resolved_device,
            use_local,
            cpu_threads,
            cpu_int8,
        )
        try:
            processor = AutoProcessor.from_pretrained(source, **kwargs)
            model = _from_pretrained_with_dtype(
                AutoModelForSpeechSeq2Seq,
                source,
                dtype=dtype,
                extra_kwargs=kwargs,
            )
            model.to(resolved_device)
            model.eval()
            compute_type = "float16" if resolved_device == "cuda" else "float32"
            if resolved_device == "cpu" and cpu_int8:
                try:
                    model = torch.ao.quantization.quantize_dynamic(
                        model,
                        {torch.nn.Linear},
                        dtype=torch.qint8,
                    )
                    compute_type = "int8"
                except Exception as qexc:
                    logger.warning("Dynamic INT8 skipped for %s: %s", spec.id, qexc)
        except Exception as exc:
            wrapped = _wrap_asr_exception(exc, spec, phase="model loading")
            if wrapped.code == "asr_inference_failed":
                raise ASRError(
                    f"Failed to load {spec.name} ({spec.repo_id}). Cohere Transcribe 2.0 Nano "
                    f"requires transformers>=5.27.0: {exc}",
                    code="asr_model_load_failed",
                    status_code=503,
                    install_hint="cd core && uv sync --extra voice",
                ) from exc
            raise wrapped from exc

        return _TransformersHandle(
            processor=processor,
            model=model,
            device=resolved_device,
            dtype=dtype,
            compute_type=compute_type,
            language_map={},
        )

    def warmup(self, handle: _TransformersHandle, spec: ASRModelSpec) -> None:
        """Prime PyTorch CPU AVX2 kernels with a tiny 0.25s silent forward pass."""
        try:
            import numpy as np
            import torch

            apply_fn = getattr(handle.processor, "apply_transcription_request", None)
            if not callable(apply_fn):
                return
            silence = np.zeros(TARGET_SAMPLE_RATE // 4, dtype=np.float32)
            lang = _normalize_cohere_language(spec.default_language) or "en"
            mode = spec.default_transcript_mode or "clean"
            inputs = apply_fn(silence, language=lang, transcript_mode=mode)
            if hasattr(inputs, "pop"):
                inputs.pop("audio_chunk_index", None)
            if hasattr(inputs, "to"):
                inputs = inputs.to(handle.device, dtype=handle.dtype)
            with torch.inference_mode():
                handle.model.generate(**inputs, max_new_tokens=4, max_length=None)
        except Exception:
            pass

    def unload(self, handle: Any) -> None:
        _release_torch_memory(handle)

    def _run_cohere_once(
        self,
        handle: _TransformersHandle,
        apply_fn: Callable[..., Any],
        audio_input: Any,
        *,
        language: str | None,
        transcript_mode: str,
    ) -> str:
        import torch

        req_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(apply_fn)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if language is not None and ("language" in params or accepts_var_kw):
                req_kwargs["language"] = language
            elif "language" in params:
                req_kwargs["language"] = None
            if "transcript_mode" in params or accepts_var_kw:
                req_kwargs["transcript_mode"] = transcript_mode
        except (TypeError, ValueError):
            req_kwargs["language"] = language
            req_kwargs["transcript_mode"] = transcript_mode

        inputs = apply_fn(audio_input, **req_kwargs)
        chunk_idx = (
            inputs.pop("audio_chunk_index", None)
            if hasattr(inputs, "pop")
            else (inputs.get("audio_chunk_index") if hasattr(inputs, "get") else None)
        )

        if hasattr(inputs, "to"):
            inputs = inputs.to(handle.device, dtype=handle.dtype)
        elif isinstance(inputs, dict):
            inputs = {
                k: v.to(handle.device, dtype=handle.dtype) if hasattr(v, "to") else v
                for k, v in inputs.items()
                if k != "audio_chunk_index"
            }

        with torch.inference_mode():
            outputs = handle.model.generate(**inputs)

        decode_fn = getattr(handle.processor, "decode", None)
        if callable(decode_fn):
            decode_kwargs: dict[str, Any] = {"skip_special_tokens": True}
            if chunk_idx is not None:
                try:
                    if "audio_chunk_index" in inspect.signature(decode_fn).parameters:
                        decode_kwargs["audio_chunk_index"] = chunk_idx
                except (TypeError, ValueError):
                    pass
            try:
                decoded = decode_fn(outputs, **decode_kwargs)
            except (TypeError, ValueError):
                decoded = handle.processor.batch_decode(outputs, skip_special_tokens=True)
        else:
            decoded = handle.processor.batch_decode(outputs, skip_special_tokens=True)

        if isinstance(decoded, list):
            return " ".join(str(item).strip() for item in decoded if str(item).strip())
        return str(decoded).strip()

    def transcribe(
        self,
        handle: _TransformersHandle,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        apply_fn = getattr(handle.processor, "apply_transcription_request", None)
        if not callable(apply_fn):
            raise ASRError(
                "Installed transformers processor does not expose apply_transcription_request(). "
                "Upgrade transformers to >=5.27.0 for Cohere Transcribe 2.0 Nano.",
                code="asr_runtime_outdated",
                status_code=503,
                install_hint="cd core && uv sync --extra voice",
            )

        effective_lang = _normalize_cohere_language(language)
        effective_mode = transcript_mode or spec.default_transcript_mode or "clean"
        if effective_mode not in {"clean", "verbatim"}:
            effective_mode = "clean"

        try:
            audio_input: Any
            peak = 1.0
            try:
                raw_np, _sr = _load_numpy_audio(wav_path)
                audio_input, peak = _condition_audio_for_asr(raw_np)
            except Exception:
                audio_input = str(wav_path)

            text = self._run_cohere_once(
                handle,
                apply_fn,
                audio_input,
                language=effective_lang,
                transcript_mode=effective_mode,
            )

            # Recovery: if audible audio returned empty in `clean` mode (which aggressively
            # strips short/filler/hesitant phrases), retry once in `verbatim` mode; if a fixed
            # language still returned empty, retry once with auto language detection.
            if not text and peak >= 0.002:
                if effective_mode == "clean":
                    text = self._run_cohere_once(
                        handle,
                        apply_fn,
                        audio_input,
                        language=effective_lang,
                        transcript_mode="verbatim",
                    )
                if not text and effective_lang is not None:
                    text = self._run_cohere_once(
                        handle,
                        apply_fn,
                        audio_input,
                        language=None,
                        transcript_mode="verbatim",
                    )
                    if text:
                        effective_lang = None

            return text, effective_lang
        except ASRError:
            raise
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="transcription") from exc


class TransformersWhisperBackend(ASRBackend):
    """Generic HuggingFace Transformers SpeechSeq2Seq / Whisper backend for any HF ASR repo."""

    backend_type: ASRBackendType = "transformers_whisper"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        missing = [m for m in ("torch", "transformers", "numpy") if not _module_available(m)]
        if missing:
            return (
                False,
                f"Missing Python packages: {', '.join(missing)}",
                "cd core && uv sync --extra asr",
            )
        return True, None, None

    def load(
        self,
        spec: ASRModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        cpu_int8: bool = False,
    ) -> _TransformersHandle:
        del cpu_int8
        ok, err, hint = self.check_runtime()
        if not ok:
            raise ASRError(
                f"Cannot load {spec.name}: {err}",
                code="asr_runtime_missing",
                status_code=503,
                install_hint=hint,
            )
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        resolved_device = detect_best_device(device)
        if resolved_device == "cpu":
            _configure_torch_cpu(cpu_threads)
        dtype = torch.float16 if resolved_device == "cuda" else torch.float32
        token = resolve_hf_token(hf_token)

        local_snap = resolve_local_snapshot_dir(spec.repo_id, cache_dir=cache_dir)
        use_local = local_files_only or local_snap is not None
        source = str(local_snap) if local_snap is not None else spec.repo_id

        kwargs: dict[str, Any] = {}
        if use_local:
            kwargs["local_files_only"] = True
        else:
            if cache_dir is not None:
                kwargs["cache_dir"] = str(cache_dir)
            if token:
                kwargs["token"] = token

        logger.info(
            "Loading Transformers ASR model=%s device=%s local=%s",
            spec.repo_id,
            resolved_device,
            use_local,
        )
        try:
            processor = AutoProcessor.from_pretrained(source, **kwargs)
            model = _from_pretrained_with_dtype(
                AutoModelForSpeechSeq2Seq,
                source,
                dtype=dtype,
                extra_kwargs=kwargs,
            )
            model.to(resolved_device)
            model.eval()
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="model loading") from exc

        lang_map = _try_load_repo_language_map(
            spec.repo_id,
            cache_dir=cache_dir,
            hf_token=token,
            local_files_only=use_local,
        )
        return _TransformersHandle(
            processor=processor,
            model=model,
            device=resolved_device,
            dtype=dtype,
            compute_type="float16" if resolved_device == "cuda" else "float32",
            language_map=lang_map,
        )

    def unload(self, handle: Any) -> None:
        _release_torch_memory(handle)

    def transcribe(
        self,
        handle: _TransformersHandle,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        del transcript_mode
        import torch

        try:
            audio_np, sample_rate = _load_numpy_audio(wav_path)
            mapped_lang = _resolve_sunflower_language_code(spec, handle.language_map, language)
            forced_ids = _build_whisper_forced_decoder_ids(handle.processor, mapped_lang)

            chunks = [
                audio_np[start : start + WHISPER_CHUNK_SAMPLES]
                for start in range(0, max(len(audio_np), 1), WHISPER_CHUNK_SAMPLES)
            ]
            texts: list[str] = []

            with torch.inference_mode():
                for chunk in chunks:
                    if len(chunk) == 0:
                        continue
                    inputs = handle.processor(
                        chunk,
                        sampling_rate=sample_rate,
                        return_tensors="pt",
                    )
                    features = inputs.input_features.to(handle.device, dtype=handle.dtype)
                    gen_kwargs: dict[str, Any] = {"num_beams": 1, "do_sample": False}
                    if forced_ids is not None:
                        gen_kwargs["forced_decoder_ids"] = forced_ids
                    predicted_ids = handle.model.generate(features, **gen_kwargs)
                    decoded = handle.processor.batch_decode(
                        predicted_ids,
                        skip_special_tokens=True,
                    )
                    part = (decoded[0] if decoded else "").strip()
                    if part:
                        texts.append(part)

            return " ".join(texts).strip(), mapped_lang
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="transcription") from exc


class FasterWhisperBackend(ASRBackend):
    """CTranslate2 faster-whisper backend (fast INT8 CPU & FP16 GPU inference)."""

    backend_type: ASRBackendType = "faster_whisper"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        if not _module_available("faster_whisper"):
            return (
                False,
                "Missing Python package: faster-whisper",
                "cd core && uv sync --extra asr",
            )
        return True, None, None

    def load(
        self,
        spec: ASRModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        cpu_int8: bool = False,
    ) -> _FasterWhisperHandle:
        del cpu_int8
        ok, err, hint = self.check_runtime()
        if not ok:
            raise ASRError(
                f"Cannot load {spec.name}: {err}",
                code="asr_runtime_missing",
                status_code=503,
                install_hint=hint,
            )
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        resolved = detect_best_device(device)
        fw_device = "cuda" if resolved == "cuda" else "cpu"
        compute_type = spec.compute_type or ("float16" if fw_device == "cuda" else "int8")
        token = resolve_hf_token(hf_token)

        local_snap = resolve_local_snapshot_dir(spec.repo_id, cache_dir=cache_dir)

        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s local=%s threads=%d",
            spec.repo_id,
            fw_device,
            compute_type,
            local_snap is not None,
            cpu_threads,
        )
        try:
            if local_snap is not None:
                model_arg = str(local_snap)
                lang_map = _load_language_map_from_dir(local_snap)
            elif "/" in spec.repo_id:
                dl_kwargs: dict[str, Any] = {
                    "allow_patterns": _FASTER_WHISPER_PATTERNS,
                    "local_files_only": local_files_only,
                }
                if cache_dir is not None:
                    dl_kwargs["cache_dir"] = str(cache_dir)
                if token:
                    dl_kwargs["token"] = token
                local_dir = Path(snapshot_download(spec.repo_id, **dl_kwargs))
                model_arg = str(local_dir)
                lang_map = _load_language_map_from_dir(local_dir)
            else:
                model_arg = spec.repo_id
                lang_map = {}

            model_kwargs: dict[str, Any] = {
                "device": fw_device,
                "compute_type": compute_type,
                "cpu_threads": max(1, cpu_threads),
            }
            if local_snap is not None or "/" in spec.repo_id:
                model_kwargs["local_files_only"] = True
            elif cache_dir is not None:
                model_kwargs["download_root"] = str(cache_dir)

            model = WhisperModel(model_arg, **model_kwargs)
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="model loading") from exc

        return _FasterWhisperHandle(
            model=model,
            device=fw_device,
            compute_type=compute_type,
            language_map=lang_map,
        )

    def warmup(self, handle: _FasterWhisperHandle, spec: ASRModelSpec) -> None:
        try:
            import numpy as np

            silence = np.zeros(TARGET_SAMPLE_RATE // 4, dtype=np.float32)
            mapped = _resolve_sunflower_language_code(
                spec,
                handle.language_map,
                spec.default_language or "en",
            )
            kwargs: dict[str, Any] = {
                "task": "transcribe",
                "beam_size": 1,
                "best_of": 1,
                "temperature": 0.0,
                "without_timestamps": True,
                "condition_on_previous_text": False,
                "vad_filter": False,
            }
            if mapped:
                kwargs["language"] = mapped
            segments, _info = handle.model.transcribe(silence, **kwargs)
            for _ in segments:
                break
        except Exception:
            pass

    def unload(self, handle: Any) -> None:
        del handle
        gc.collect()

    def transcribe(
        self,
        handle: _FasterWhisperHandle,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        del transcript_mode
        try:
            mapped_lang = _resolve_sunflower_language_code(spec, handle.language_map, language)
            duration_s = _wav_duration_seconds(wav_path)
            use_vad = duration_s >= VAD_MIN_DURATION_SECONDS

            base_kwargs: dict[str, Any] = {
                "task": "transcribe",
                "beam_size": 1 if handle.device == "cpu" else 5,
                "best_of": 1,
                "temperature": 0.0,
                "without_timestamps": True,
                "condition_on_previous_text": False,
            }
            if mapped_lang:
                base_kwargs["language"] = mapped_lang

            # Pass float32 numpy audio directly so PyAV decoding overhead is skipped.
            audio_np, _sr = _load_numpy_audio(wav_path)
            segments, info = handle.model.transcribe(
                audio_np,
                vad_filter=use_vad,
                **base_kwargs,
            )
            parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]

            if use_vad and not parts:
                segments, info = handle.model.transcribe(
                    audio_np,
                    vad_filter=False,
                    **base_kwargs,
                )
                parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]

            text = " ".join(parts).strip()
            detected = getattr(info, "language", None) or mapped_lang
            return text, detected
        except Exception as exc:
            raise _wrap_asr_exception(exc, spec, phase="transcription") from exc


class OpenAICompatibleASRBackend(ASRBackend):
    """Modular HTTP backend for local/remote OpenAI-compatible /v1/audio/transcriptions servers."""

    backend_type: ASRBackendType = "openai_compatible"

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        return True, None, None

    def load(
        self,
        spec: ASRModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        cpu_int8: bool = False,
    ) -> str:
        del device, cache_dir, hf_token, local_files_only, cpu_threads, cpu_int8
        if not spec.endpoint_url:
            raise ASRError(
                f"Model '{spec.id}' requires an endpoint_url for openai_compatible backend.",
                code="asr_config_invalid",
                status_code=400,
            )
        url = spec.endpoint_url.rstrip("/")
        if not url.endswith("/audio/transcriptions"):
            if url.endswith("/v1"):
                url = f"{url}/audio/transcriptions"
            else:
                url = f"{url}/v1/audio/transcriptions"
        return url

    def transcribe(
        self,
        handle: str,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        headers: dict[str, str] = {}
        if spec.api_key_env:
            token = os.environ.get(spec.api_key_env)
            if token:
                headers["Authorization"] = f"Bearer {token}"

        data: dict[str, str] = {"model": spec.repo_id}
        if language and language != "auto":
            data["language"] = language
        if transcript_mode and spec.supports_transcript_mode:
            data["transcript_mode"] = transcript_mode

        try:
            with (
                httpx.Client(timeout=180.0, trust_env=False) as client,
                wav_path.open("rb") as audio_file,
            ):
                resp = client.post(
                    handle,
                    headers=headers,
                    data=data,
                    files={"file": ("audio.wav", audio_file, "audio/wav")},
                )
        except httpx.HTTPError as exc:
            raise ASRError(
                f"Failed to reach ASR endpoint '{handle}': {exc}",
                code="asr_endpoint_unreachable",
                status_code=502,
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise ASRError(
                f"ASR endpoint returned HTTP {resp.status_code}: {detail}",
                code="asr_endpoint_error",
                status_code=502,
            )

        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            payload = resp.json()
            text = str(payload.get("text") or "").strip()
            detected = payload.get("language")
            return text, str(detected) if detected else language
        return resp.text.strip(), language


def default_backends() -> dict[ASRBackendType, ASRBackend]:
    """Instantiate the default set of modular ASR backends."""
    backends: list[ASRBackend] = [
        CohereTranscribeBackend(),
        FasterWhisperBackend(),
        SunflowerWhisperBackend(),
        TransformersWhisperBackend(),
        OpenAICompatibleASRBackend(),
    ]
    return {b.backend_type: b for b in backends}
