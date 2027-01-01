"""Audio upload validation and 16kHz mono PCM WAV normalization."""

from __future__ import annotations

import io
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from core.asr.base import ASRError

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed PCM

ALLOWED_AUDIO_EXTENSIONS = frozenset(
    {
        ".webm",
        ".ogg",
        ".opus",
        ".wav",
        ".mp3",
        ".m4a",
        ".mp4",
        ".flac",
        ".aac",
        ".mpeg",
        ".mpga",
    }
)


@dataclass(slots=True)
class NormalizedAudio:
    """Path to a temporary 16kHz mono PCM WAV file and its measured duration & signal level."""

    wav_path: Path
    duration_seconds: float
    temp_dir: Path
    peak_amplitude: float = 0.0
    rms_amplitude: float = 0.0

    @property
    def is_silent(self) -> bool:
        """True when the decoded audio contains essentially pure digital silence."""
        return self.peak_amplitude < 0.0005 and self.rms_amplitude < 0.00015

    def cleanup(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def ffmpeg_is_available() -> bool:
    """Return True if the `ffmpeg` binary is on PATH."""
    return shutil.which("ffmpeg") is not None


def _inspect_wav_bytes(data: bytes) -> tuple[bool, float | None]:
    """Return `(is_exact_16k_mono_pcm16, duration_seconds)` if `data` is a readable WAV."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            if framerate <= 0:
                return False, None
            duration = nframes / float(framerate)
            is_target = (
                nchannels == TARGET_CHANNELS
                and sampwidth == TARGET_SAMPLE_WIDTH
                and framerate == TARGET_SAMPLE_RATE
            )
            return is_target, duration
    except (wave.Error, EOFError, struct.error):
        return False, None


def _read_wav_duration(wav_path: Path) -> float:
    """Return duration in seconds of a WAV file."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            if framerate <= 0:
                raise ASRError(
                    "Decoded audio has invalid sample rate.",
                    code="invalid_audio",
                    status_code=400,
                )
            return nframes / float(framerate)
    except (wave.Error, EOFError, struct.error) as exc:
        raise ASRError(
            "Unable to decode normalized WAV audio.",
            code="invalid_audio",
            status_code=400,
        ) from exc


def read_wav_float32(wav_path: Path) -> tuple[list[float], int]:
    """Read a 16-bit mono PCM WAV into normalized float32 samples in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sampwidth != 2:
        raise ASRError(
            f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.",
            code="invalid_audio",
            status_code=400,
        )
    total_samples = len(raw) // 2
    ints = struct.unpack(f"<{total_samples}h", raw)
    if nchannels > 1:
        mono: list[float] = []
        for idx in range(0, total_samples, nchannels):
            frame = ints[idx : idx + nchannels]
            mono.append(sum(frame) / (len(frame) * 32768.0))
        return mono, sample_rate
    return [sample / 32768.0 for sample in ints], sample_rate


def _measure_wav_levels(wav_path: Path) -> tuple[float, float]:
    """Return `(peak_amplitude, rms_amplitude)` in [0.0, 1.0] for a 16-bit PCM WAV."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getsampwidth() != 2:
                return 0.0, 0.0
            raw = wf.readframes(wf.getnframes())
        if not raw:
            return 0.0, 0.0
        n = len(raw) // 2
        ints = struct.unpack(f"<{n}h", raw)
        if not ints:
            return 0.0, 0.0
        mean = sum(ints) / float(n)
        peak = 0.0
        sq_sum = 0.0
        for s in ints:
            val = (s - mean) / 32768.0
            av = abs(val)
            if av > peak:
                peak = av
            sq_sum += val * val
        rms = (sq_sum / float(n)) ** 0.5
        return peak, rms
    except Exception:
        return 0.0, 0.0


def normalize_audio_to_wav(
    audio_bytes: bytes,
    *,
    filename: str = "recording.webm",
    content_type: str | None = None,
    max_audio_mb: int = 25,
    max_duration_seconds: int = 300,
) -> NormalizedAudio:
    """Validate uploaded audio bytes and convert to 16kHz mono 16-bit PCM WAV."""
    if not audio_bytes:
        raise ASRError("Uploaded audio is empty.", code="empty_audio", status_code=400)

    max_bytes = max_audio_mb * 1024 * 1024
    if len(audio_bytes) > max_bytes:
        raise ASRError(
            f"Audio exceeds maximum allowed size of {max_audio_mb} MB.",
            code="audio_too_large",
            status_code=413,
        )

    suffix = Path(filename or "recording.webm").suffix.lower()
    if (
        suffix
        and suffix not in ALLOWED_AUDIO_EXTENSIONS
        and not (content_type and content_type.lower().startswith("audio/"))
    ):
        raise ASRError(
            f"Unsupported audio format '{suffix}'. Supported: webm, ogg, wav, mp3, m4a, flac.",
            code="unsupported_audio_format",
            status_code=415,
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="agent_core_asr_"))
    out_wav = temp_dir / "audio_16k.wav"

    try:
        is_exact_wav, wav_duration = _inspect_wav_bytes(audio_bytes)
        if is_exact_wav and wav_duration is not None:
            out_wav.write_bytes(audio_bytes)
            duration = wav_duration
        else:
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise ASRError(
                    "ffmpeg is required to decode non-WAV browser audio (webm/ogg/mp4/mp3).",
                    code="ffmpeg_missing",
                    status_code=503,
                    install_hint=(
                        "Install ffmpeg (e.g. sudo apt install ffmpeg / brew install ffmpeg)"
                    ),
                )
            in_ext = suffix if suffix in ALLOWED_AUDIO_EXTENSIONS else ".webm"
            in_path = temp_dir / f"input{in_ext}"
            in_path.write_bytes(audio_bytes)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(in_path),
                    "-vn",
                    "-ac",
                    str(TARGET_CHANNELS),
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
                stderr_snippet = (proc.stderr or "").strip().splitlines()[:2]
                detail = " ".join(stderr_snippet) if stderr_snippet else "ffmpeg decode failed"
                raise ASRError(
                    f"Could not decode audio clip: {detail}",
                    code="audio_decode_failed",
                    status_code=400,
                )
            duration = _read_wav_duration(out_wav)

        if duration < 0.08:
            raise ASRError(
                "Recording is too short to transcribe. Speak for at least a moment.",
                code="audio_too_short",
                status_code=400,
            )
        if duration > float(max_duration_seconds):
            raise ASRError(
                f"Recording duration ({duration:.1f}s) exceeds maximum of {max_duration_seconds}s.",
                code="audio_too_long",
                status_code=413,
            )

        peak_amp, rms_amp = _measure_wav_levels(out_wav)
        return NormalizedAudio(
            wav_path=out_wav,
            duration_seconds=duration,
            temp_dir=temp_dir,
            peak_amplitude=peak_amp,
            rms_amplitude=rms_amp,
        )
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
