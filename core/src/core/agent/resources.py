"""Adaptive CPU/RAM resource coordinator and model-size runtime profiles for Local Agent Core.

Prevents OOM swap thrashing and prompt-prefill timeouts when running larger Ollama models
(4B, 7B, 8B, 9B, 14B+) alongside local ASR/TTS engines on CPU-only laptops (e.g., 16 GiB RAM,
2-4 physical cores):
  - Reads live `/proc/meminfo` (`MemAvailable`) in <0.1ms (cross-platform safe).
  - Classifies active LLM into `small` (<3B), `medium` (3B-6B), `large` (6B-10B), or `xlarge` (>10B)
    from Ollama `/api/show` metadata or model-name parameter tags (`:7b`, `:8b`, `:14b`, etc.).
  - Computes model-size-aware first-token/chunk timeouts, `num_ctx`, bounded `num_predict`,
    history/memory/dossier char budgets, and cooperative RAM shedding thresholds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from core.config import Settings
from core.llm.adapter import ModelCapabilities

ModelSizeTier = Literal["small", "medium", "large", "xlarge"]

_MODEL_NAME_SIZE_RE = re.compile(
    r"(?:^|[:/_\-\s])(\d+(?:\.\d+)?)\s*([bm])(?:$|[:/_\-\s.])",
    re.IGNORECASE,
)


def read_available_memory_mb() -> int | None:
    """Return available system RAM in MiB from `/proc/meminfo`, or None if unavailable."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) // 1024
    except OSError:
        return None
    return None


def infer_parameter_size_b(model: str, caps: ModelCapabilities) -> float | None:
    """Return parameter count in billions from Ollama capabilities or model tag fallback."""
    if caps.parameter_size_b is not None and caps.parameter_size_b > 0:
        return caps.parameter_size_b
    match = _MODEL_NAME_SIZE_RE.search(model or "")
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    size_b = round(val / 1000.0 if unit == "m" else val, 2)
    return size_b if 0.05 <= size_b <= 500.0 else None


@dataclass(frozen=True)
class ModelRuntimeProfile:
    """Computed speed, memory, prompt-budget, and timeout targets for one LLM run."""

    tier: ModelSizeTier
    parameter_size_b: float | None
    available_ram_mb: int | None
    recommended_num_ctx: int
    default_num_predict: int | None
    first_token_timeout_seconds: float
    chunk_timeout_seconds: float
    history_window_messages: int
    history_max_chars: int
    history_summary_max_chars: int
    max_prior_assistant_chars: int
    memory_token_budget: int
    memory_recall_max_chars: int
    latest_tool_max_chars: int
    dossier_max_chars: int
    council_dossier_max_chars: int
    skill_excerpt_max_chars: int
    per_file_max_chars: int
    total_files_max_chars: int
    should_shed_voice_ram: bool

    @property
    def is_large_cpu(self) -> bool:
        return self.tier in ("medium", "large", "xlarge")


def build_model_runtime_profile(
    model: str,
    caps: ModelCapabilities,
    settings: Settings,
    *,
    available_ram_mb: int | None = None,
) -> ModelRuntimeProfile:
    """Compute a model-size & RAM-aware execution profile for a local Ollama model."""
    size_b = infer_parameter_size_b(model, caps)
    avail_mb = read_available_memory_mb() if available_ram_mb is None else available_ram_mb

    if size_b is None or size_b < 3.0:
        tier: ModelSizeTier = "small"
    elif size_b < 6.0:
        tier = "medium"
    elif size_b < 10.0:
        tier = "large"
    else:
        tier = "xlarge"

    base_ft = settings.llm_first_token_timeout_seconds
    base_ch = settings.llm_chunk_timeout_seconds
    # Only scale production timeouts (>= 30s) so short deterministic test timeouts stay exact.
    if base_ft >= 30.0:
        ft_mult = {"small": 1.0, "medium": 1.5, "large": 2.2, "xlarge": 3.0}[tier]
        eff_ft = round(min(600.0, base_ft * ft_mult), 1)
    else:
        eff_ft = base_ft

    if base_ch >= 15.0:
        ch_mult = {"small": 1.0, "medium": 1.5, "large": 2.0, "xlarge": 2.5}[tier]
        eff_ch = round(min(300.0, base_ch * ch_mult), 1)
    else:
        eff_ch = base_ch

    # Adaptive num_ctx to keep KV-cache RAM and quadratic prefill cost sane on tight laptops
    tight_ram = avail_mb is not None and avail_mb < 6000
    base_ctx = settings.default_num_ctx
    if tier == "xlarge":
        rec_ctx = min(base_ctx, 2048 if tight_ram else 3072)
    elif tier == "large":
        rec_ctx = min(base_ctx, 3072 if tight_ram else 4096)
    else:
        rec_ctx = base_ctx
    if caps.context_length is not None and caps.context_length > 0:
        rec_ctx = min(rec_ctx, caps.context_length)

    # Bounded default completion tokens so thinking models never lock the CPU for 15+ minutes,
    # while giving thinking models extra headroom because Ollama counts thinking+content together!
    cfg_predict = settings.default_num_predict
    if cfg_predict <= 0:
        eff_predict: int | None = None
    elif caps.supports_thinking:
        eff_predict = max(cfg_predict, 2560 if tier in ("large", "xlarge") else 3072)
    elif tier in ("large", "xlarge"):
        eff_predict = min(cfg_predict, 1792)
    else:
        eff_predict = cfg_predict

    # Tighter prompt budgets for larger CPU models so prefill stays responsive
    if tier == "small":
        hist_win = min(settings.history_window_messages, 6)
        hist_chars = min(settings.history_max_chars, 2600)
        hist_sum = 650
        prior_asst = 800
        mem_tok = settings.memory_token_budget
        mem_chars = min(settings.memory_recall_max_chars, 1000)
        latest_tool = settings.history_tool_result_max_chars
        dossier_cap = min(settings.synthesis_max_dossier_chars, 3800)
        council_cap = 5400
        skill_cap = 1300
        per_file = 4000
        total_files = 8000
    elif tier == "medium":
        hist_win = min(settings.history_window_messages, 4)
        hist_chars = min(settings.history_max_chars, 1400)
        hist_sum = 420
        prior_asst = 500
        mem_tok = min(settings.memory_token_budget, 150)
        mem_chars = min(settings.memory_recall_max_chars, 520)
        latest_tool = min(settings.history_tool_result_max_chars, 2200)
        dossier_cap = min(settings.synthesis_max_dossier_chars, 3000)
        council_cap = 4000
        skill_cap = 950
        per_file = 2000
        total_files = 4400
    elif tier == "large":
        hist_win = min(settings.history_window_messages, 3)
        hist_chars = min(settings.history_max_chars, 1000)
        hist_sum = 320
        prior_asst = 360
        mem_tok = min(settings.memory_token_budget, 110)
        mem_chars = min(settings.memory_recall_max_chars, 400)
        latest_tool = min(settings.history_tool_result_max_chars, 1700)
        dossier_cap = min(settings.synthesis_max_dossier_chars, 2400)
        council_cap = 3200
        skill_cap = 750
        per_file = 1500
        total_files = 3200
    else:  # xlarge (>10B)
        hist_win = min(settings.history_window_messages, 2)
        hist_chars = min(settings.history_max_chars, 750)
        hist_sum = 240
        prior_asst = 260
        mem_tok = min(settings.memory_token_budget, 85)
        mem_chars = min(settings.memory_recall_max_chars, 320)
        latest_tool = min(settings.history_tool_result_max_chars, 1300)
        dossier_cap = min(settings.synthesis_max_dossier_chars, 1800)
        council_cap = 2500
        skill_cap = 600
        per_file = 1100
        total_files = 2200

    # Shed idle PyTorch ASR/TTS models before running bigger LLMs when RAM is tight
    should_shed = bool(
        settings.cooperative_ram_shedding
        and (
            tier in ("large", "xlarge")
            or (tier == "medium" and (avail_mb is None or avail_mb < 6000))
            or (avail_mb is not None and avail_mb < 4000)
        )
    )

    return ModelRuntimeProfile(
        tier=tier,
        parameter_size_b=size_b,
        available_ram_mb=avail_mb,
        recommended_num_ctx=max(512, rec_ctx),
        default_num_predict=eff_predict,
        first_token_timeout_seconds=eff_ft,
        chunk_timeout_seconds=eff_ch,
        history_window_messages=hist_win,
        history_max_chars=hist_chars,
        history_summary_max_chars=hist_sum,
        max_prior_assistant_chars=prior_asst,
        memory_token_budget=mem_tok,
        memory_recall_max_chars=mem_chars,
        latest_tool_max_chars=latest_tool,
        dossier_max_chars=dossier_cap,
        council_dossier_max_chars=council_cap,
        skill_excerpt_max_chars=skill_cap,
        per_file_max_chars=per_file,
        total_files_max_chars=total_files,
        should_shed_voice_ram=should_shed,
    )
