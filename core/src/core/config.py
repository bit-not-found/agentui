"""Application configuration loaded from environment variables (CORE_*)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings for Local Agent Core."""

    model_config = SettingsConfigDict(
        env_prefix="CORE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = Field(default="127.0.0.1", description="Bind address (localhost by default)")
    port: int = Field(default=7777, ge=1, le=65535)

    ollama_url: str = Field(default="http://127.0.0.1:11434")
    default_model: str = Field(default="suns3t:latest")
    default_num_ctx: int = Field(default=4096, ge=256, le=262144)
    default_num_predict: int = Field(
        default=2048,
        ge=0,
        le=32768,
        description=(
            "Default max completion tokens per generation step (0 = unlimited). "
            "Thinking models automatically receive extra headroom plus auto-continuation."
        ),
    )
    max_auto_continuations: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "Max seamless auto-continuation passes when a model stops mid-answer "
            "(done_reason='length', unclosed Markdown/code fence, or unfinished plan)"
        ),
    )
    max_thinking_chars: int = Field(
        default=4200,
        ge=0,
        le=32000,
        description=(
            "Guardrail capping hidden thinking monologue before handing off to final answer "
            "drafting (0 = unlimited; prevents thinking from starving visible answer tokens)"
        ),
    )
    default_num_thread: int | None = Field(
        default=None,
        ge=1,
        le=256,
        description="Optional explicit Ollama CPU thread count override (None = Ollama default)",
    )
    default_keep_alive: str = Field(default="5m")
    auto_unload_previous_model: bool = Field(
        default=True,
        description=(
            "Automatically unload any other loaded Ollama model before switching models "
            "so two large LLMs never compete for RAM/swap simultaneously"
        ),
    )
    cooperative_ram_shedding: bool = Field(
        default=True,
        description=(
            "Unload idle local PyTorch ASR/TTS models when RAM is tight before running "
            "larger Ollama LLMs, and skip heavy startup voice preloading under low free RAM"
        ),
    )
    default_max_steps: int = Field(default=4, ge=1, le=50)
    max_concurrent_llm_requests: int = Field(
        default=1,
        ge=1,
        le=8,
        description=(
            "Max parallel Ollama LLM generation calls across conversations (default 1 for "
            "CPU-only Ollama so queued chats wait cleanly in FIFO order without timing out; "
            "tool/web/memory steps always run fully in parallel across chats)"
        ),
    )
    default_include_thinking_in_history: bool = Field(default=False)

    tool_timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    tool_result_max_chars: int = Field(default=250_000, ge=256, le=2_000_000)

    # Task Queue stall watchdogs & CPU prompt budgets (prevents hangs on CPU-only Ollama)
    proactive_grounding: bool = Field(
        default=True,
        description=(
            "Pre-run web_search/fetch_url before calling slow CPU models on clear "
            "web/URL/recency queries (cuts 4B CPU latency by 4-8x)"
        ),
    )
    enable_fast_orchestrator: bool = Field(
        default=False,
        description=(
            "Optional pre-pass orchestrator before Loop 1 (disabled by default so the model uses "
            "native tool calling directly during its reasoning steps without auto-search overrides)"
        ),
    )
    enable_query_rewriter: bool = Field(
        default=True,
        description=(
            "Run strict temperature=0.0 query rewriting for explicit `/search` commands so raw or "
            "truncated user sentences are never passed directly to SearXNG"
        ),
    )
    orchestrator_model: str | None = Field(
        default=None,
        description=(
            "Optional fast model used exclusively for abstracted tool orchestration "
            "(defaults to the active chat model with short hidden thinking)"
        ),
    )
    orchestrator_timeout_seconds: float = Field(
        default=40.0,
        ge=2.0,
        le=120.0,
        description="Max wait for the abstracted thinking orchestrator pass before fallback",
    )
    llm_first_token_timeout_seconds: float = Field(
        default=180.0,
        ge=1.0,
        le=600.0,
        description="Max wait for first token during CPU prompt prefill before recovery",
    )
    llm_chunk_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=300.0,
        description="Max silence between streamed tokens before recovery",
    )
    llm_heartbeat_interval_seconds: float = Field(
        default=3.0,
        ge=0.2,
        le=60.0,
        description="Status heartbeat interval while waiting for CPU prompt prefill",
    )
    history_tool_result_max_chars: int = Field(
        default=2800,
        ge=400,
        le=16000,
        description="Max chars kept for latest tool result in Loop 1 context (older ones compact)",
    )

    # Smart Web Search & RAG settings (local SearXNG default + optional Vane / Crawl4AI)
    timezone: str | None = Field(
        default=None,
        description="IANA timezone for date/time injection (auto-detects OS timezone if unset)",
    )
    default_search_mode: str = Field(
        default="auto",
        description="Default search mode: auto, simple, or deep",
    )
    always_full_fetch: bool = Field(
        default=False,
        description="Always fetch full pages in simple mode (recency queries always full-fetch)",
    )
    search_max_retries: int = Field(default=2, ge=0, le=5)
    enable_vane: bool = Field(
        default=False,
        description="Enable optional Vane/Perplexica deep search backend",
    )
    vane_url: str | None = Field(
        default=None,
        description="Optional Vane/Perplexica base URL (e.g. http://127.0.0.1:3000)",
    )
    vane_chat_model_provider_id: str = Field(default="")
    vane_chat_model_key: str = Field(default="")
    vane_embedding_model_provider_id: str = Field(default="")
    vane_embedding_model_key: str = Field(default="")
    vane_timeout_seconds: float = Field(default=60.0, ge=10.0, le=300.0)
    vane_system_instructions: str = Field(default="")
    synthesis_max_dossier_chars: int = Field(
        default=4200,
        ge=800,
        le=64000,
        description=(
            "CPU-safe char budget for Loop 2 Chairperson unified source dossier "
            "(keeps ALL distinct retrieved sources [1]..[N] visible with exact citation IDs)"
        ),
    )
    synthesis_disable_thinking: bool = Field(
        default=False,
        description=(
            "Opt-in flag to force think=false during Loop 2 drafting. Defaults to False so "
            "thinking-trained models keep reasoning inside the hidden thinking channel instead "
            "of leaking 'Let me analyze...' monologue into the visible user reply."
        ),
    )
    council_models: str = Field(
        default="",
        description=(
            "Optional comma-separated local Ollama models for LLM Council (`consult_council`). "
            "Leave empty to auto-select up to 3 installed local chat models sequentially."
        ),
    )
    council_max_models: int = Field(default=3, ge=1, le=6)
    council_timeout_seconds: float = Field(
        default=180.0,
        gt=5.0,
        le=900.0,
        description="Per-step / per-pass LLM timeout for deep-research Council members",
    )
    council_member_max_steps: int = Field(
        default=6,
        ge=2,
        le=15,
        description="Max autonomous research tool-calling steps per Council member",
    )
    council_member_timeout_seconds: float = Field(
        default=420.0,
        ge=30.0,
        le=1800.0,
        description="Total time budget for one Council member's deep research + academic essay",
    )
    council_total_timeout_seconds: float = Field(
        default=1500.0,
        ge=60.0,
        le=3600.0,
        description="End-to-end time budget for the full 3-model sequential Council meeting",
    )
    council_memory_dir: Path | None = Field(
        default=None,
        description=(
            "Isolated base directory for per-member Council MEMORILLA DBs and private archives "
            "(separate from normal user archive; defaults to <db_path.parent>/council_memory)"
        ),
    )
    enable_verification_pass: bool = Field(
        default=False,
        description=(
            "Opt-in legacy 3-pass verification pipeline on web_search turns (disabled by default "
            "so normal runs go straight through the clean harness without Research Agent overhead; "
            "use `/research <topic>` or `deep_research` for extensive multi-source research)."
        ),
    )
    verification_pass_timeout_seconds: float = Field(
        default=75.0,
        ge=5.0,
        le=300.0,
        description="Per-pass timeout for abstracted Pass 1 draft and Pass 2 fact-check audit",
    )
    searxng_url: str | None = Field(
        default="http://127.0.0.1:8888/search?format=json&q=<query>",
        description=(
            "SearXNG search URL (defaults to local services/searxng on 127.0.0.1:8888; "
            "set empty to disable)"
        ),
    )
    searxng_api_token: str | None = Field(default=None)
    searxng_method: str = Field(default="GET")
    crawl4ai_url: str | None = Field(
        default=None,
        description="Optional self-hosted Crawl4AI base URL (e.g. http://127.0.0.1:11235)",
    )
    crawl4ai_api_token: str | None = Field(default=None)
    web_search_max_results: int = Field(default=8, ge=1, le=20)
    web_crawl_max_urls: int = Field(default=4, ge=1, le=12)
    web_fetch_timeout_seconds: float = Field(default=6.0, gt=1.0, le=60.0)
    web_gather_deadline_seconds: float = Field(
        default=12.0,
        gt=2.0,
        le=60.0,
        description="Overall time budget for crawling web pages before handing off to the model",
    )
    web_exclude_domains: list[str] = Field(
        default_factory=lambda: [
            "facebook.com",
            "instagram.com",
            "tiktok.com",
            "pinterest.com",
            "snapchat.com",
            "x.com",
            "twitter.com",
        ]
    )
    rag_max_chars: int = Field(
        default=4000,
        ge=800,
        le=64000,
        description="Character budget for grounded RAG passages handed to the model",
    )
    rag_top_k: int = Field(default=7, ge=1, le=20)
    rag_cache_ttl_fresh_seconds: int = Field(default=600, ge=60, le=86400)
    rag_cache_ttl_evergreen_seconds: int = Field(default=21600, ge=300, le=604800)

    # Latent Semantic Memory (Memorilla-inspired) & Offline Markdown Knowledge Archive
    memory_enabled: bool = Field(
        default=True,
        description="Enable persistent cross-session latent semantic memory and rolling history",
    )
    knowledge_dir: Path | None = Field(
        default=None,
        description=(
            "Directory where visited websites are archived as clean offline Markdown "
            "(defaults to <db_path.parent>/knowledge)"
        ),
    )
    embedding_model: str | None = Field(
        default=None,
        description=(
            "Optional Ollama embedding model for neural latent vectors (e.g. nomic-embed-text, "
            "qwen3-embedding). When unset or unavailable, uses instant local HashLatentEncoder."
        ),
    )
    memory_recall_max_chars: int = Field(
        default=1000,
        ge=250,
        le=8000,
        description=(
            "Fixed compressed char budget for query-dependent latent memory injection "
            "(auto-tightened for >=3B CPU models to keep prefill fast)"
        ),
    )
    memory_token_budget: int = Field(
        default=260,
        ge=80,
        le=2000,
        description=(
            "Strict fixed token budget for MEMORILLA learned memory tokens regardless of "
            "how large the document collection grows"
        ),
    )
    memory_slot_count: int = Field(
        default=5,
        ge=2,
        le=8,
        description="Number of learned query-dependent MEMORILLA cross-attention slots",
    )
    memory_recall_top_k: int = Field(default=5, ge=1, le=20)
    history_window_messages: int = Field(
        default=8,
        ge=2,
        le=40,
        description="Number of recent messages kept verbatim before rolling history compaction",
    )
    history_max_chars: int = Field(
        default=4200,
        ge=1000,
        le=32000,
        description="Total character budget for verbatim recent conversation history",
    )

    # Allowlisted directories for native read_file tool (PLAN.md section 8.2 & 17)
    allowed_file_dirs: list[Path] = Field(
        default_factory=lambda: [REPO_ROOT / "data"],
        description="Directories the built-in read_file tool is permitted to read",
    )

    # Local uploaded & exported files storage directory
    files_dir: Path | None = Field(
        default=None,
        description="Directory for uploaded & exported files (defaults to <db_path.parent>/files)",
    )
    max_upload_mb: int = Field(
        default=25,
        ge=1,
        le=250,
        description="Maximum single uploaded file size in megabytes",
    )

    # Agent Skills discovery directories (PLAN.md section 9)
    skills_dirs: list[Path] = Field(
        default_factory=lambda: [REPO_ROOT / "skills"],
        description="Directories scanned for Agent Skills folders containing SKILL.md",
    )

    # Extensible Markdown reader & publication templates directory
    templates_dir: Path = Field(
        default_factory=lambda: REPO_ROOT / "templates" / "markdown",
        description="Directory storing JSON Markdown reader templates (drop-in extensible)",
    )

    # Optional local Media Curator app base URL (used by the media-curator skill tools)
    media_curator_url: str = Field(
        default="http://100.68.238.45:3000",
        description="Local Media Curator base URL (movies/TV via flixhq, anime via curd, YouTube)",
    )
    media_curator_timeout_seconds: float = Field(default=10.0, gt=1.0, le=60.0)

    # Modular Voice Transcription (ASR) settings (Ollama-style local resident worker)
    asr_default_model: str = Field(
        default="cohere-transcribe-2-nano",
        description=(
            "Default modular ASR model ID (cohere-transcribe-2-nano, distil-small-en, "
            "whisper-small, sunflower-51-fast, sunflower-51)"
        ),
    )
    asr_device: str = Field(
        default="auto",
        description="ASR inference device: auto, cpu, cuda, or mps",
    )
    asr_cpu_threads: int = Field(
        default=0,
        ge=0,
        le=128,
        description="CPU intra-op threads for ASR (0 = auto physical cores for AVX2 speed)",
    )
    asr_cpu_int8: bool = Field(
        default=False,
        description=(
            "Optional dynamic INT8 quantization for PyTorch CPU ASR models (cuts warm latency ~2x "
            "on CPU; CTranslate2 faster-whisper models always use INT8 on CPU)"
        ),
    )
    asr_preload_on_startup: bool = Field(
        default=True,
        description="Warm the active locally downloaded ASR model into RAM in background on boot",
    )
    asr_keep_alive_seconds: int = Field(
        default=300,
        ge=0,
        le=86400,
        description="Idle seconds before auto-unloading resident ASR model (0 = stay in RAM)",
    )
    asr_max_audio_mb: int = Field(
        default=25,
        ge=1,
        le=200,
        description="Maximum uploaded audio clip size in MB for voice transcription",
    )
    asr_max_duration_seconds: int = Field(
        default=300,
        ge=5,
        le=1800,
        description="Maximum audio clip duration in seconds for voice transcription",
    )
    asr_max_loaded_models: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Max ASR models kept loaded in RAM/VRAM simultaneously (LRU evicted)",
    )
    asr_cache_dir: Path | None = Field(
        default=None,
        description="Optional HuggingFace cache directory override for ASR weights",
    )
    hf_token: str | None = Field(
        default=None,
        description=(
            "Optional Hugging Face access token for gated ASR models such as Sunbird Sunflower "
            "(falls back to HF_TOKEN env var or ~/.cache/huggingface/token)"
        ),
    )
    asr_models_path: Path | None = Field(
        default=None,
        description="Path to custom ASR models JSON (defaults to <db_path.parent>/asr_models.json)",
    )
    asr_state_path: Path | None = Field(
        default=None,
        description="Path to ASR active model/language preferences JSON",
    )

    # Modular Text-to-Speech (TTS) settings (AfriSpeech/africa-tts + Pocket TTS + eSpeak)
    tts_default_model: str = Field(
        default="africa-tts",
        description="Default modular TTS model ID (africa-tts, pocket-tts-18m, espeak-instant)",
    )
    tts_device: str = Field(
        default="auto",
        description="TTS inference device: auto, cpu, cuda, or mps",
    )
    tts_cpu_threads: int = Field(
        default=0,
        ge=0,
        le=128,
        description="CPU intra-op threads for TTS (0 = auto physical cores)",
    )
    tts_quantize: bool = Field(
        default=False,
        description="Optional dynamic INT8 quantization for Pocket/Africa TTS (~130ms TTFA)",
    )
    tts_preload_on_startup: bool = Field(
        default=True,
        description="Warm the active locally downloaded TTS model into RAM in background on boot",
    )
    tts_keep_alive_seconds: int = Field(
        default=300,
        ge=0,
        le=86400,
        description="Idle seconds before auto-unloading resident TTS model (0 = stay in RAM)",
    )
    tts_max_loaded_models: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Max TTS models kept loaded in RAM/VRAM simultaneously (LRU evicted)",
    )
    tts_cache_dir: Path | None = Field(
        default=None,
        description="Optional HuggingFace cache directory override for TTS weights",
    )
    tts_models_path: Path | None = Field(
        default=None,
        description="Path to custom TTS models JSON (defaults to <db_path.parent>/tts_models.json)",
    )
    tts_state_path: Path | None = Field(
        default=None,
        description="Path to TTS preferences JSON (defaults to <db_path.parent>/tts_state.json)",
    )
    tts_voices_dir: Path | None = Field(
        default=None,
        description="Directory storing uploaded voice-cloning reference WAV clips",
    )

    default_system_prompt: str | None = Field(
        default=None,
        description="Optional custom base system prompt prepended before tool/grounding rules",
    )

    db_path: Path = Field(default_factory=lambda: REPO_ROOT / "data" / "agent_core.db")

    auth_token: str | None = Field(
        default=None,
        description="Optional bearer token required for API requests when set",
    )
    cors_origins: list[str] = Field(
        default_factory=list,
        description="Explicit CORS allowlist (empty by default for same-origin serving)",
    )
    log_level: str = Field(default="INFO")

    @property
    def resolved_knowledge_dir(self) -> Path:
        """Return explicit knowledge_dir or `<db_path.parent>/knowledge` for clean isolation."""
        if self.knowledge_dir is not None:
            return self.knowledge_dir
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "knowledge"
        return self.db_path.parent / "knowledge"

    @property
    def resolved_council_memory_dir(self) -> Path:
        """Isolated directory for per-member Council MEMORILLA DBs and private archives."""
        if self.council_memory_dir is not None:
            return self.council_memory_dir
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "council_memory"
        return self.db_path.parent / "council_memory"

    @property
    def resolved_files_dir(self) -> Path:
        """Directory storing uploaded user files and generated/exported documents."""
        if self.files_dir is not None:
            return self.files_dir
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "files"
        return self.db_path.parent / "files"

    @property
    def resolved_asr_models_path(self) -> Path:
        """Path storing user-added custom modular ASR model definitions."""
        if self.asr_models_path is not None:
            return self.asr_models_path
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "asr_models.json"
        return self.db_path.parent / "asr_models.json"

    @property
    def resolved_asr_state_path(self) -> Path:
        """Path storing persisted active ASR model and per-model language/mode prefs."""
        if self.asr_state_path is not None:
            return self.asr_state_path
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "asr_state.json"
        return self.db_path.parent / "asr_state.json"

    @property
    def resolved_tts_models_path(self) -> Path:
        if self.tts_models_path is not None:
            return self.tts_models_path
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "tts_models.json"
        return self.db_path.parent / "tts_models.json"

    @property
    def resolved_tts_state_path(self) -> Path:
        if self.tts_state_path is not None:
            return self.tts_state_path
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "tts_state.json"
        return self.db_path.parent / "tts_state.json"

    @property
    def resolved_tts_voices_dir(self) -> Path:
        if self.tts_voices_dir is not None:
            return self.tts_voices_dir
        if self.db_path == Path(":memory:"):
            return REPO_ROOT / "data" / "tts_voices"
        return self.db_path.parent / "tts_voices"


def get_settings() -> Settings:
    """Create a Settings instance from the current environment."""
    return Settings()
