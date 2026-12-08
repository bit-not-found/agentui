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
    default_keep_alive: str = Field(default="10m")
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
        default=1800,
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
        default=2600,
        ge=800,
        le=64000,
        description=(
            "CPU-safe char budget for Loop 2 model handoff brief (auto-tightened for >=3B "
            "CPU models so prefill completes in ~35-55s; full pages stay stored in DB)"
        ),
    )
    synthesis_disable_thinking: bool = Field(
        default=True,
        description=(
            "When the user did not explicitly set think=true, skip redundant hidden <think> "
            "monologue during Loop 2 final drafting if the model supports think=false cleanly"
        ),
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
    web_search_max_results: int = Field(default=6, ge=1, le=20)
    web_crawl_max_urls: int = Field(default=3, ge=1, le=12)
    web_fetch_timeout_seconds: float = Field(default=6.0, gt=1.0, le=60.0)
    web_gather_deadline_seconds: float = Field(
        default=9.0,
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
        default=3200,
        ge=800,
        le=64000,
        description="Character budget for grounded RAG passages handed to the model",
    )
    rag_top_k: int = Field(default=6, ge=1, le=20)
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


def get_settings() -> Settings:
    """Create a Settings instance from the current environment."""
    return Settings()
