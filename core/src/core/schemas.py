"""Typed-parts message model, domain entities, and API request/response schemas."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["system", "user", "assistant", "tool"]
ToolCallStatus = Literal["pending", "running", "done", "error", "denied"]
RunStatus = Literal["running", "done", "cancelled", "error"]
ApprovalPolicy = Literal["always_ask", "ask_writes", "never_ask"]


# ---------------------------------------------------------------------------
# Typed message parts (PLAN.md section 6)
# ---------------------------------------------------------------------------


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingPart(BaseModel):
    type: Literal["thinking"] = "thinking"
    text: str


class AgentStagePart(BaseModel):
    """Contained Stage 1 agent planning/research output passed forward to Chairperson."""

    type: Literal["agent_stage"] = "agent_stage"
    stage: str = "research"
    title: str = "Research Agent"
    text: str
    done: bool = True


class ToolCallPart(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: ToolCallStatus = "pending"


class ToolResultPart(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    ok: bool
    content: str


class StatusPart(BaseModel):
    type: Literal["status"] = "status"
    description: str
    done: bool = False


class CitationPart(BaseModel):
    type: Literal["citation"] = "citation"
    id: str | None = None
    title: str
    source: str
    snippet: str = ""


class MediaItem(BaseModel):
    """Visual media card (movie, TV show, anime, or YouTube video) for rich UI shelves."""

    title: str
    media_type: Literal["movie", "tv", "anime", "video"] = "movie"
    url: str = ""
    open_url: str = ""
    image: str | None = None
    year: str | None = None
    quality: str | None = None
    provider: str = "flixhq"
    subtitle: str = ""
    description: str = ""
    badge: str | None = None
    secondary_badge: str | None = None
    watched: bool = False
    in_my_list: bool = False
    progress_percent: int | None = None
    duration_label: str | None = None
    channel: str | None = None
    published_at: str | None = None
    media_id: str | None = None


class MediaPart(BaseModel):
    type: Literal["media"] = "media"
    shelf_title: str = "Media"
    layout: Literal["list", "shelf"] = "shelf"
    items: list[MediaItem] = Field(default_factory=list)


class FilePart(BaseModel):
    type: Literal["file"] = "file"
    name: str
    mime: str
    ref: str
    file_id: str | None = None
    size_bytes: int | None = None
    file_format: str | None = None
    download_url: str | None = None
    summary: str | None = None
    kind: Literal["upload", "export"] | None = None


class ErrorPart(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str


MessagePart = Annotated[
    TextPart
    | ThinkingPart
    | AgentStagePart
    | ToolCallPart
    | ToolResultPart
    | StatusPart
    | CitationPart
    | MediaPart
    | FilePart
    | ErrorPart,
    Field(discriminator="type"),
]


class UsageInfo(BaseModel):
    """Token counts and timing metrics extracted from Ollama's final chunk."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    prompt_cached_tokens: int | None = None
    tokens_per_sec: float | None = None
    load_duration_ms: float | None = None
    prompt_eval_duration_ms: float | None = None
    eval_duration_ms: float | None = None
    total_duration_ms: float | None = None


class Message(BaseModel):
    """A single chat message composed of typed parts."""

    id: str
    conversation_id: str
    parent_id: str | None = None
    role: Role
    parts: list[MessagePart]
    model: str | None = None
    usage: UsageInfo | None = None
    created_at: int

    def plain_text(self) -> str:
        """Extract plain text content for FTS indexing and titles."""
        chunks: list[str] = []
        file_names: list[str] = []
        for part in self.parts:
            if isinstance(part, TextPart):
                chunks.append(part.text)
            elif isinstance(part, ToolResultPart):
                chunks.append(part.content)
            elif isinstance(part, FilePart):
                file_names.append(part.name)
        joined = "\n".join(c for c in chunks if c)
        if not joined and file_names:
            return f"Attached: {', '.join(file_names)}"
        return joined


class Conversation(BaseModel):
    """Conversation metadata."""

    id: str
    title: str
    preset_id: str
    created_at: int
    updated_at: int
    archived: bool = False
    incognito: bool = False


class ConversationDetail(Conversation):
    """Conversation metadata plus its ordered message history and optional live run id."""

    messages: list[Message] = Field(default_factory=list)
    active_run_id: str | None = None


class ActiveRunInfo(BaseModel):
    """Summary of an in-flight background agent run."""

    run_id: str
    conversation_id: str
    status: RunStatus
    queue_position: int = 0
    activity: str = ""


class RunRecord(BaseModel):
    """Persisted record of an agent run."""

    id: str
    conversation_id: str
    status: RunStatus
    started_at: int
    ended_at: int | None = None
    steps: int = 0
    error: str | None = None


# ---------------------------------------------------------------------------
# Run options & presets (PLAN.md section 13)
# ---------------------------------------------------------------------------


class RunOptions(BaseModel):
    """Model inference options for an Ollama chat call."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=1000)
    num_ctx: int | None = Field(default=None, ge=256, le=262144)
    num_predict: int | None = Field(default=None, ge=-2, le=65536)
    num_thread: int | None = Field(default=None, ge=1, le=256)
    repeat_penalty: float | None = Field(default=None, ge=0.0, le=5.0)
    seed: int | None = None
    stop: list[str] | None = Field(default=None, max_length=16)
    keep_alive: str | int | None = None
    think: bool | None = None
    include_thinking_in_history: bool | None = None


class PresetConfig(BaseModel):
    """Saved agent preset configuration."""

    model: str = "suns3t:latest"
    system_prompt: str | None = None
    options: RunOptions = Field(default_factory=RunOptions)
    allowed_tools: list[str] = Field(default_factory=list)
    enabled_skills: list[str] = Field(default_factory=list)
    enabled_mcp_servers: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=6, ge=1, le=50)
    approval_policy: ApprovalPolicy = "always_ask"


class Preset(BaseModel):
    id: str
    name: str
    config: PresetConfig


# ---------------------------------------------------------------------------
# REST API request & response schemas (PLAN.md section 11)
# ---------------------------------------------------------------------------


class CreateConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    preset_id: str | None = Field(default=None, min_length=1, max_length=100)
    incognito: bool = False


class UpdateConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    preset_id: str | None = Field(default=None, min_length=1, max_length=100)
    archived: bool | None = None


class SendMessageRequest(BaseModel):
    """Payload for POST /api/conversations/{id}/messages."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, max_length=200_000)
    parts: list[MessagePart] | None = None
    parent_id: str | None = Field(default=None, max_length=100)
    preset: str | None = Field(default=None, max_length=100)
    model: str | None = Field(default=None, min_length=1, max_length=256)
    system_prompt: str | None = Field(default=None, max_length=50_000)
    options: RunOptions | None = None
    think: bool | None = None

    @model_validator(mode="after")
    def validate_content(self) -> SendMessageRequest:
        has_text = bool(self.text and self.text.strip())
        has_parts = bool(self.parts)
        if not has_text and not has_parts:
            raise ValueError("Either non-empty 'text' or 'parts' must be provided")
        return self

    def resolved_parts(self) -> list[MessagePart]:
        if self.parts:
            return self.parts
        assert self.text is not None
        return [TextPart(text=self.text)]


class CancelRunResponse(BaseModel):
    run_id: str
    cancelled: bool
    status: str


class PullModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=256)
    insecure: bool = False


TodoStatus = Literal["pending", "in_progress", "done"]


class TodoItem(BaseModel):
    """Persistent per-conversation todo item for long-running tasks and research."""

    id: int = Field(..., ge=1)
    conversation_id: str
    text: str
    status: TodoStatus = "pending"
    done: bool = False
    emoji: str = "⏳"
    notes: str = ""
    source: str = "agent"
    created_at: int
    updated_at: int


class TodoListResponse(BaseModel):
    """Serialized conversation todo list with summary counters."""

    conversation_id: str
    items: list[TodoItem] = Field(default_factory=list)
    completed: int = 0
    in_progress: int = 0
    pending: int = 0
    total: int = 0

    @classmethod
    def from_items(cls, conversation_id: str, items: list[TodoItem]) -> TodoListResponse:
        completed = sum(1 for it in items if it.done or it.status == "done")
        in_progress = sum(1 for it in items if not it.done and it.status == "in_progress")
        pending = len(items) - completed - in_progress
        return cls(
            conversation_id=conversation_id,
            items=items,
            completed=completed,
            in_progress=in_progress,
            pending=pending,
            total=len(items),
        )


class AddTodoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: str | list[str]
    notes: str = Field(default="", max_length=1000)
    source: Literal["user", "agent"] = "user"


class UpdateTodoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: TodoStatus | None = None
    done: bool | None = None
    text: str | None = Field(default=None, min_length=1, max_length=500)
    notes: str | None = Field(default=None, max_length=1000)


class RunningModelInfo(BaseModel):
    name: str
    model: str
    size: int
    size_vram: int = 0
    digest: str = ""
    context_length: int | None = None
    expires_at: str | None = None
    runner: str | None = None


class ModelInfo(BaseModel):
    name: str
    model: str
    size: int
    digest: str = ""
    modified_at: str | None = None
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    context_length: int | None = None
    capabilities: list[str] = Field(default_factory=list)
    supports_thinking: bool = False
    supports_tools: bool = False
    loaded: bool = False
    running: RunningModelInfo | None = None


class ModelListResponse(BaseModel):
    models: list[ModelInfo]


class RunningModelsResponse(BaseModel):
    models: list[RunningModelInfo]


class ModelActionResponse(BaseModel):
    name: str
    status: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    core_version: str
    ollama_reachable: bool
    ollama_url: str
    ollama_version: str | None = None
    default_model: str
    searxng_url: str | None = None
    searxng_reachable: bool | None = None
    error: str | None = None
