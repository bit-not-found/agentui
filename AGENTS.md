# AGENTS.md

Instructions for coding agents working in this repository.

## Source of Truth

Read [Local Agent Core and Web UI Build Plan.md](Local%20Agent%20Core%20and%20Web%20UI%20Build%20Plan.md) before changing architecture, schemas, API routes, or milestones.
Read [docs/ollama-notes.md](docs/ollama-notes.md) for empirically verified local Ollama API behavior.

## Current Milestone Status

- **C0 (Streaming spike):** Complete (`GET /` serves `core/src/core/static/spike.html`, updated to render tool calls, status chips, citations, and interactive approvals).
- **C1 (Core chat & models API):** Complete (config, SQLite migrations & FTS5 search, typed-parts message model, run event SSE stream, Ollama adapter + streaming client, cancel with upstream socket close, models list/ps/pull/unload/delete, health).
- **C2 (Native tools, approvals & Web-RAG):** Complete (native tool schema generator, `web_search` + `fetch_url` with SearXNG/DuckDuckGo/Wikipedia search, Crawl4AI/direct SSRF-safe crawling, SQLite FTS5 BM25 + coverage + diversity RAG cache, `current_time`, allowlisted `read_file`, interactive `ApprovalManager` + `POST /api/approvals/{id}`, `GET/PATCH /api/tools`, SQLite `tool_calls` audit log, date-anchored grounding prompt).
- **Upcoming:** C3 (Open WebUI toolkit loader), C4 (Agent Skills), C5 (MCP client + `/v1` OpenAI-compatible API + presets/settings API), C6 (hardening), Phase B (React + Vite Web UI matching `docs/reference/openwebui.png` layout).

## Project Structure

The repository root corresponds to `agent-core/` in PLAN.md section 5:

```text
.
├── core/
│   ├── pyproject.toml
│   ├── src/core/
│   │   ├── main.py               # FastAPI app factory, lifespan, auth/CORS, C0 spike route
│   │   ├── config.py             # CORE_* Pydantic settings (default bind 127.0.0.1:7777)
│   │   ├── schemas.py            # Typed-parts message model & REST DTOs
│   │   ├── api/
│   │   │   ├── chat.py           # /api/health, /api/conversations, /messages (SSE), /runs/{id}/cancel
│   │   │   ├── models.py         # /api/models, /ps, /pull (SSE), /{name}/unload, DELETE /{name}
│   │   │   ├── tools.py          # placeholder (C2/C3)
│   │   │   ├── skills.py         # placeholder (C4)
│   │   │   ├── mcp.py            # placeholder (C5)
│   │   │   ├── settings.py       # placeholder (later)
│   │   │   └── openai_compat.py  # placeholder (C5)
│   │   ├── agent/
│   │   │   ├── events.py         # Run event schema + SSE formatter
│   │   │   ├── loop.py           # RunManager + agent loop skeleton (0 tools in C1)
│   │   │   ├── approvals.py      # ApprovalManager extension point (C2)
│   │   │   └── prompts.py        # System prompt assembly (extended in C4)
│   │   ├── llm/
│   │   │   ├── adapter.py        # Single Ollama-version-specific adapter module
│   │   │   ├── ollama.py         # Async httpx NDJSON streaming client (trust_env=False)
│   │   │   └── models.py         # Model manager + capability cache
│   │   ├── tools/
│   │   │   ├── base.py           # Unified Tool, ToolContext, ToolResult, ToolSource
│   │   │   ├── registry.py       # ToolRegistry extension point
│   │   │   ├── native.py         # placeholder (C2)
│   │   │   ├── owui_loader.py    # placeholder (C3)
│   │   │   ├── owui_schema.py    # placeholder (C3)
│   │   │   └── mcp_client.py     # placeholder (C5)
│   │   ├── skills/               # placeholder (C4)
│   │   ├── store/
│   │   │   ├── db.py             # Async SQLite connection manager + SQL migration runner
│   │   │   ├── migrations/       # Plain SQL migrations (001_init.sql)
│   │   │   └── repo.py           # Conversations, messages, FTS5 search, runs, presets
│   │   └── static/
│   │       └── spike.html        # C0 single-file HTML streaming spike
│   └── tests/                    # Unit, replay, and live Ollama tests
├── web/                          # Phase B React + Vite Web UI (placeholder)
├── tools/                        # Open WebUI-style Python toolkits (C3)
├── skills/                       # Agent Skills folders (C4)
├── data/                         # Gitignored runtime SQLite DB & uploads
├── docs/
│   ├── ollama-notes.md           # Local Ollama version & API probe findings
│   └── reference/openwebui.png   # Layout reference for Phase B Web UI
├── services/
│   └── searxng/                  # Local SearXNG Docker Compose (127.0.0.1:8888, JSON enabled)
└── mcp.json                      # MCP server config (C5)
```

## Setup & Run Commands

All Python commands run from `core/` using `uv`:

```bash
# Start local SearXNG (binds strictly to 127.0.0.1:8888)
docker compose -f services/searxng/docker-compose.yml up -d

# Install / sync dependencies
cd core && uv sync

# Run the Core server (binds to 127.0.0.1:7777 by default)
cd core && uv run uvicorn core.main:app --host 127.0.0.1 --port 7777 --reload

# Open the C0 streaming spike page in a browser:
# http://127.0.0.1:7777/
```

Configuration overrides via environment variables (`CORE_*`):
- `CORE_HOST` (default `127.0.0.1`)
- `CORE_PORT` (default `7777`)
- `CORE_OLLAMA_URL` (default `http://127.0.0.1:11434`)
- `CORE_SEARXNG_URL` (default `http://127.0.0.1:8888/search?format=json&q=<query>`; set empty `""` to disable and use DuckDuckGo fallback)
- `CORE_CRAWL4AI_URL` (optional self-hosted Crawl4AI base URL)
- `CORE_DEFAULT_MODEL` (default `suns3t:latest`)
- `CORE_DEFAULT_NUM_CTX` (default `4096`)
- `CORE_DEFAULT_KEEP_ALIVE` (default `10m`)
- `CORE_DB_PATH` (default `<repo_root>/data/agent_core.db`)
- `CORE_AUTH_TOKEN` (optional Bearer token)
- `CORE_CORS_ORIGINS` (JSON list of allowed origins; empty by default)

## Test & Lint Commands

```bash
# Run unit and replay tests (offline, deterministic)
cd core && uv run pytest

# Run live integration tests against local Ollama (http://127.0.0.1:11434)
cd core && RUN_LIVE_OLLAMA=1 uv run pytest tests/test_live_ollama.py -v

# Lint and format check with ruff
cd core && uv run ruff check src tests
cd core && uv run ruff format --check src tests
```

## Coding & Security Rules

1. **Bind locally:** Default bind host must remain `127.0.0.1`.
2. **Validate all inputs:** Use Pydantic v2 models with strict validation (`extra="forbid"` on request DTOs).
3. **Never log message content at INFO level:** Only log IDs, model names, statuses, token counts, and durations.
4. **Isolate Ollama quirks:** Keep all Ollama version-specific behavior (`think`, `capabilities`, `context_length`, chunk/usage parsing) in `core/src/core/llm/adapter.py`.
5. **Local HTTP proxy safety:** `OllamaClient` uses `httpx.AsyncClient(trust_env=False)` so local calls to `127.0.0.1:11434` bypass system proxy env vars.
6. **External project APIs:** Other local/remote project APIs will plug into the Core via the unified `Tool` interface (`tools/` Open WebUI toolkits in C3, `skills/` in C4, or `mcp.json` Streamable HTTP / stdio MCP servers in C5). Do not hardcode external project APIs into the core loop.
