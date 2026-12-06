# Local Agent Core and Web UI: Build Plan

A self-hosted, Open WebUI-style stack for Ollama on a ThinkPad T480 running Omarchy. Prepared 5 December 2026.

## 1. Goal

Build one local server, the **Core**, that owns chat, history, agents, tools, skills and model management. It talks to Ollama on localhost and serves the Web UI from the same origin. The TUI, the desktop app and your other apps become thin clients of the Core later.

Tools follow the **Open WebUI Python toolkit format**, so community toolkits drop in. Skills follow the **Agent Skills** open standard (SKILL.md folders). External tool servers plug in over **MCP**.

**Out of scope for now:** multi-user accounts, cloud hosting, RAG and vector search, image generation, voice.

## 2. Architecture

```
Ollama :11434  (model server, CPU only)
      ^
      |  HTTP, NDJSON stream
+-----+-------------------------------------------------+
| CORE  127.0.0.1:7777   (FastAPI, one process)         |
|  api/     REST + SSE + OpenAI-compatible endpoint      |
|  agent/   run loop, approvals, cancel                  |
|  llm/     Ollama client + model manager                |
|  tools/   registry + adapters                          |
|  skills/  Agent Skills discovery and runtime           |
|  store/   SQLite: chats, messages, settings            |
|  static/  built Web UI (same origin, no CORS)          |
+---+-----------+-------------+-------------+-----------+
    |           |             |             |
  Web UI       TUI      Desktop app    Your other apps
```

Every tool source is normalized into one registry, so the agent loop never cares where a tool came from.

| Source | What it is | Phase |
| --- | --- | --- |
| Native | Python functions registered with a decorator | C2 |
| Open WebUI toolkits | One .py file with a Tools class, loaded from tools/ | C3 |
| Skills | SKILL.md folders, exposed through load\_skill and friends | C4 |
| MCP servers | External processes or URLs listed in mcp.json | C5 |

## 3. Standards we follow

| Standard | Used for | Status |
| --- | --- | --- |
| Ollama native API | LLM backend: /api/chat, /api/tags, /api/show, /api/ps, /api/pull | Known; check against your installed version |
| OpenAI Chat Completions format | Tool schema shape (name, description, JSON Schema parameters) and the external /v1 endpoint | Known |
| JSON Schema | Tool parameters and Valves forms | Known |
| Open WebUI Tools | Python toolkit file format | Checked against current Open WebUI docs |
| MCP (Model Context Protocol) | Client for external tool servers over stdio and Streamable HTTP | Checked against the official Python SDK docs |
| Agent Skills (agentskills.io) | SKILL.md format and progressive disclosure | Checked against the published spec |
| Server-Sent Events | Streaming runs to browsers and other clients | Known |

Anything marked **verify** below comes from memory, not from a page I just read. Confirm it before depending on it.

## 4. Stack decisions

**Core:** Python 3.12 or newer, FastAPI with uvicorn, httpx for async streaming, pydantic v2, SQLite via aiosqlite with plain SQL migrations, PyYAML for frontmatter, the official **mcp** SDK, anyio, and uv for environments. Python is the right call because Open WebUI toolkits are Python and can be imported into the same process.

**Web UI:** Svelte 5 with Vite, built to static files that the Core serves. Markdown with marked, DOMPurify and highlight.js. No heavy component library. React with Vite is a fine alternative if you know it better.

**Dev loop:** run the Core with uvicorn reload, run vite dev with a proxy to port 7777. **Deploy:** a systemd user service on Omarchy.

## 5. Repo layout

```
agent-core/
  core/
    pyproject.toml
    src/core/
      main.py  config.py
      api/      chat.py models.py tools.py skills.py mcp.py
                settings.py openai_compat.py
      agent/    loop.py events.py approvals.py prompts.py
      llm/      ollama.py models.py
      tools/    registry.py base.py native.py
                owui_loader.py owui_schema.py mcp_client.py
      skills/   discovery.py parser.py runtime.py
      store/    db.py migrations/ repo.py
    tests/
  web/          Svelte app
  tools/        your Open WebUI-style toolkits, one .py each
  skills/       Agent Skills folders
  data/         gitignored: SQLite db, uploads
  mcp.json      MCP server list
  AGENTS.md     notes for coding agents working in this repo
```

## 6. Message model (the heart of the design)

Messages are lists of typed **parts**. The UI can render every part type from day one, and tools slot in later without a schema change.

- **Roles:** system, user, assistant, tool.
- **Part types:** text, thinking, tool\_call (id, name, arguments, status), tool\_result (call\_id, ok, content), status (description, done), citation (title, source, snippet), file (name, mime, ref), error.
- **Message fields:** id, conversation\_id, parent\_id (enables edit-and-fork branching), role, parts, model, usage, created\_at.

Conversion to Ollama happens at the edge: text parts become content, tool\_call parts become message.tool\_calls, tool\_result parts become role tool messages with tool\_name. Thinking parts are stored and shown but not re-sent by default (a setting).

```json
{"id":"m_01","role":"assistant","model":"qwen3:4b",
 "parts":[
  {"type":"tool_call","id":"c1","name":"current_time","arguments":{"timezone":"Africa/Johannesburg"},"status":"done"},
  {"type":"tool_result","call_id":"c1","ok":true,"content":"2026-12-05T14:02:11+02:00"},
  {"type":"text","text":"It is 14:02 in Johannesburg."}],
 "usage":{"tokens_per_sec":6.2}}
```

## 7. Agent run loop

```python
async def run(conv, user_msg, preset, emit, cancel):
    history = store.load_thread(conv, user_msg)
    tools = registry.enabled_for(preset)
    for step in range(preset.max_steps):
        msg = new_assistant_message()
        async for chunk in ollama.chat_stream(
                preset.model, to_ollama(history), tools=schemas(tools),
                options=preset.options, think=preset.think):
            emit_text_and_thinking_deltas(chunk)
            collect_tool_calls(chunk, msg)
            if cancel.is_set():
                raise Cancelled
        emit(usage_event(chunk))      # eval_count / eval_duration
        store.save(msg)
        if not msg.tool_calls:
            break
        for call in msg.tool_calls:
            tool = registry.get(call.name) or unknown_tool_error(call)
            if tool.requires_approval and not await approvals.ask(call):
                result = denied()
            else:
                result = await run_with_timeout(tool, call.args, ctx)
            tool_msg = tool_result_message(call, result)
            store.save(tool_msg)
            history += [msg, tool_msg]
            emit(tool_result_event(call, result))
    emit(run_end_event())
```

Rules for the loop:

- **Step cap:** default 6 steps per run, configurable per preset.
- **Cancel:** cancel the asyncio task and close the upstream httpx stream. Verify that CPU use drops when you press stop.
- **Bad tool calls:** if the model calls an unknown tool or sends invalid arguments, return an error result that lists the valid tool names, and allow one retry.
- **Tool limits:** per-tool timeout, and a cap on result size with a visible truncation marker.
- **One generation at a time:** queue runs, because the CPU can only serve one model well. Show a queued and a model-loading state.
- **Tokens per second:** compute from the final chunk, eval\_count divided by eval\_duration in nanoseconds.
- **Thinking:** only send the think option to models that support it. Detect this from /api/show capabilities (verify on your Ollama version).

## 8. Tool system

### 8.1 Unified tool interface

Each registered tool has: id, name, description, parameters (JSON Schema), source (native, owui, mcp, skill), enabled, requires\_approval, and an async run(args, ctx). The ctx object gives the tool an emit function for UI events, an ask function for user interaction, the stub user dict, the conversation id, the message history and its valves.

### 8.2 Native tools

A decorator turns a typed, documented Python function into a tool using the same schema generator as the toolkit loader. Ship two built-ins so the UI has something to show on day one: current\_time and read\_file (restricted to an allowlisted folder).

### 8.3 Open WebUI toolkit compatibility

What the current Open WebUI docs confirm:

- A toolkit is **one Python file** with a top-level docstring holding metadata, and a class named **Tools**. Optional inner classes **Valves** and **UserValves** are pydantic models for settings.
- Methods on Tools are the tools. The docs recommend **async def**. A blocking method stalls the whole worker, so we run any sync method in a worker thread, and recommend anyio.to\_thread for blocking work inside async tools.
- Type hints are required for good results. Nested types such as list\[tuple\[str, int\]\] are supported and are used to build the JSON schema.
- Parameter descriptions are read **only from reST lines** of the form :param name: description. Google-style Args blocks are ignored and end up in the tool description instead. We copy this behavior exactly so toolkits behave the same.
- Special arguments are injected by name: ****user**** (a dict with user info, including UserValves under its valves key), ****event\_emitter**** and ****event\_call**** (the second is for user interaction), and ****oauth\_token****.
- Event emitter payloads: **status** with description, done and hidden; **message** with content, appended to the chat; **citation** for sources.
- A requirements line in the metadata docstring makes Open WebUI pip-install packages into its own process. Its docs warn that this freezes the UI and can break dependencies.
- Toolkits **execute arbitrary Python**. Open WebUI shows a security warning for this, and so do we.

Our loader design:

1. Read the file and parse the metadata docstring (title, author, version, license, requirements, description).
2. Compute the file’s SHA-256. A toolkit stays **disabled until you enable it**, and a changed hash disables it again.
3. Import the module, instantiate Tools, then instantiate Valves and UserValves.
4. Inspect public methods (names not starting with an underscore). Skip parameters whose names start with two underscores when building the schema. A parameter is required when it has no default.
5. Build the JSON schema from type hints with pydantic, and take descriptions from the docstring: first paragraph for the tool, :param lines for arguments.
6. At call time, inject the special arguments the method declares. Unsupported ones are passed as None.
7. Map emitted events to our message parts: status becomes a status part, message appends to the assistant text, citation becomes a citation part. **event\_call** opens an approval or input dialog.
8. Persist Valves per toolkit in the database. The UI renders forms from the Valves JSON schema and masks fields that look like secrets.
9. Watch the tools/ folder and hot-reload. Show load errors with a traceback in the UI.
10. If two toolkits expose the same method name, prefix both with their toolkit id.

**Verify (phase 2 extras):** the other injected arguments Open WebUI offers (**metadata**, **messages**, **files**, **model**, **request**, **id**), further event types such as notifications, and the exact payloads for **event\_call** prompts.

**Requirements policy:** phase C3 loads only toolkits whose requirements are already installed, and tells you what to install. Phase C6 adds isolation: each toolkit with requirements runs in a worker subprocess in its own uv-managed environment, talking to the Core over a small RPC channel.

**Conformance suite:** collect five to ten real community toolkits and keep them as test fixtures. A toolkit that loads in Open WebUI should load here.

### 8.4 Small-model safeguards

A 2B to 4B model on a CPU is shaky at tool calling. Cap the number of enabled tools per preset (aim for eight or fewer), write clear docstrings, keep a retry path for bad calls, and add keyword-based tool pre-selection when the registry grows. Test with at least one 1.7B model and one 4B model.

## 9. Skills (Agent Skills standard)

A skill is a folder whose name matches the name field inside its SKILL.md.

```
skills/summarize-notes/
  SKILL.md        required: YAML frontmatter + instructions
  scripts/        optional: small single-purpose scripts
  references/     optional: extra docs loaded on demand
  assets/         optional: templates, data files
```

**Frontmatter:** name and description are required. license, compatibility and metadata (string keys to string values) are optional. allowed-tools is an optional, space-separated string and is marked **experimental** in the spec.

**Validation (from the spec):** name uses lowercase letters, digits and single hyphens, no leading hyphen, no consecutive hyphens, at most 64 characters (verify the limit), and must match the folder name. description is 1 to 1024 characters. Add the reference validator (skills-ref validate) to CI.

**Progressive disclosure, as the spec describes it:**

1. **Startup:** load only name and description for every skill, roughly 100 tokens each. Inject them into the system prompt as an XML-escaped list so skill text cannot inject prompt markup.
2. **Activation:** when a task matches, the full SKILL.md body is loaded. The spec recommends under 5000 tokens and under 500 lines.
3. **On demand:** files under scripts/, references/ and assets/ are read only when needed. Keep references one level deep.

**Tools the Core exposes for skills:**

| Tool | What it does | Approval |
| --- | --- | --- |
| load\_skill(name) | Returns the SKILL.md body | No |
| read\_skill\_resource(name, path) | Reads a file inside the skill folder, path-traversal checked | No |
| run\_skill\_script(name, path, args) | Runs a script with the skill folder as working directory, timeout and output cap | **Yes** |

**Notes:** treat allowed-tools as a hint only, our own approval policy still applies. Small models activate skills unreliably, so the UI also lets you activate one manually with a slash command such as /summarize-notes. Skill discovery reads ./skills plus any extra directories you list in settings.

## 10. MCP integration

Use the official **mcp** Python SDK as a client. It supports stdio and Streamable HTTP; per its docs, Streamable HTTP is superseding the older SSE transport for HTTP use.

- **Config:** mcp.json lists servers, either a command with args and env (stdio) or a url (HTTP). See Appendix C.
- **Lifecycle:** start lazily on first use, reconnect on failure, and show status in the UI.
- **Registry mapping:** call tools/list, then register each tool as server\_\_tool with its inputSchema as the parameter schema. Calls go through tools/call.
- **Safety:** stdio servers are subprocesses running as you, so each server has an enable switch and an approval policy (always ask, ask for writes, never ask).
- **Later:** MCP resources and prompts, and exposing the Core’s own tools as an MCP server.

## 11. API surface

| Method and path | Purpose |
| --- | --- |
| GET /api/health | Core and Ollama status and versions |
| GET, POST /api/conversations | List with search, create |
| GET, PATCH, DELETE /api/conversations/{id} | Read thread, rename, delete |
| POST /api/conversations/{id}/messages | Send a message and start a run; the response is an SSE stream |
| POST /api/runs/{id}/cancel | Stop a run |
| POST /api/approvals/{id} | Answer an approval or input request |
| GET /api/models | Installed models with size, capabilities, loaded state |
| POST /api/models/pull | Pull a model, streams progress |
| DELETE /api/models/{name} | Delete a model |
| POST /api/models/{name}/unload | Unload from RAM |
| GET /api/tools, PATCH /api/tools/{id} | List tools, enable, set approval policy |
| GET, PUT /api/toolkits/{id}/valves | Read and write Valves and UserValves with their JSON Schema |
| POST /api/toolkits | Upload or create a toolkit file |
| GET /api/skills, POST /api/skills/{name}/activate | List, activate manually |
| GET, PUT /api/mcp | Server list, status, restart |
| GET, PUT /api/presets | Agent presets |
| GET, PUT /api/settings | Global defaults |
| POST /v1/chat/completions, GET /v1/models | OpenAI-compatible endpoint for your other apps |

**Run stream events (SSE):**

| Event | Data |
| --- | --- |
| run.start | run id, model, preset |
| message.delta | text chunk |
| thinking.delta | reasoning chunk |
| tool.call | id, name, arguments |
| tool.status | id, description, done |
| tool.result | id, ok, content |
| citation | title, source, snippet |
| approval.request | id, kind, tool, arguments |
| usage | tokens, tokens per second, load time |
| message.done | message id |
| error | code, message |
| run.end | status: done, cancelled, error |

Because the send endpoint is a POST, browsers read the stream with fetch and a stream reader, not EventSource.

**OpenAI-compatible endpoint:** a plain model name passes straight through to Ollama. A name like agent:default runs the full server-side loop with that preset and returns only the final text, streamed. Your other apps point at http://127.0.0.1:7777/v1 with any API key string.

**Auth and CORS:** bind to 127.0.0.1. Add an optional bearer token setting. Allow cross-origin requests only from an explicit list, because the Web UI is same-origin.

## 12. Data model (SQLite)

```sql
CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT, preset_id TEXT,
  created_at INTEGER, updated_at INTEGER, archived INTEGER DEFAULT 0);
CREATE TABLE messages (id TEXT PRIMARY KEY, conversation_id TEXT, parent_id TEXT,
  role TEXT, parts TEXT, model TEXT, usage TEXT, created_at INTEGER);
CREATE TABLE runs (id TEXT PRIMARY KEY, conversation_id TEXT, status TEXT,
  started_at INTEGER, ended_at INTEGER, steps INTEGER, error TEXT);
CREATE TABLE tool_calls (id TEXT PRIMARY KEY, run_id TEXT, message_id TEXT,
  name TEXT, source TEXT, arguments TEXT, result TEXT, ok INTEGER,
  approved_by TEXT, duration_ms INTEGER);
CREATE TABLE presets (id TEXT PRIMARY KEY, name TEXT, config TEXT);
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE toolkit_state (toolkit_id TEXT PRIMARY KEY, enabled INTEGER,
  source_sha256 TEXT, valves TEXT, user_valves TEXT);
```

parts, usage, arguments, result, config and valves hold JSON text. Add a full-text index on message text for conversation search.

## 13. Agent presets

A preset is a saved configuration: name, model, system prompt, options (temperature, num\_ctx, num\_thread, think, keep\_alive), allowed tools (ids or patterns), enabled skills, enabled MCP servers, max\_steps and approval policy. Ship one default preset. The Web UI edits presets, and the OpenAI-compatible endpoint exposes them as agent:name.

## 14. Web UI plan

**Layout:** left sidebar with conversation list and search; main chat pane; right drawer with tabs for Settings, Tools, Skills, MCP and Models.

**Message rendering (built in phase W1, before any real tool exists):** every part type has a component.

- text: sanitized Markdown with code highlighting and copy buttons
- thinking: collapsed block, expandable
- tool\_call and tool\_result: a card showing name, arguments, status, duration and result, collapsible
- status: small progress chip that updates in place
- citation: numbered source chips
- error: inline notice with a retry button
- approval.request: a modal showing the exact tool call with Approve, Deny and Always allow for this tool

**Streaming client:** a small module that POSTs, reads the response stream, parses SSE frames into typed events, and updates a message store. Stop calls the cancel endpoint and aborts the fetch.

**Core controls:** model picker with loaded indicator, per-chat system prompt, temperature, context size, threads, keep-alive, think toggle, tokens-per-second readout.

**Tools-ready panels (stubbed in W1, filled in W3):** the Tools tab lists tools by source with enable switches and approval policy; the Valves editor renders a form from JSON Schema; the Skills tab lists skills with validation status and manual activate; the MCP tab shows server status.

**Other features:** edit a message and fork a branch, regenerate, conversation search, export to Markdown, command palette (Ctrl+K), light and dark themes using CSS variables, keyboard-friendly layout.

**Security rules:** sanitize all rendered Markdown with DOMPurify, never render model output as raw HTML, never put tokens in URLs, and show the full arguments of any tool call that needs approval.

## 15. Milestones

### Phase A: Core

**C0. Spike (one evening).** Stream a chat from Ollama through a FastAPI route to a one-file HTML page. Done when text appears token by token and stop cancels it.

**C1. Core chat.** Config, Ollama client, SQLite store, conversations and messages API, run stream with the event schema, cancel, models API (list, pull, delete, ps, unload), health. Done when:

- curl drives a full conversation and the history persists across restarts
- stop cuts generation and CPU use drops
- pulling a model streams progress

**C2. Tool runtime.** Registry, unified interface, agent loop, approvals, built-in current\_time and read\_file. Done when a 4B model calls current\_time, the result appears as parts in the stream, and a denied approval is handled cleanly.

**C3. Open WebUI toolkit loader.** Loader, schema generation, special-argument injection, event mapping, Valves persistence, hot reload, SHA-256 trust gate, conformance fixtures. Done when your own toolkit (Appendix A) and at least three community toolkits load and run.

**C4. Skills.** Discovery, parser, validator, system-prompt injection, load\_skill, read\_skill\_resource, run\_skill\_script with approval. Done when the example skill (Appendix B) activates and its script runs only after approval.

**C5. MCP client and OpenAI-compatible endpoint.** stdio and HTTP servers from mcp.json, tool mapping, /v1 chat and models, presets, optional bearer token. Done when a filesystem MCP server tool works from chat and another app can chat through /v1.

**C6. Hardening.** Worker-subprocess isolation for toolkits with requirements, optional bubblewrap sandbox for scripts and shell tools, resource limits, structured logging, systemd user service, test suite and CI. Done when a misbehaving toolkit cannot freeze the Core or read outside its allowed folders.

### Phase B: Web UI

**W1. Chat shell.** Sidebar, chat pane, streaming client, all message-part components, model picker, stop, tokens per second. Done when every part type renders from recorded fixture streams.

**W2. Controls.** Settings drawer, presets editor, model manager with pull progress, system prompt, conversation search, export.

**W3. Tools, skills, MCP panels.** Tool list and switches, Valves forms, approval modal, skill list and manual activation, MCP status. Done when you can install and configure a toolkit entirely from the UI.

**W4. Polish.** Branching and regenerate, command palette, themes, error states, empty states, packaging into the Core’s static folder.

### Phase C: later

TUI client (Textual), desktop wrapper (PWA first, then Tauri), MCP server mode, RAG, and a sandboxed shell tool.

## 16. T480 performance rules

- Keep one model loaded and set keep\_alive so the first token is not always slow.
- Default num\_ctx to 4096 and make trimming or summarizing of old turns a planned feature, not an afterthought.
- Stream everything, and show model-loading and queued states.
- Run Ollama and the Core as services, but keep the Web UI build static so it costs no RAM beyond the browser tab.
- Benchmark each model on the same prompt and record tokens per second in the UI over time.

## 17. Security model

- Bind to 127.0.0.1. Add a token before any LAN exposure, and prefer an SSH tunnel or Tailscale to opening ports.
- Toolkits, skill scripts and stdio MCP servers are code running as your user. Everything is disabled until you enable it, hashes are pinned, and approvals show exact arguments.
- Tool results, fetched pages and skill text are **untrusted input**. Label them as tool output, never let them grant permissions, and never auto-run scripts because a tool result said so.
- File tools use an allowlist of folders with path-traversal checks. A shell tool, if added, always requires approval.
- Log every tool call with arguments, result size, approval and duration.

## 18. Testing

- Unit tests for the schema generator, docstring parser, frontmatter validator and event mapper.
- Replay tests: a fake Ollama server that streams recorded NDJSON, including tool calls and cancellation.
- Conformance fixtures: real Open WebUI toolkits and the skills-ref validator.
- End-to-end: scripted run through the SSE stream with a tiny real model.
- UI: component tests for each message part and one browser test of send, stream, stop.

## 19. Risks and open questions

- **Open WebUI’s format can change.** Pin the behaviors you rely on in conformance tests and re-check the docs each quarter.
- **Small models and tools.** Expect failures. Decide early whether to add a prompt-based tool-calling fallback for models without native tool support.
- **In-process toolkits.** Fast and compatible, but a bad toolkit can block or crash the Core until C6 isolation lands.
- **Ollama API drift.** Thinking, capabilities and context-length settings changed across versions. Wrap them in one adapter module.
- **Open question:** one SQLite writer is fine for one user. Decide before any multi-user work.

## Appendix A: Example Open WebUI-style toolkit

Save as tools/notes\_tools.py.

```python
"""
title: Notes Tools
author: you
version: 0.1.0
license: MIT
description: Small example toolkit
"""
import datetime
from pathlib import Path

import anyio
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        notes_dir: str = Field('~/notes', description='Folder containing notes')

    def __init__(self):
        self.valves = self.Valves()

    async def current_time(self, timezone: str = 'UTC', __event_emitter__=None) -> str:
        """
        Get the current date and time.
        :param timezone: IANA timezone name, for example Africa/Johannesburg
        :return: ISO 8601 timestamp
        """
        from zoneinfo import ZoneInfo
        if __event_emitter__:
            await __event_emitter__({'type': 'status',
                'data': {'description': 'Checking the clock', 'done': False}})
        now = datetime.datetime.now(ZoneInfo(timezone))
        if __event_emitter__:
            await __event_emitter__({'type': 'status',
                'data': {'description': 'Done', 'done': True}})
        return now.isoformat()

    async def search_notes(self, query: str, __user__: dict = {}) -> str:
        """
        Find note files whose text contains the query.
        :param query: Text to look for
        :return: Matching file names, one per line
        """
        root = Path(self.valves.notes_dir).expanduser()

        def scan() -> list[str]:
            return [p.name for p in root.glob('*.md')
                    if query.lower() in p.read_text(errors='ignore').lower()]

        hits = await anyio.to_thread.run_sync(scan)
        return '\n'.join(hits) or 'No matches'
```

## Appendix B: Example SKILL.md

Save as skills/summarize-notes/SKILL.md.

```markdown
---
name: summarize-notes
description: Summarize the user's markdown notes into a short digest. Use when the user asks for a recap, digest or summary of their notes.
license: MIT
metadata:
  author: you
  version: '1.0'
---

# Summarize notes

1. Call search_notes with a keyword from the request, or list recent notes.
2. Read the matching notes.
3. Write a digest: three to five bullets, then one line of open questions.

## Gotchas

- Notes may contain private details. Do not quote more than a sentence.
- If search_notes returns no matches, say so instead of guessing.
```

## Appendix C: mcp.json and test commands

```json
{
  "servers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/you/notes"]
    },
    "remote": { "url": "http://127.0.0.1:8000/mcp" }
  }
}
```

```bash
# health
curl http://127.0.0.1:7777/api/health

# start a conversation and stream a run
curl -N -X POST http://127.0.0.1:7777/api/conversations/CONV_ID/messages \
  -H 'Content-Type: application/json' \
  -d '{"text":"What time is it in Johannesburg?","preset":"default"}'

# OpenAI-compatible, plain model pass-through
curl http://127.0.0.1:7777/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer local' \
  -d '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"Hi"}]}'
```
