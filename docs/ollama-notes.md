# Ollama API Notes (Probed on Local Machine)

Probed on **2026-12-05** on ThinkPad T480 (16 GB RAM, CPU-only, Arch Linux / Omarchy).

## Version

- `ollama --version`: `ollama version is 0.40.7`
- `GET http://127.0.0.1:11434/api/version`: `{"version":"0.40.7"}`

## Installed Models at Probe Time

| Name | Family | Params | Quant | Size on Disk | Context Length | Capabilities |
| --- | --- | --- | --- | --- | --- | --- |
| `suns3t:latest` | `qwen3` | 1.72B | `Q4_K_M` | 1.11 GB | 40,960 | `completion`, `tools`, `thinking` |
| `hf.co/bartowski/mlabonne_Qwen3-1.7B-abliterated-GGUF:Q4_K_M` | `qwen3` | 1.72B | `Q4_K_M` | 1.11 GB | 40,960 | `completion`, `tools`, `thinking` |
| `llama3.2:1b` | `llama` | 1.2B | `Q8_0` | 1.32 GB | 131,072 | `completion`, `tools` |

Note: `suns3t:latest` shares the same digest (`8bdb8f2a9d2a...`) as `hf.co/bartowski/mlabonne_Qwen3-1.7B-abliterated-GGUF:Q4_K_M`.
Also note that model names can contain `/` and `:` (e.g. Hugging Face refs), so HTTP routes accepting a model name must use path parameters (`{name:path}`) rather than single-segment parameters.

## Version-Specific Behaviors Handled in `core.llm.adapter`

All Ollama-version-specific logic is isolated in `core/src/core/llm/adapter.py`.

### 1. Capabilities & Context Length

- `GET /api/tags` in Ollama 0.40.7 already returns:
  - `capabilities`: e.g. `["completion", "tools", "thinking"]` or `["completion", "tools"]`
  - `details.context_length`: integer (e.g. `40960`, `131072`)
  - `details.embedding_length`, `details.runner`
- `POST /api/show` also returns:
  - `capabilities`: same list of capability strings
  - `thinking`: `{"values": [true], "default": true}` for `suns3t:latest` vs `{"values": [false], "default": false}` for `llama3.2:1b`
  - `model_info`: architecture-prefixed context length key `<arch>.context_length` (e.g. `qwen3.context_length: 40960`, `llama.context_length: 131072`).
- **Adapter rule**: Read `capabilities` from `/api/show` (falling back to `/api/tags`). Read `context_length` from `details.context_length` if present, otherwise search `model_info` for `*.context_length`.

### 2. `think` Option Behavior

Probed directly against `POST /api/chat`:

- **`llama3.2:1b` (no `thinking` capability)** with `"think": true`:
  - Ollama returns HTTP 400 error: `{"error":"\"llama3.2:1b\" does not support thinking"}`.
  - **Adapter rule**: Never send `think` to models that do not advertise `"thinking"` in `capabilities` (or whose `thinking.values` only contains `false`).
- **`suns3t:latest` (`thinking` capability, `thinking: {"values": [true], "default": true}`)** with `"think": true`:
  - Streams NDJSON chunks with `message.thinking` tokens first, then `message.content` tokens:
    ```json
    {"model":"suns3t:latest","created_at":"...","message":{"role":"assistant","content":"","thinking":"Okay"},"done":false}
    ```
- **`suns3t:latest`** with `"think": false`:
  - Accepted without error, and Ollama stops populating `message.thinking`, emitting tokens into `message.content` instead.
  - Because `suns3t:latest`'s Go template unconditionally appends `<think>\n` before assistant generation (not gated on `$.Think`), the model still produces reasoning text inside `content` when `think=false`. This matches `/api/show` reporting `"thinking": {"values": [true], "default": true}`.
  - **Adapter rule**:
    - When `think` is `None` (auto): omit `think` so Ollama uses the model's default (`true` for `suns3t:latest`, `false` for `llama3.2:1b`).
    - When `think` is `True`: send `"think": true` only if the model supports thinking (`"thinking"` in capabilities); otherwise omit it.
    - When `think` is `False`: send `"think": false` only if the model supports thinking (or `False in thinking.values`); omit it for non-thinking models so we never trigger an unsupported-thinking error.

### 3. Streaming Chunks, Usage, and Tokens/sec

Final NDJSON chunk from `POST /api/chat` (`"done": true`):

```json
{
  "model": "suns3t:latest",
  "created_at": "2026-12-05T09:48:51.623729465Z",
  "message": {"role": "assistant", "content": ""},
  "done": true,
  "done_reason": "length",
  "total_duration": 8216514454,
  "load_duration": 4651525224,
  "prompt_eval_count": 12,
  "prompt_eval_cached_count": 0,
  "prompt_eval_duration": 918719000,
  "eval_count": 20,
  "eval_duration": 2644265000
}
```

- All `*_duration` fields are in **nanoseconds**.
- `tokens_per_sec = eval_count / (eval_duration / 1e9)` (when `eval_count > 0` and `eval_duration > 0`).
- Observed throughput on T480 CPU with `suns3t:latest` (`num_ctx=4096`): ~7.5–10.4 tokens/sec (cold load ~4.65s; warm load ~4.5ms).
- Ollama 0.40.7 also reports `prompt_eval_cached_count`.

### 4. Loaded Models (`/api/ps`) and Unloading

- `GET /api/ps` returns `{"models": [...]}` where each loaded entry includes `name`, `model`, `size` (RAM bytes; ~1.63 GB for `suns3t:latest` at `num_ctx=4096`), `size_vram` (`0` on CPU-only), `context_length`, `expires_at`, and `runner` (`llamacpp`).
- Unloading a model works via `POST /api/chat` with `{"model": "<name>", "messages": [], "keep_alive": 0}`:
  - Immediately returns `{"model": "...", "message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "unload"}`.
  - Subsequent `GET /api/ps` returns `{"models": []}`.

### 5. Local Proxy Bypass Note

- On machines where `HTTP_PROXY` / `http_proxy` environment variables are set, HTTP clients that honor env proxies may route `127.0.0.1:11434` through the proxy and fail.
- `OllamaClient` initializes `httpx.AsyncClient(trust_env=False)` so calls to local Ollama always connect directly.
