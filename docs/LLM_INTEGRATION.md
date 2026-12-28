# LLM integration

Provider-agnostic LLM access with structured tool calling, layered on top
of the original interface without breaking it:

| Layer | Module | What it does |
| --- | --- | --- |
| Legacy interface | `agi_core.llm` | `complete(prompt, system) -> LLMResponse`, `MockBackend`, text-parsing `ReActLoop` |
| Chat backends | `agi_core.llm_backend` | Role messages, JSON-Schema tool definitions, structured tool-call requests, usage reporting |
| Tool agent | `agi_core.tool_agent` | Drives a backend + the safety-gated `ToolRegistry` until a final answer |

No vendor SDKs and no third-party dependencies: HTTP backends use only
`urllib` from the standard library. The model never executes anything —
it only *requests* tool calls, which `ToolAgent` runs through
`ToolRegistry.call`, so validation, risk gating, safety checks and the
audit log all still apply.

## Offline quickstart (default)

Everything runs with no network and no API key via the deterministic
`MockChatBackend`:

```bash
PYTHONPATH=src python3 examples/tool_agent_demo.py
```

```python
from agi_core.llm_backend import MockChatBackend, ToolCallRequest
from agi_core.tool_agent import ToolAgent
from agi_core.tools import ToolRegistry, default_tools

backend = MockChatBackend(script=[
    [ToolCallRequest("", "calculator", {"expression": "6 * 7"})],
    "The answer is 42.",
])
result = ToolAgent(backend, default_tools(ToolRegistry())).run("compute 6*7")
print(result.answer, result.finish_reason)   # The answer is 42. final
print(result.executions[0].result)           # 42
```

`MockChatBackend` also accepts keyword `rules`, a `handler(messages,
tools)` callable for stateful fakes, and `strict=True` to fail loudly if
an agent loops past the script. Every call is recorded in `backend.calls`.

## Using a real provider

Configuration comes from the environment — **never commit API keys**.
With nothing set, `backend_from_env()` returns the offline mock, so tests
and demos cannot accidentally call a paid API.

| Variable | Meaning |
| --- | --- |
| `AGI_LLM_PROVIDER` | `mock` (default), `openai`, `openai-compatible`, `anthropic`, `ollama` |
| `AGI_LLM_MODEL` | Model name; required for HTTP providers (no default is guessed) |
| `AGI_LLM_BASE_URL` | Override the provider's default base URL |
| `AGI_LLM_API_KEY` | Key value, from the environment only |
| `AGI_LLM_API_KEY_ENV` | Name of another variable holding the key |
| `AGI_LLM_TIMEOUT` | Request timeout in seconds (default 60) |
| `AGI_LLM_MAX_RETRIES` | Retries on HTTP 429/5xx (default 2; `0` disables) |

Examples (set keys in your shell/secret manager, not in files):

```bash
# OpenAI (key read from OPENAI_API_KEY)
AGI_LLM_PROVIDER=openai AGI_LLM_MODEL=<model> \
  PYTHONPATH=src python3 examples/tool_agent_demo.py --from-env

# Anthropic (key read from ANTHROPIC_API_KEY)
AGI_LLM_PROVIDER=anthropic AGI_LLM_MODEL=<model> \
  PYTHONPATH=src python3 examples/tool_agent_demo.py --from-env

# Local Ollama — no key; pull the model first: ollama pull <model>
AGI_LLM_PROVIDER=ollama AGI_LLM_MODEL=<pulled-model> \
  PYTHONPATH=src python3 examples/tool_agent_demo.py --from-env

# Any OpenAI-compatible endpoint (hosted gateway or local runtime)
AGI_LLM_PROVIDER=openai-compatible AGI_LLM_MODEL=<model> \
  AGI_LLM_BASE_URL=https://<host>/v1 \
  PYTHONPATH=src python3 examples/tool_agent_demo.py --from-env
```

Or construct a backend directly:

```python
from agi_core.llm_backend import OpenAICompatibleBackend  # key from env
backend = OpenAICompatibleBackend("<model>")              # OPENAI_API_KEY
```

Safety rails built in: keys are refused over plain HTTP to non-loopback
hosts, credentials embedded in `base_url` are rejected, and keys never
appear in `repr()`, `backend.describe()`, or error messages.

### Provider shapes

- **OpenAI-compatible** — `POST {base_url}/chat/completions`; tools are
  `{"type": "function", "function": {...}}`, replies carry
  `message.tool_calls` (arguments as a JSON *string*, parsed and
  validated before anything executes), results go back as
  `role="tool"` messages. This is the de-facto shape many hosted and
  local runtimes implement.
- **Anthropic** — `POST {base_url}/v1/messages` with `x-api-key` and
  `anthropic-version` headers; tools use `input_schema`, replies carry
  `tool_use` content blocks, results go back as `tool_result` blocks
  (parallel results share one user message, errors set `is_error`).
- **Ollama** — native `POST {base_url}/api/chat` on a local server
  (default `http://localhost:11434`), `stream: false`, no key.

## The tool agent

```python
from agi_core.llm_backend import backend_from_env
from agi_core.tool_agent import ToolAgent
from agi_core.tools import Tool, ToolRegistry, default_tools

registry = default_tools(ToolRegistry())          # calculator + echo
registry.register(Tool("word_count", "Count words in a text",
                       lambda text: len(text.split()), ("text",)))

agent = ToolAgent(
    backend_from_env(), registry,
    max_steps=8,            # backend turns
    max_tool_calls=16,      # tool executions; then one tool-free turn
    approval_callback=lambda name, args, risk: False,  # high-risk gate
)
result = agent.run("How many words in 'general intelligence needs tools'?")
```

`result` (`AgentRunResult`) carries `answer`, `finish_reason`
(`final`, `max_steps`, `max_tool_calls`, `empty_response`,
`backend_error`), the full message transcript, per-call `executions`,
aggregated token `usage`, and a JSON-friendly `to_dict()`.

Behaviour worth knowing:

- **High-risk tools** (`risk >= 0.7`) execute only if named in
  `approved_tools` or approved by `approval_callback(name, args, risk)`.
  Otherwise the registry refuses and the model sees the refusal. A
  callback that raises counts as a refusal.
- **Errors are data.** Unknown tools, missing arguments and tool
  exceptions are fed back as error results so the model can correct
  itself instead of crashing the run.
- **Budgets are hard.** Tool requests beyond `max_tool_calls` are not
  executed; each still gets an error result so the transcript stays
  valid for providers that require one result per call.
- **Results are bounded.** Tool output is JSON-encoded and truncated to
  `max_tool_result_chars` (default 4000) before re-entering the context.
- **Schemas.** The registry records only required argument names, so
  derived tool schemas leave argument types unconstrained. Pass precise
  JSON Schemas via `ToolAgent(..., schemas={"calculator": {...}})` when
  you want the model constrained; execution-time checks are unaffected.
- **Legacy backends work.** A backend with only `complete()` (e.g.
  `agi_core.llm.MockBackend`) is auto-wrapped: tools are advertised in
  the prompt and `Action: name(args)` / `Final: answer` replies are
  parsed into structured calls. Conversely, every chat backend
  implements `complete()`, so the existing `ReActLoop` can drive it.

## Writing a custom backend

Subclass `ChatBackend` and implement `chat(messages, tools=None, *,
temperature=None, max_tokens=None) -> ChatResponse`. Return
`ToolCallRequest(id, name, arguments_dict)` items in
`ChatResponse.tool_calls` to request tools; return text with no tool
calls to finish. For HTTP providers, subclassing the existing backends
and injecting a `transport(url, headers, payload, timeout) -> dict`
callable is also how the test suite exercises them offline.

## Limitations

- No streaming responses yet; each turn is one request/response.
- Tool calls in one turn execute sequentially, in request order
  (deterministic and audit-friendly; parallelise inside a tool if needed).
- Retrying a generation request (429/5xx) can in principle double-bill
  if a provider processed a request whose response was lost; set
  `max_retries=0` / `AGI_LLM_MAX_RETRIES=0` if that matters more.
- Derived tool schemas cannot express argument types (see above), and
  provider-specific features (structured outputs, reasoning traces,
  server-side tools) are intentionally not exposed.

## References

- Yao et al. (2023), ReAct — interleaved reasoning and acting.
  https://arxiv.org/abs/2210.03629 (see also `docs/RESEARCH.md`)
- OpenAI function/tool calling guide (Chat Completions shape):
  https://developers.openai.com/api/docs/guides/function-calling?api-mode=chat&site_locale=en
