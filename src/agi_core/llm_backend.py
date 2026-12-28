"""Provider-agnostic LLM chat backends with structured tool calling.

This module extends the original, deliberately tiny interface in
:mod:`agi_core.llm` (``complete(prompt, system) -> LLMResponse``) with a
chat-shaped interface that modern providers share:

* messages with ``system`` / ``user`` / ``assistant`` / ``tool`` roles,
* tool definitions described by JSON Schema,
* structured tool-call requests returned by the model, and
* token-usage reporting.

Design rules
------------
* **No vendor SDKs, no third-party dependencies.**  HTTP backends use only
  :mod:`urllib` from the standard library, so the scaffold stays runnable
  anywhere Python runs.
* **No API keys in code.**  Keys are read from environment variables (or
  passed in by the caller at runtime).  They are never included in
  ``repr`` output, ``describe()`` output, or error messages, and a key is
  refused over plain HTTP to a non-loopback host.
* **Offline by default.**  :class:`MockChatBackend` is deterministic and
  needs no network, which keeps tests and demos reproducible.  It is also
  the default returned by :func:`backend_from_env`.
* **Backwards compatible.**  Every backend here subclasses the original
  ``agi_core.llm.LLMBackend`` and implements ``complete()`` on top of
  ``chat()``, so existing code (e.g. ``ReActLoop``) keeps working.

Providers
---------
``OpenAICompatibleBackend``
    The ``POST /v1/chat/completions`` shape implemented by OpenAI and by
    many hosted/local runtimes (point ``base_url`` at the provider).
``AnthropicBackend``
    The ``POST /v1/messages`` shape: ``tool_use`` / ``tool_result``
    content blocks instead of ``tool_calls`` / ``role="tool"`` messages.
``OllamaBackend``
    A local Ollama server's native ``POST /api/chat`` endpoint; no key
    is needed for a local server.

The model never executes tools itself: it only *requests* calls.  Running
them (through the safety-gated ``ToolRegistry``) is the job of
:mod:`agi_core.tool_agent`.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .llm import LLMBackend, LLMResponse

__all__ = [
    "AnthropicBackend",
    "ChatBackend",
    "ChatMessage",
    "ChatResponse",
    "ConfigurationError",
    "LLMBackendError",
    "MockChatBackend",
    "OllamaBackend",
    "OpenAICompatibleBackend",
    "ResponseFormatError",
    "ToolCallRequest",
    "ToolDefinition",
    "TransportError",
    "Usage",
    "backend_from_env",
]

_ROLES = ("system", "user", "assistant", "tool")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

# A transport takes (url, headers, JSON payload, timeout seconds) and
# returns the decoded JSON response object.  Tests inject fakes, so no
# test ever touches the network.
Transport = Callable[[str, Mapping[str, str], Mapping[str, Any], float],
                     Mapping[str, Any]]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class LLMBackendError(Exception):
    """Base class for all backend failures."""


class ConfigurationError(LLMBackendError):
    """The backend is misconfigured (missing key/model, unsafe URL, ...)."""


class TransportError(LLMBackendError):
    """The HTTP request failed.  ``status`` is None for network errors."""

    def __init__(self, message: str, status: Optional[int] = None,
                 retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class ResponseFormatError(LLMBackendError):
    """The provider returned JSON we cannot interpret safely."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCallRequest:
    """One structured tool call requested by the model (not yet executed)."""

    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.arguments, Mapping):
            raise TypeError("tool-call arguments must be a mapping")
        # Freeze a private copy so callers cannot mutate the request.
        object.__setattr__(self, "arguments", dict(self.arguments))


@dataclass(frozen=True)
class ChatMessage:
    """One message in a chat conversation.

    ``tool_calls`` is set on assistant messages that request tool calls;
    ``tool_call_id`` (and ``is_error``) on ``role="tool"`` result messages.
    """

    role: str
    content: str = ""
    tool_calls: tuple = ()          # tuple[ToolCallRequest, ...]
    tool_call_id: Optional[str] = None
    name: Optional[str] = None      # tool name, for role="tool"
    is_error: bool = False

    def __post_init__(self):
        if self.role not in _ROLES:
            raise ValueError(f"role must be one of {_ROLES}, got {self.role!r}")
        if not isinstance(self.content, str):
            raise TypeError("message content must be a string")
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("role='tool' messages require tool_call_id")

    @classmethod
    def system(cls, content: str) -> "ChatMessage":
        return cls("system", content)

    @classmethod
    def user(cls, content: str) -> "ChatMessage":
        return cls("user", content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: Sequence = ()) -> "ChatMessage":
        return cls("assistant", content, tuple(tool_calls))

    @classmethod
    def tool_result(cls, call: ToolCallRequest, content: str,
                    is_error: bool = False) -> "ChatMessage":
        return cls("tool", content, tool_call_id=call.id, name=call.name,
                   is_error=is_error)

    def to_dict(self) -> dict:
        out = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {"id": c.id, "name": c.name, "arguments": dict(c.arguments)}
                for c in self.tool_calls
            ]
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
        if self.name:
            out["name"] = self.name
        if self.is_error:
            out["is_error"] = True
        return out


@dataclass(frozen=True)
class ToolDefinition:
    """A tool advertised to the model: name, description, JSON Schema."""

    name: str
    description: str
    parameters: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}})

    def __post_init__(self):
        if not _TOOL_NAME_RE.match(self.name or ""):
            raise ValueError(
                f"tool name {self.name!r} must match [A-Za-z0-9_-]+ "
                "(provider constraint)")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a JSON Schema mapping")
        object.__setattr__(self, "parameters",
                           copy.deepcopy(dict(self.parameters)))

    def to_openai(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": copy.deepcopy(dict(self.parameters))}}

    def to_anthropic(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": copy.deepcopy(dict(self.parameters))}


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.prompt_tokens + other.prompt_tokens,
                     self.completion_tokens + other.completion_tokens,
                     self.total_tokens + other.total_tokens)


@dataclass(frozen=True)
class ChatResponse:
    """A model turn: text and/or structured tool-call requests."""

    text: str = ""
    tool_calls: tuple = ()          # tuple[ToolCallRequest, ...]
    model: str = "mock"
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))


# ---------------------------------------------------------------------------
# Backend base
# ---------------------------------------------------------------------------

class ChatBackend(LLMBackend):
    """Chat-shaped backend; ``complete()`` is provided for compatibility."""

    name = "chat-base"
    model = "mock"

    def chat(self, messages: Sequence[ChatMessage],
             tools: Optional[Sequence[ToolDefinition]] = None, *,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResponse:
        raise NotImplementedError

    def complete(self, prompt: str, system: str = "") -> LLMResponse:
        """Legacy interface from ``agi_core.llm`` (text in, text out)."""
        messages = []
        if system:
            messages.append(ChatMessage.system(system))
        messages.append(ChatMessage.user(prompt))
        response = self.chat(messages)
        return LLMResponse(response.text, response.model,
                           response.usage.total_tokens)

    def describe(self) -> dict:
        """Safe-to-log description: never includes credentials."""
        return {"provider": self.name, "model": self.model}


def _validate_sampling(temperature, max_tokens):
    if temperature is not None and not (0.0 <= temperature <= 2.0):
        raise ConfigurationError("temperature must be between 0 and 2")
    if max_tokens is not None and max_tokens <= 0:
        raise ConfigurationError("max_tokens must be positive")


# ---------------------------------------------------------------------------
# Offline mock backend
# ---------------------------------------------------------------------------

class MockChatBackend(ChatBackend):
    """Deterministic, offline backend for tests and demos.

    Responses are chosen in this order:

    1. the next item of ``script`` (a string, a :class:`ChatResponse`, a
       :class:`ToolCallRequest`, a list of tool calls, or a dict with
       ``text`` / ``tool_calls`` keys),
    2. ``handler(messages, tools)`` if given (same return shapes),
    3. the first ``rules`` entry whose keyword appears in the last user
       message (case-insensitive),
    4. ``default``.

    Every call is recorded in ``calls`` for assertions.  With
    ``strict=True`` an exhausted script raises instead of falling through,
    which catches agents that loop more than the test expected.
    """

    name = "mock"

    def __init__(self, script: Sequence = (), rules: Optional[Mapping] = None,
                 handler: Optional[Callable] = None,
                 default: str = "I don't know yet.",
                 model: str = "mock", strict: bool = False):
        self._script = list(script)
        self.rules = dict(rules or {})
        self.handler = handler
        self.default = default
        self.model = model
        self.strict = strict
        self.calls: list = []
        self._call_counter = 0

    def chat(self, messages: Sequence[ChatMessage],
             tools: Optional[Sequence[ToolDefinition]] = None, *,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResponse:
        _validate_sampling(temperature, max_tokens)
        messages = list(messages)
        self.calls.append({"messages": list(messages),
                           "tools": list(tools or ()),
                           "temperature": temperature,
                           "max_tokens": max_tokens})
        if self._script:
            return self._coerce(self._script.pop(0))
        if self.strict:
            raise LLMBackendError("MockChatBackend script exhausted")
        if self.handler is not None:
            return self._coerce(self.handler(messages, list(tools or ())))
        last_user = next((m.content for m in reversed(messages)
                          if m.role == "user"), "")
        for keyword, reply in self.rules.items():
            if keyword.lower() in last_user.lower():
                return self._coerce(reply)
        return self._coerce(self.default)

    def _coerce(self, item) -> ChatResponse:
        if isinstance(item, ChatResponse):
            return item
        if isinstance(item, ToolCallRequest):
            item = [item]
        if isinstance(item, (list, tuple)):
            calls = []
            for call in item:
                if not isinstance(call, ToolCallRequest):
                    raise TypeError(f"scripted tool call must be "
                                    f"ToolCallRequest, got {type(call).__name__}")
                calls.append(self._with_id(call))
            return ChatResponse("", tuple(calls), self.model, "tool_calls")
        if isinstance(item, Mapping):
            calls = tuple(self._with_id(c) for c in item.get("tool_calls", ()))
            return ChatResponse(str(item.get("text", "")), calls, self.model,
                                "tool_calls" if calls else "stop")
        return ChatResponse(str(item), (), self.model, "stop")

    def _with_id(self, call: ToolCallRequest) -> ToolCallRequest:
        if call.id:
            return call
        self._call_counter += 1
        return ToolCallRequest(f"mock-call-{self._call_counter}",
                               call.name, call.arguments)


# ---------------------------------------------------------------------------
# HTTP plumbing shared by the real providers
# ---------------------------------------------------------------------------

def _default_transport(url, headers, payload, timeout):
    """POST JSON with urllib; raise TransportError without leaking secrets."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    for key, value in headers.items():
        request.add_header(key, value)
    host = urllib.parse.urlparse(url).hostname or url
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        for value in headers.values():          # never echo credentials
            if len(value) >= 8:
                detail = detail.replace(value, "[redacted]")
        raise TransportError(f"HTTP {exc.code} from {host}: {detail.strip()}",
                             status=exc.code,
                             retryable=exc.code in _RETRYABLE_STATUSES) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise TransportError(f"request to {host} failed: {exc}") from None
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        raise ResponseFormatError(
            f"{host} returned non-JSON response") from None
    if not isinstance(decoded, dict):
        raise ResponseFormatError(f"{host} returned a non-object JSON response")
    return decoded


class _HttpChatBackend(ChatBackend):
    """Common config/validation/retry logic for HTTP providers."""

    def __init__(self, *, model, base_url, api_key=None, api_key_env=None,
                 require_key=False, timeout=60.0, max_retries=2,
                 transport=None, sleeper=time.sleep, extra_headers=None):
        if not model or not str(model).strip():
            raise ConfigurationError(
                "a model name is required (set AGI_LLM_MODEL or pass model=)")
        self.model = str(model)
        self.base_url = self._validate_base_url(base_url)
        if api_key is None and api_key_env:
            api_key = os.environ.get(api_key_env) or None
        if require_key and not api_key:
            hint = f" (set {api_key_env})" if api_key_env else ""
            raise ConfigurationError(
                f"{self.name} backend needs an API key{hint}; "
                "keys are read from the environment, never hard-coded")
        host = urllib.parse.urlparse(self.base_url).hostname or ""
        scheme = urllib.parse.urlparse(self.base_url).scheme
        if api_key and scheme == "http" and host not in _LOOPBACK_HOSTS:
            raise ConfigurationError(
                "refusing to send an API key over plain HTTP to a "
                f"non-loopback host ({host}); use https://")
        self._api_key = api_key
        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise ConfigurationError("timeout must be positive")
        self.max_retries = int(max_retries)
        if self.max_retries < 0:
            raise ConfigurationError("max_retries must be >= 0")
        self._transport = transport or _default_transport
        self._sleeper = sleeper
        self._extra_headers = dict(extra_headers or {})

    @staticmethod
    def _validate_base_url(base_url):
        if not base_url:
            raise ConfigurationError("base_url is required")
        parsed = urllib.parse.urlparse(str(base_url).rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ConfigurationError(f"invalid base_url: {base_url!r}")
        if parsed.username or parsed.password:
            raise ConfigurationError(
                "base_url must not embed credentials; use an API-key "
                "environment variable instead")
        if parsed.query or parsed.fragment:
            raise ConfigurationError("base_url must not contain a query/fragment")
        return str(base_url).rstrip("/")

    def __repr__(self):  # key material is deliberately absent
        return (f"{type(self).__name__}(model={self.model!r}, "
                f"base_url={self.base_url!r}, "
                f"has_api_key={bool(self._api_key)})")

    def describe(self) -> dict:
        return {"provider": self.name, "model": self.model,
                "base_url": self.base_url,
                "has_api_key": bool(self._api_key)}

    def _post(self, path, headers, payload):
        """POST with bounded retries on 429/5xx (never on other errors).

        Note: retrying a generation request can in principle double-bill
        if the provider processed a request whose response was lost;
        pass ``max_retries=0`` if that matters more than resilience.
        """
        merged = {"Content-Type": "application/json", **self._extra_headers,
                  **headers}
        url = self.base_url + path
        attempt = 0
        while True:
            try:
                return self._transport(url, merged, payload, self.timeout)
            except TransportError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                self._sleeper(min(2.0 ** attempt, 8.0))
                attempt += 1


def _parse_tool_arguments(raw, tool_name):
    """Provider arguments arrive as a JSON string (OpenAI) or dict."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise ResponseFormatError(
                f"tool call {tool_name!r} has non-JSON arguments; "
                "refusing to execute it") from None
        if not isinstance(parsed, dict):
            raise ResponseFormatError(
                f"tool call {tool_name!r} arguments are not a JSON object")
        return parsed
    raise ResponseFormatError(
        f"tool call {tool_name!r} has unsupported arguments type "
        f"{type(raw).__name__}")


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content-parts style responses
        parts = [p.get("text", "") for p in content
                 if isinstance(p, Mapping) and p.get("type") in (None, "text")]
        return "".join(parts)
    return str(content)


# ---------------------------------------------------------------------------
# OpenAI-compatible chat completions
# ---------------------------------------------------------------------------

class OpenAICompatibleBackend(_HttpChatBackend):
    """``POST {base_url}/chat/completions`` (OpenAI and compatible APIs).

    ``base_url`` should include the version prefix, e.g.
    ``https://api.openai.com/v1`` or ``http://localhost:11434/v1`` for a
    local runtime.  Set ``require_key=False`` for keyless local servers.
    """

    name = "openai-compatible"

    def __init__(self, model, base_url="https://api.openai.com/v1",
                 api_key=None, api_key_env="OPENAI_API_KEY",
                 require_key=True, **kwargs):
        super().__init__(model=model, base_url=base_url, api_key=api_key,
                         api_key_env=api_key_env, require_key=require_key,
                         **kwargs)

    def chat(self, messages: Sequence[ChatMessage],
             tools: Optional[Sequence[ToolDefinition]] = None, *,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResponse:
        _validate_sampling(temperature, max_tokens)
        payload: dict = {"model": self.model,
                         "messages": [self._serialize(m) for m in messages]}
        if tools:
            payload["tools"] = [t.to_openai() for t in tools]
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = self._post("/chat/completions", headers, payload)
        return self._parse(data)

    @staticmethod
    def _serialize(message: ChatMessage) -> dict:
        if message.role == "tool":
            out = {"role": "tool", "tool_call_id": message.tool_call_id,
                   "content": message.content}
            if message.name:
                out["name"] = message.name
            return out
        out = {"role": message.role, "content": message.content or None}
        if message.tool_calls:
            out["tool_calls"] = [{
                "id": c.id, "type": "function",
                "function": {"name": c.name,
                             "arguments": json.dumps(dict(c.arguments))},
            } for c in message.tool_calls]
        elif out["content"] is None:
            out["content"] = ""
        return out

    def _parse(self, data: Mapping) -> ChatResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ResponseFormatError("response has no choices")
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise ResponseFormatError("response choice has no message")
        calls = []
        for index, raw_call in enumerate(message.get("tool_calls") or ()):
            function = (raw_call.get("function") or {}) \
                if isinstance(raw_call, Mapping) else {}
            name = function.get("name")
            if not name:
                raise ResponseFormatError("tool call without a function name")
            calls.append(ToolCallRequest(
                str(raw_call.get("id") or f"call-{index + 1}"), str(name),
                _parse_tool_arguments(function.get("arguments"), name)))
        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        return ChatResponse(
            text=_content_to_text(message.get("content")),
            tool_calls=tuple(calls),
            model=str(data.get("model") or self.model),
            finish_reason=str(choice.get("finish_reason")
                              or ("tool_calls" if calls else "stop")),
            usage=Usage(prompt, completion,
                        int(usage.get("total_tokens") or prompt + completion)))


# ---------------------------------------------------------------------------
# Anthropic Messages API
# ---------------------------------------------------------------------------

class AnthropicBackend(_HttpChatBackend):
    """``POST {base_url}/v1/messages`` with tool_use/tool_result blocks."""

    name = "anthropic"

    def __init__(self, model, base_url="https://api.anthropic.com",
                 api_key=None, api_key_env="ANTHROPIC_API_KEY",
                 require_key=True, anthropic_version="2023-06-01",
                 default_max_tokens=1024, **kwargs):
        super().__init__(model=model, base_url=base_url, api_key=api_key,
                         api_key_env=api_key_env, require_key=require_key,
                         **kwargs)
        self.anthropic_version = anthropic_version
        self.default_max_tokens = default_max_tokens

    def chat(self, messages: Sequence[ChatMessage],
             tools: Optional[Sequence[ToolDefinition]] = None, *,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResponse:
        _validate_sampling(temperature, max_tokens)
        system, wire = self._serialize(messages)
        payload: dict = {"model": self.model, "messages": wire,
                         "max_tokens": max_tokens or self.default_max_tokens}
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [t.to_anthropic() for t in tools]
        if temperature is not None:
            payload["temperature"] = temperature
        headers = {"anthropic-version": self.anthropic_version}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        return self._parse(self._post("/v1/messages", headers, payload))

    @staticmethod
    def _serialize(messages):
        system_parts, wire = [], []
        for message in messages:
            if message.role == "system":
                system_parts.append(message.content)
            elif message.role == "tool":
                block = {"type": "tool_result",
                         "tool_use_id": message.tool_call_id,
                         "content": message.content}
                if message.is_error:
                    block["is_error"] = True
                # Parallel results must share one user message.
                if wire and wire[-1]["role"] == "user" and \
                        isinstance(wire[-1]["content"], list) and \
                        wire[-1]["content"] and \
                        wire[-1]["content"][0].get("type") == "tool_result":
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            elif message.tool_calls:
                blocks = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name,
                            "input": dict(c.arguments)}
                           for c in message.tool_calls]
                wire.append({"role": "assistant", "content": blocks})
            else:
                wire.append({"role": message.role,
                             "content": message.content})
        return "\n\n".join(p for p in system_parts if p), wire

    def _parse(self, data: Mapping) -> ChatResponse:
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ResponseFormatError("response has no content blocks")
        texts, calls = [], []
        for index, block in enumerate(blocks):
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "text":
                texts.append(str(block.get("text") or ""))
            elif block.get("type") == "tool_use":
                name = block.get("name")
                if not name:
                    raise ResponseFormatError("tool_use block without a name")
                calls.append(ToolCallRequest(
                    str(block.get("id") or f"call-{index + 1}"), str(name),
                    _parse_tool_arguments(block.get("input"), name)))
        usage = data.get("usage") or {}
        prompt = int(usage.get("input_tokens") or 0)
        completion = int(usage.get("output_tokens") or 0)
        return ChatResponse(
            text="".join(texts), tool_calls=tuple(calls),
            model=str(data.get("model") or self.model),
            finish_reason=str(data.get("stop_reason")
                              or ("tool_calls" if calls else "stop")),
            usage=Usage(prompt, completion, prompt + completion))


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------

class OllamaBackend(_HttpChatBackend):
    """Local Ollama server, native ``POST {base_url}/api/chat``.

    No API key is needed (or sent) for a local server; the model must
    already be pulled (``ollama pull <model>``).
    """

    name = "ollama"

    def __init__(self, model, base_url="http://localhost:11434", **kwargs):
        kwargs.setdefault("require_key", False)
        kwargs.setdefault("api_key_env", None)
        super().__init__(model=model, base_url=base_url, **kwargs)

    def chat(self, messages: Sequence[ChatMessage],
             tools: Optional[Sequence[ToolDefinition]] = None, *,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResponse:
        _validate_sampling(temperature, max_tokens)
        payload: dict = {"model": self.model, "stream": False,
                         "messages": [self._serialize(m) for m in messages]}
        if tools:
            payload["tools"] = [t.to_openai() for t in tools]
        options = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            payload["options"] = options
        headers = {}
        if self._api_key:  # only relevant for Ollama cloud endpoints
            headers["Authorization"] = f"Bearer {self._api_key}"
        return self._parse(self._post("/api/chat", headers, payload))

    @staticmethod
    def _serialize(message: ChatMessage) -> dict:
        out = {"role": message.role, "content": message.content}
        if message.tool_calls:
            out["tool_calls"] = [{"function": {
                "name": c.name, "arguments": dict(c.arguments)}}
                for c in message.tool_calls]
        if message.role == "tool" and message.name:
            out["tool_name"] = message.name
        return out

    def _parse(self, data: Mapping) -> ChatResponse:
        message = data.get("message")
        if not isinstance(message, Mapping):
            raise ResponseFormatError("response has no message")
        calls = []
        for index, raw_call in enumerate(message.get("tool_calls") or ()):
            function = (raw_call.get("function") or {}) \
                if isinstance(raw_call, Mapping) else {}
            name = function.get("name")
            if not name:
                raise ResponseFormatError("tool call without a function name")
            calls.append(ToolCallRequest(
                str(raw_call.get("id") or f"call-{index + 1}"), str(name),
                _parse_tool_arguments(function.get("arguments"), name)))
        prompt = int(data.get("prompt_eval_count") or 0)
        completion = int(data.get("eval_count") or 0)
        return ChatResponse(
            text=_content_to_text(message.get("content")),
            tool_calls=tuple(calls),
            model=str(data.get("model") or self.model),
            finish_reason=str(data.get("done_reason")
                              or ("tool_calls" if calls else "stop")),
            usage=Usage(prompt, completion, prompt + completion))


# ---------------------------------------------------------------------------
# Environment-based factory
# ---------------------------------------------------------------------------

_PROVIDERS = ("mock", "openai", "openai-compatible", "anthropic", "ollama")


def backend_from_env(env: Optional[Mapping] = None) -> ChatBackend:
    """Build a backend from ``AGI_LLM_*`` environment variables.

    =========================  ============================================
    ``AGI_LLM_PROVIDER``       mock (default) | openai | openai-compatible
                               | anthropic | ollama
    ``AGI_LLM_MODEL``          model name (required for HTTP providers)
    ``AGI_LLM_BASE_URL``       override the provider's default base URL
    ``AGI_LLM_API_KEY``        key value (environment only, never commit)
    ``AGI_LLM_API_KEY_ENV``    name of another variable holding the key
    ``AGI_LLM_TIMEOUT``        seconds (default 60)
    ``AGI_LLM_MAX_RETRIES``    retries on 429/5xx (default 2)
    =========================  ============================================

    With nothing set this returns the offline mock, so demos and tests
    never accidentally call a paid API.
    """
    env = os.environ if env is None else env
    provider = (env.get("AGI_LLM_PROVIDER") or "mock").strip().lower()
    if provider not in _PROVIDERS:
        raise ConfigurationError(
            f"AGI_LLM_PROVIDER must be one of {_PROVIDERS}, got {provider!r}")
    if provider == "mock":
        return MockChatBackend(model=env.get("AGI_LLM_MODEL") or "mock")

    model = env.get("AGI_LLM_MODEL") or ""
    base_url = env.get("AGI_LLM_BASE_URL") or None
    api_key = env.get("AGI_LLM_API_KEY") or None
    api_key_env = env.get("AGI_LLM_API_KEY_ENV") or None
    try:
        timeout = float(env.get("AGI_LLM_TIMEOUT") or 60.0)
        max_retries = int(env.get("AGI_LLM_MAX_RETRIES") or 2)
    except ValueError:
        raise ConfigurationError(
            "AGI_LLM_TIMEOUT / AGI_LLM_MAX_RETRIES must be numeric") from None
    common = {"timeout": timeout, "max_retries": max_retries}

    if provider in ("openai", "openai-compatible"):
        # Plain "openai" implies the hosted API and a required key;
        # "openai-compatible" may be a keyless local runtime.
        key_env = api_key_env or "OPENAI_API_KEY"
        return OpenAICompatibleBackend(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key or env.get(key_env) or None,
            api_key_env=key_env,
            require_key=(provider == "openai"),
            **common)
    if provider == "anthropic":
        key_env = api_key_env or "ANTHROPIC_API_KEY"
        return AnthropicBackend(
            model=model,
            base_url=base_url or "https://api.anthropic.com",
            api_key=api_key or env.get(key_env) or None,
            api_key_env=key_env,
            **common)
    return OllamaBackend(
        model=model, base_url=base_url or "http://localhost:11434",
        api_key=api_key, **common)
