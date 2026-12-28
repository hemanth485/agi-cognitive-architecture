"""Tool-using agent: an LLM backend driving the safety-gated ToolRegistry.

This is the structured-tool-calling counterpart of the text-parsing
``agi_core.llm.ReActLoop`` (Yao et al., 2023).  The loop is the standard
one every provider documents:

1. send the conversation plus tool definitions to the backend,
2. if the model requests tool calls, execute them *here* — through
   ``ToolRegistry.call``, so risk gating, safety checks, validation and
   the audit log all still apply — and append the results as
   ``role="tool"`` messages,
3. repeat until the model answers without tool calls, or a budget
   (turns / tool calls) is exhausted.

The model only ever *requests* calls; it cannot execute anything, bypass
approval for high-risk tools, or invent a tool that is not registered.
Unknown tools, missing arguments and tool exceptions are fed back to the
model as error results (data, not crashes), so it can correct itself.

Any backend works:

* a :class:`~agi_core.llm_backend.ChatBackend` (mock, OpenAI-compatible,
  Anthropic, Ollama), or
* a legacy ``agi_core.llm.LLMBackend`` with only ``complete()`` — it is
  wrapped by :class:`LegacyCompleteBackend`, which parses the existing
  ``Action: tool(args)`` / ``Final: answer`` convention.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .llm import LLMBackend
from .llm_backend import (ChatBackend, ChatMessage, ChatResponse,
                          LLMBackendError, ToolCallRequest, ToolDefinition,
                          Usage)
from .tools import ToolRegistry

__all__ = [
    "AgentRunResult",
    "LegacyCompleteBackend",
    "ToolAgent",
    "ToolExecution",
    "tool_definitions_from_registry",
]

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful assistant inside a research agent scaffold. "
    "Use the provided tools when they would help; do not invent tool "
    "results. When you have enough information, answer directly."
)

# approval_callback(tool_name, arguments, risk) -> bool
ApprovalCallback = Callable[[str, Mapping[str, Any], float], bool]


@dataclass(frozen=True)
class ToolExecution:
    """Record of one executed (or refused) tool call."""

    call_id: str
    name: str
    arguments: Mapping[str, Any]
    ok: bool
    result: Any = None
    error: str = ""

    def to_dict(self) -> dict:
        return {"call_id": self.call_id, "name": self.name,
                "arguments": dict(self.arguments), "ok": self.ok,
                "result": self.result, "error": self.error}


@dataclass
class AgentRunResult:
    """Outcome of :meth:`ToolAgent.run`, with a full inspectable trace."""

    answer: Optional[str]
    finish_reason: str            # final|max_steps|max_tool_calls|
                                  # empty_response|backend_error
    messages: list = field(default_factory=list)    # list[ChatMessage]
    executions: list = field(default_factory=list)  # list[ToolExecution]
    steps: int = 0                # backend turns taken
    usage: Usage = field(default_factory=Usage)
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.finish_reason == "final" and self.answer is not None

    def to_dict(self) -> dict:
        return {"answer": self.answer, "finish_reason": self.finish_reason,
                "steps": self.steps, "error": self.error,
                "usage": {"prompt_tokens": self.usage.prompt_tokens,
                          "completion_tokens": self.usage.completion_tokens,
                          "total_tokens": self.usage.total_tokens},
                "executions": [e.to_dict() for e in self.executions],
                "messages": [m.to_dict() for m in self.messages]}


def tool_definitions_from_registry(
        registry: ToolRegistry,
        schemas: Optional[Mapping[str, Mapping]] = None) -> list:
    """Advertise registry tools to a model as JSON-Schema definitions.

    The registry only records required argument *names*, so derived
    schemas type each argument as unconstrained and allow additional
    properties (a tool may accept optional arguments the registry does
    not record).  Pass ``schemas={tool_name: json_schema}`` to advertise
    precise types for tools you care about; execution-time validation
    and safety gating are unaffected either way.
    """
    schemas = schemas or {}
    definitions = []
    for info in registry.describe():
        if info["name"] in schemas:
            parameters = dict(schemas[info["name"]])
        else:
            parameters = {
                "type": "object",
                "properties": {arg: {} for arg in info["required_args"]},
                "required": list(info["required_args"]),
                "additionalProperties": True,
            }
        definitions.append(ToolDefinition(info["name"], info["description"],
                                          parameters))
    return definitions


class LegacyCompleteBackend(ChatBackend):
    """Adapt a legacy ``complete(prompt, system)`` backend to chat+tools.

    The conversation is flattened to text and the reply parsed with the
    existing ReAct convention: ``Action: name(args)`` lines become tool
    calls (``args`` may be a JSON object, or a bare value when the tool
    takes a single required argument), ``Final: ...`` or any other text
    becomes the answer.  This lets ``MockBackend``/``EchoBackend`` and
    user backends written against the original interface drive
    :class:`ToolAgent` unchanged.
    """

    name = "legacy-complete"

    def __init__(self, backend: LLMBackend):
        self.backend = backend
        self.model = getattr(backend, "name", "legacy")
        self._counter = 0

    def chat(self, messages: Sequence[ChatMessage],
             tools: Optional[Sequence[ToolDefinition]] = None, *,
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None) -> ChatResponse:
        tools = list(tools or ())
        system = "\n\n".join(m.content for m in messages
                              if m.role == "system" and m.content)
        lines = []
        if tools:
            lines.append("Available tools:")
            for tool in tools:
                required = tool.parameters.get("required", [])
                lines.append(f"- {tool.name}({', '.join(required)}): "
                             f"{tool.description}")
            lines.append("Reply 'Action: name(args)' to call a tool, or "
                         "'Final: answer' when done.")
        for message in messages:
            if message.role == "system":
                continue
            if message.role == "tool":
                label = "Observation"
            elif message.role == "assistant":
                label = "Assistant"
            else:
                label = "Task" if not lines or lines[-1].startswith("-") \
                    else "User"
            if message.content:
                lines.append(f"{label}: {message.content}")
            for call in message.tool_calls:
                lines.append(f"Action: {call.name}"
                             f"({json.dumps(dict(call.arguments))})")
        response = self.backend.complete("\n".join(lines), system=system)
        return self._parse(response.text, tools, response.model,
                           response.tokens_used)

    def _parse(self, text, tools, model, tokens):
        by_name = {t.name: t for t in tools}
        calls, answer_lines = [], []
        for line in (text or "").strip().splitlines():
            stripped = line.strip()
            action = re.match(r"Action:\s*([A-Za-z0-9_-]+)\s*\((.*)\)\s*$",
                              stripped)
            if action and action.group(1) in by_name:
                self._counter += 1
                calls.append(ToolCallRequest(
                    f"legacy-call-{self._counter}", action.group(1),
                    self._parse_args(action.group(2),
                                     by_name[action.group(1)])))
            elif stripped.startswith("Final:"):
                answer_lines.append(stripped[len("Final:"):].strip())
            elif stripped:
                answer_lines.append(stripped)
        if calls:
            return ChatResponse("\n".join(answer_lines), tuple(calls),
                                model or self.model, "tool_calls",
                                Usage(0, 0, tokens or 0))
        return ChatResponse("\n".join(answer_lines), (), model or self.model,
                            "stop", Usage(0, 0, tokens or 0))

    @staticmethod
    def _parse_args(raw: str, tool: ToolDefinition) -> dict:
        raw = raw.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        required = list(tool.parameters.get("required", []))
        if len(required) == 1:
            value = parsed if parsed is not None else raw.strip("'\"")
            return {required[0]: value}
        return {"input": raw.strip("'\"")}


def _as_chat_backend(backend):
    if isinstance(backend, ChatBackend) or hasattr(backend, "chat"):
        return backend
    if hasattr(backend, "complete"):
        return LegacyCompleteBackend(backend)
    raise TypeError("backend must provide chat() or complete()")


class ToolAgent:
    """Run a task with an LLM backend + ToolRegistry until a final answer.

    Parameters
    ----------
    backend: ChatBackend, or legacy LLMBackend (auto-wrapped).
    registry: tools the model may request; execution always goes through
        ``registry.call`` (validation, risk gate, safety, audit log).
    max_steps: maximum backend turns.
    max_tool_calls: maximum tool executions; once spent, the model gets
        one last turn with no tools offered so it can still answer.
    approved_tools: tool names pre-approved for high-risk execution.
    approval_callback: ``(name, arguments, risk) -> bool`` consulted for
        high-risk tools not in ``approved_tools``.  Without either, the
        registry refuses high-risk calls and the model sees the refusal.
    schemas: optional precise JSON Schemas per tool name (see
        :func:`tool_definitions_from_registry`).
    max_tool_result_chars: tool results are truncated to this length
        before being fed back, bounding context growth.
    """

    def __init__(self, backend, registry: ToolRegistry, *,
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                 max_steps: int = 8, max_tool_calls: int = 16,
                 approved_tools: Sequence[str] = (),
                 approval_callback: Optional[ApprovalCallback] = None,
                 schemas: Optional[Mapping[str, Mapping]] = None,
                 max_tool_result_chars: int = 4000,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1")
        if max_tool_result_chars < 64:
            raise ValueError("max_tool_result_chars must be >= 64")
        self.backend = _as_chat_backend(backend)
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.approved_tools = frozenset(approved_tools)
        self.approval_callback = approval_callback
        self.schemas = schemas
        self.max_tool_result_chars = max_tool_result_chars
        self.temperature = temperature
        self.max_tokens = max_tokens

    # -- internals ---------------------------------------------------------

    def _approved(self, call: ToolCallRequest) -> bool:
        if call.name in self.approved_tools:
            return True
        tool = self.registry.tools.get(call.name)
        risk = tool.risk if tool is not None else 1.0
        if risk < 0.7:
            return False  # registry only demands approval at risk >= 0.7
        if self.approval_callback is None:
            return False
        try:
            return bool(self.approval_callback(call.name,
                                               dict(call.arguments), risk))
        except Exception:
            return False  # a broken approver must never approve by accident

    def _execute(self, call: ToolCallRequest) -> ToolExecution:
        outcome = self.registry.call(call.name, dict(call.arguments),
                                     approved=self._approved(call))
        return ToolExecution(call.id, call.name, dict(call.arguments),
                             outcome.ok, outcome.result, outcome.error)

    def _result_message(self, execution: ToolExecution) -> ChatMessage:
        if execution.ok:
            payload = {"ok": True, "result": execution.result}
        else:
            payload = {"ok": False, "error": execution.error}
        content = json.dumps(payload, default=str)
        if len(content) > self.max_tool_result_chars:
            content = (content[:self.max_tool_result_chars]
                       + "...[truncated]")
        call = ToolCallRequest(execution.call_id, execution.name,
                               execution.arguments)
        return ChatMessage.tool_result(call, content,
                                       is_error=not execution.ok)

    # -- main loop ----------------------------------------------------------

    def run(self, task: str) -> AgentRunResult:
        if not task or not task.strip():
            raise ValueError("task must be non-empty")
        definitions = tool_definitions_from_registry(self.registry,
                                                     self.schemas)
        messages: list = []
        if self.system_prompt:
            messages.append(ChatMessage.system(self.system_prompt))
        messages.append(ChatMessage.user(task))
        executions: list = []
        executed = 0  # real executions; refused-for-budget ones don't count
        usage = Usage()
        seen_call_ids: set = set()

        for step in range(1, self.max_steps + 1):
            budget_spent = executed >= self.max_tool_calls
            try:
                response = self.backend.chat(
                    list(messages),
                    tools=[] if budget_spent else definitions,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens)
            except LLMBackendError as exc:
                return AgentRunResult(None, "backend_error", messages,
                                      executions, step - 1, usage, str(exc))
            usage = usage + response.usage

            if not response.tool_calls:
                answer = response.text.strip()
                if not answer:
                    return AgentRunResult(None, "empty_response", messages,
                                          executions, step, usage)
                messages.append(ChatMessage.assistant(response.text))
                return AgentRunResult(answer, "final", messages, executions,
                                      step, usage)

            if budget_spent:
                # Model requested tools after the budget was spent and
                # none were offered: stop rather than execute them.
                return AgentRunResult(None, "max_tool_calls", messages,
                                      executions, step, usage)

            calls = []
            for call in response.tool_calls:
                call_id = call.id or f"call-{len(executions) + len(calls) + 1}"
                if call_id in seen_call_ids:  # providers should not, but
                    call_id = f"{call_id}-{len(seen_call_ids) + 1}"
                seen_call_ids.add(call_id)
                calls.append(ToolCallRequest(call_id, call.name,
                                             call.arguments))
            messages.append(ChatMessage.assistant(response.text, tuple(calls)))

            for call in calls:
                if executed >= self.max_tool_calls:
                    # Remaining requests in this batch are not executed;
                    # answer each with an error so the transcript stays
                    # valid for providers that require a result per call.
                    execution = ToolExecution(
                        call.id, call.name, dict(call.arguments), False,
                        error="tool-call budget exhausted")
                else:
                    execution = self._execute(call)
                    executed += 1
                executions.append(execution)
                messages.append(self._result_message(execution))

        return AgentRunResult(None, "max_steps", messages, executions,
                              self.max_steps, usage)
