"""Tests for llm_backend + tool_agent.  Fully offline: HTTP providers are
exercised through injected fake transports, never the network."""
import json

from agi_core.llm import MockBackend, ReActLoop
from agi_core.llm_backend import (
    AnthropicBackend, ChatMessage, ConfigurationError, LLMBackendError,
    MockChatBackend, OllamaBackend, OpenAICompatibleBackend,
    ResponseFormatError, ToolCallRequest, ToolDefinition, TransportError,
    backend_from_env)
from agi_core.tool_agent import ToolAgent, tool_definitions_from_registry
from agi_core.tools import Tool, ToolRegistry, default_tools

FAKE_KEY = "test-key-not-a-real-secret"
CALC = ToolDefinition("calculator", "Evaluate arithmetic",
                      {"type": "object",
                       "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]})


def assert_raises(exc_type, fn):
    try:
        fn()
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


class FakeTransport:
    """Records requests; returns queued responses or raises queued errors."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, payload, timeout):
        self.requests.append({"url": url, "headers": dict(headers),
                              "payload": payload, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---------------------------------------------------------------------------
# Mock backend + legacy compatibility
# ---------------------------------------------------------------------------

def test_mock_script_rules_and_complete_compat():
    backend = MockChatBackend(script=[
        [ToolCallRequest("", "calculator", {"expression": "6*7"})],
        "The answer is 42.",
    ], strict=True)
    first = backend.chat([ChatMessage.user("compute")], tools=[CALC])
    assert first.tool_calls[0].name == "calculator"
    assert first.tool_calls[0].id  # an id was generated
    assert first.finish_reason == "tool_calls"
    second = backend.chat([ChatMessage.user("compute")])
    assert second.text == "The answer is 42."
    assert_raises(LLMBackendError,
                  lambda: backend.chat([ChatMessage.user("again")]))

    rules = MockChatBackend(rules={"weather": "Sunny."})
    assert rules.chat([ChatMessage.user("Weather?")]).text == "Sunny."
    # Legacy complete() interface from agi_core.llm still works.
    legacy = rules.complete("weather please", system="be brief")
    assert legacy.text == "Sunny." and legacy.model == "mock"
    assert rules.calls[-1]["messages"][0].role == "system"


def test_mock_chat_backend_drives_existing_react_loop():
    registry = default_tools(ToolRegistry())
    backend = MockChatBackend(script=["Action: calculator(6*7)",
                                      "Final: 42"])
    out = ReActLoop(backend, registry).run("compute")
    assert out["answer"] == "42"
    assert out["trace"][0]["observation"] == "42"


# ---------------------------------------------------------------------------
# OpenAI-compatible backend
# ---------------------------------------------------------------------------

def test_openai_compatible_payload_and_tool_call_parsing():
    transport = FakeTransport({
        "model": "some-model",
        "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": "calculator",
                "arguments": "{\"expression\": \"6*7\"}"}}]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                  "total_tokens": 15},
    })
    backend = OpenAICompatibleBackend("some-model", api_key=FAKE_KEY,
                                      transport=transport)
    call = ToolCallRequest("call_0", "echo", {"text": "hi"})
    response = backend.chat(
        [ChatMessage.system("be brief"), ChatMessage.user("compute 6*7"),
         ChatMessage.assistant("", [call]),
         ChatMessage.tool_result(call, '{"ok": true, "result": "hi"}')],
        tools=[CALC], temperature=0.2)

    request = transport.requests[0]
    assert request["url"] == "https://api.openai.com/v1/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    payload = request["payload"]
    assert payload["temperature"] == 0.2
    assert payload["tools"][0]["function"]["name"] == "calculator"
    assert payload["messages"][2]["tool_calls"][0]["function"]["arguments"] \
        == '{"text": "hi"}'
    assert payload["messages"][3]["role"] == "tool"
    assert payload["messages"][3]["tool_call_id"] == "call_0"

    assert response.tool_calls[0].arguments == {"expression": "6*7"}
    assert response.usage.total_tokens == 15
    # The key never leaks into repr/describe output.
    assert FAKE_KEY not in repr(backend)
    assert FAKE_KEY not in json.dumps(backend.describe())


def test_openai_compatible_rejects_unsafe_or_incomplete_config():
    # Missing key (env var deliberately unset via a fresh name).
    assert_raises(ConfigurationError, lambda: OpenAICompatibleBackend(
        "m", api_key_env="AGI_TEST_UNSET_KEY_XYZ"))
    # Key over plain HTTP to a remote host.
    assert_raises(ConfigurationError, lambda: OpenAICompatibleBackend(
        "m", base_url="http://example.com/v1", api_key=FAKE_KEY))
    # Credentials embedded in the URL.
    assert_raises(ConfigurationError, lambda: OpenAICompatibleBackend(
        "m", base_url="https://user:pass@example.com/v1", api_key=FAKE_KEY))
    # Missing model.
    assert_raises(ConfigurationError, lambda: OpenAICompatibleBackend(
        "", api_key=FAKE_KEY))
    # ...but a keyless local server is fine.
    local = OpenAICompatibleBackend(
        "local-model", base_url="http://localhost:11434/v1",
        api_key_env="AGI_TEST_UNSET_KEY_XYZ", require_key=False)
    assert local.describe()["has_api_key"] is False


def test_malformed_tool_arguments_are_refused():
    transport = FakeTransport({"choices": [{"message": {
        "content": None, "tool_calls": [{"id": "c1", "function": {
            "name": "calculator", "arguments": "not json {"}}]}}]})
    backend = OpenAICompatibleBackend("m", api_key=FAKE_KEY,
                                      transport=transport)
    assert_raises(ResponseFormatError,
                  lambda: backend.chat([ChatMessage.user("x")], tools=[CALC]))


def test_retry_only_on_retryable_statuses():
    ok = {"choices": [{"finish_reason": "stop",
                       "message": {"content": "hello"}}]}
    transport = FakeTransport(
        TransportError("HTTP 429", status=429, retryable=True), ok)
    backend = OpenAICompatibleBackend("m", api_key=FAKE_KEY,
                                      transport=transport,
                                      sleeper=lambda _: None)
    assert backend.chat([ChatMessage.user("hi")]).text == "hello"
    assert len(transport.requests) == 2

    transport = FakeTransport(TransportError("HTTP 400", status=400))
    backend = OpenAICompatibleBackend("m", api_key=FAKE_KEY,
                                      transport=transport,
                                      sleeper=lambda _: None)
    assert_raises(TransportError,
                  lambda: backend.chat([ChatMessage.user("hi")]))
    assert len(transport.requests) == 1  # no retry on 400


# ---------------------------------------------------------------------------
# Anthropic + Ollama backends
# ---------------------------------------------------------------------------

def test_anthropic_payload_blocks_and_parsing():
    transport = FakeTransport({
        "model": "claude-test", "stop_reason": "tool_use",
        "content": [{"type": "text", "text": "Let me compute. "},
                    {"type": "tool_use", "id": "toolu_1",
                     "name": "calculator",
                     "input": {"expression": "6*7"}}],
        "usage": {"input_tokens": 20, "output_tokens": 8},
    })
    backend = AnthropicBackend("claude-test", api_key=FAKE_KEY,
                               transport=transport)
    call_a = ToolCallRequest("toolu_0", "echo", {"text": "a"})
    call_b = ToolCallRequest("toolu_9", "echo", {"text": "b"})
    response = backend.chat(
        [ChatMessage.system("be brief"), ChatMessage.user("compute"),
         ChatMessage.assistant("", [call_a, call_b]),
         ChatMessage.tool_result(call_a, "a"),
         ChatMessage.tool_result(call_b, "boom", is_error=True)],
        tools=[CALC])

    request = transport.requests[0]
    assert request["url"] == "https://api.anthropic.com/v1/messages"
    assert request["headers"]["x-api-key"] == FAKE_KEY
    assert request["headers"]["anthropic-version"]
    payload = request["payload"]
    assert payload["system"] == "be brief"
    assert payload["max_tokens"] > 0
    assert payload["tools"][0]["input_schema"]["required"] == ["expression"]
    # Parallel tool results share a single user message.
    last = payload["messages"][-1]
    assert last["role"] == "user" and len(last["content"]) == 2
    assert last["content"][1]["is_error"] is True

    assert response.text == "Let me compute. "
    assert response.tool_calls[0].arguments == {"expression": "6*7"}
    assert response.usage.total_tokens == 28
    assert FAKE_KEY not in repr(backend)


def test_ollama_local_payload_and_parsing():
    transport = FakeTransport({
        "model": "llama-test", "done_reason": "stop",
        "message": {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {
                        "name": "calculator",
                        "arguments": {"expression": "6*7"}}}]},
        "prompt_eval_count": 12, "eval_count": 4,
    })
    backend = OllamaBackend("llama-test", transport=transport)
    response = backend.chat([ChatMessage.user("compute")], tools=[CALC],
                            temperature=0.1, max_tokens=64)
    request = transport.requests[0]
    assert request["url"] == "http://localhost:11434/api/chat"
    assert "Authorization" not in request["headers"]
    assert request["payload"]["stream"] is False
    assert request["payload"]["options"] == {"temperature": 0.1,
                                             "num_predict": 64}
    assert response.tool_calls[0].id  # generated when provider omits it
    assert response.usage.total_tokens == 16


def test_backend_from_env():
    assert isinstance(backend_from_env({}), MockChatBackend)
    openai = backend_from_env({"AGI_LLM_PROVIDER": "openai",
                               "AGI_LLM_MODEL": "m",
                               "OPENAI_API_KEY": FAKE_KEY})
    assert isinstance(openai, OpenAICompatibleBackend)
    assert openai.describe()["has_api_key"] is True
    ollama = backend_from_env({"AGI_LLM_PROVIDER": "ollama",
                               "AGI_LLM_MODEL": "llama-test"})
    assert isinstance(ollama, OllamaBackend)
    assert_raises(ConfigurationError, lambda: backend_from_env(
        {"AGI_LLM_PROVIDER": "nope"}))
    assert_raises(ConfigurationError, lambda: backend_from_env(
        {"AGI_LLM_PROVIDER": "ollama", "AGI_LLM_MODEL": "m",
         "AGI_LLM_TIMEOUT": "soon"}))
    # HTTP provider without a model fails clearly instead of guessing one.
    assert_raises(ConfigurationError, lambda: backend_from_env(
        {"AGI_LLM_PROVIDER": "ollama"}))


# ---------------------------------------------------------------------------
# ToolAgent
# ---------------------------------------------------------------------------

def test_tool_agent_parallel_calls_end_to_end():
    registry = default_tools(ToolRegistry())
    backend = MockChatBackend(script=[
        [ToolCallRequest("", "calculator", {"expression": "6*7"}),
         ToolCallRequest("", "echo", {"text": "done"})],
        "42, done.",
    ])
    result = ToolAgent(backend, registry).run("compute and echo")
    assert result.ok and result.answer == "42, done."
    assert [e.result for e in result.executions] == [42, "done"]
    assert len(registry.log) == 2  # audit log preserved
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert json.loads(tool_messages[0].content) == {"ok": True,
                                                    "result": 42}
    assert result.to_dict()["finish_reason"] == "final"


def test_tool_agent_unknown_tool_is_data_not_a_crash():
    registry = default_tools(ToolRegistry())
    backend = MockChatBackend(script=[
        [ToolCallRequest("", "teleport", {"where": "mars"})],
        "I cannot teleport; no such tool.",
    ])
    result = ToolAgent(backend, registry).run("teleport me")
    assert result.ok
    assert result.executions[0].ok is False
    assert "unknown tool" in result.executions[0].error
    tool_message = [m for m in result.messages if m.role == "tool"][0]
    assert tool_message.is_error is True


def test_tool_agent_high_risk_tools_need_approval():
    def registry_with_payment():
        registry = ToolRegistry()
        registry.register(Tool("send_money", "pay someone",
                               lambda amount: f"sent {amount}",
                               ("amount",), risk=0.9))
        return registry

    script = [[ToolCallRequest("", "send_money", {"amount": 5})],
              "Handled."]

    blocked = ToolAgent(MockChatBackend(script=list(script)),
                        registry_with_payment()).run("pay 5")
    assert blocked.executions[0].ok is False
    assert "approval" in blocked.executions[0].error

    seen = []
    approved = ToolAgent(
        MockChatBackend(script=list(script)), registry_with_payment(),
        approval_callback=lambda name, args, risk:
            seen.append((name, args, risk)) or True).run("pay 5")
    assert approved.executions[0].result == "sent 5"
    assert seen == [("send_money", {"amount": 5}, 0.9)]

    def broken_approver(name, args, risk):
        raise RuntimeError("approver down")

    denied = ToolAgent(MockChatBackend(script=list(script)),
                       registry_with_payment(),
                       approval_callback=broken_approver).run("pay 5")
    assert denied.executions[0].ok is False


def test_tool_agent_budgets():
    registry = default_tools(ToolRegistry())
    looping = MockChatBackend(script=[
        [ToolCallRequest("", "echo", {"text": "x"})]] * 10)
    result = ToolAgent(looping, registry, max_steps=3).run("loop")
    assert result.finish_reason == "max_steps" and result.answer is None
    assert result.steps == 3

    backend = MockChatBackend(script=[
        [ToolCallRequest("", "echo", {"text": "a"}),
         ToolCallRequest("", "echo", {"text": "b"}),
         ToolCallRequest("", "echo", {"text": "c"})],
        "Only one ran.",
    ])
    result = ToolAgent(backend, default_tools(ToolRegistry()),
                       max_tool_calls=1).run("echo thrice")
    assert result.ok and result.answer == "Only one ran."
    assert [e.ok for e in result.executions] == [True, False, False]
    assert backend.calls[1]["tools"] == []  # final turn offers no tools


def test_tool_agent_backend_error_and_empty_response():
    def failing(messages, tools):
        raise LLMBackendError("provider unavailable")

    result = ToolAgent(MockChatBackend(handler=failing),
                       default_tools(ToolRegistry())).run("anything")
    assert result.finish_reason == "backend_error"
    assert "provider unavailable" in result.error

    result = ToolAgent(MockChatBackend(script=["   "]),
                       default_tools(ToolRegistry())).run("anything")
    assert result.finish_reason == "empty_response"


def test_tool_agent_truncates_long_tool_results():
    registry = ToolRegistry()
    registry.register(Tool("dump", "return lots of text",
                           lambda: "x" * 5000, (), risk=0.1))
    backend = MockChatBackend(script=[
        [ToolCallRequest("", "dump", {})], "summarised"])
    result = ToolAgent(backend, registry,
                       max_tool_result_chars=64).run("dump it")
    tool_message = [m for m in result.messages if m.role == "tool"][0]
    assert tool_message.content.endswith("...[truncated]")
    assert len(tool_message.content) <= 64 + len("...[truncated]")


def test_tool_agent_wraps_legacy_complete_backend():
    class Sequence(MockBackend):
        def __init__(self):
            super().__init__()
            self.n = 0

        def complete(self, prompt, system=""):
            self.n += 1
            from agi_core.llm import LLMResponse
            if self.n == 1:
                assert "calculator" in prompt  # tools were advertised
                return LLMResponse("Action: calculator(6*7)")
            assert "42" in prompt  # observation was fed back
            return LLMResponse("Final: The answer is 42.")

    result = ToolAgent(Sequence(),
                       default_tools(ToolRegistry())).run("compute 6*7")
    assert result.ok and result.answer == "The answer is 42."
    assert result.executions[0].result == 42


def test_tool_definitions_schema_override():
    registry = default_tools(ToolRegistry())
    definitions = {d.name: d for d in tool_definitions_from_registry(
        registry, schemas={"calculator": CALC.parameters})}
    assert definitions["calculator"].parameters["properties"][
        "expression"] == {"type": "string"}
    # Derived schema for the other tool keeps required args.
    assert definitions["echo"].parameters["required"] == ["text"]
    assert_raises(ValueError, lambda: ToolDefinition("bad name!", "x"))
