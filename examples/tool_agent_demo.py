"""Tool-using agent demo: offline by default, real provider opt-in.

Run from the repo root:

    PYTHONPATH=src python3 examples/tool_agent_demo.py

No network and no API key are needed: a deterministic MockChatBackend
requests two tool calls in parallel (calculator + word_count), the
ToolRegistry executes them, and the mock composes its final answer from
the tool results it receives back — the same loop a real model drives.

To try a real provider instead, configure the environment (see
docs/LLM_INTEGRATION.md) and pass --from-env, e.g. for a local Ollama:

    AGI_LLM_PROVIDER=ollama AGI_LLM_MODEL=<pulled-model> \
        PYTHONPATH=src python3 examples/tool_agent_demo.py --from-env
"""
import argparse
import json

from agi_core.llm_backend import (ChatResponse, MockChatBackend,
                                  ToolCallRequest, backend_from_env)
from agi_core.tool_agent import ToolAgent
from agi_core.tools import Tool, ToolRegistry, default_tools

TASK = ("Compute 6 * 7 with the calculator, and count the words in "
        "'general intelligence needs tools'. Then report both results.")


def build_registry() -> ToolRegistry:
    registry = default_tools(ToolRegistry())  # calculator + echo

    def word_count(text: str) -> int:
        return len(text.split())

    registry.register(Tool("word_count", "Count the words in a text",
                           word_count, ("text",), risk=0.1))
    return registry


def mock_backend() -> MockChatBackend:
    """A tiny scripted 'model': call tools first, then answer from results."""

    def handler(messages, tools):
        results = {}
        for message in messages:
            if message.role == "tool":
                results[message.name] = json.loads(message.content)["result"]
        if not results:
            return [ToolCallRequest("", "calculator",
                                    {"expression": "6 * 7"}),
                    ToolCallRequest("", "word_count",
                                    {"text": "general intelligence "
                                             "needs tools"})]
        return ChatResponse(
            f"6 * 7 = {results['calculator']}, and the phrase has "
            f"{results['word_count']} words.")

    return MockChatBackend(handler=handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-env", action="store_true",
                        help="use AGI_LLM_* environment config instead "
                             "of the offline mock backend")
    parser.add_argument("--task", default=TASK, help="task for the agent")
    args = parser.parse_args()

    backend = backend_from_env() if args.from_env else mock_backend()
    print(f"Backend: {backend.describe()}")
    print(f"Task: {args.task}\n")

    registry = build_registry()
    agent = ToolAgent(backend, registry, max_steps=6)
    result = agent.run(args.task)

    for execution in result.executions:
        status = execution.result if execution.ok else \
            f"ERROR: {execution.error}"
        print(f"  tool {execution.name}({dict(execution.arguments)})"
              f" -> {status}")
    print(f"\nAnswer ({result.finish_reason}, {result.steps} turns): "
          f"{result.answer}")
    print(f"Registry audit log: {len(registry.log)} call(s) recorded")


if __name__ == "__main__":
    main()
