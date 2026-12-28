"""End-to-end integrated agent demo: offline, no API key.

Run from the repo root:

    PYTHONPATH=src python3 examples/integrated_demo.py
    PYTHONPATH=src python3 examples/integrated_demo.py --json

One ``IntegratedAgent`` loop -- perceive -> retrieve (hybrid + RAG) ->
plan (blueprint executive) -> tool calls gated by the tool firewall ->
learn (episodic/semantic memory + consolidation) -- with a tracer span
per stage and a hash-chained audit summary.  The backend is the
deterministic ``MockChatBackend``; swap in a real provider backend (see
docs/LLM_INTEGRATION.md) and the same loop drives it.

Scenarios:
1. Grounded question + calculator tool call in one run.
2. Abstention when memory has nothing relevant.
3. Firewall: a destructive tool and an unapproved external tool are
   denied (no side effects); with human approval the external tool runs.
4. Evaluation: labelled cases via ``evaluate_integrated`` plus hybrid
   retrieval metrics (Recall@k / MRR / nDCG).
"""
import argparse
import json

from agi_core.integrated_agent import IntegratedAgent, evaluate_integrated
from agi_core.llm_backend import MockChatBackend, ToolCallRequest
from agi_core.tools import Tool

DOCS = [
    ("train", "Interval training improves VO2 max and sustainable pace. "
              "Short fast repeats with recovery raise the pace a runner "
              "can sustain."),
    ("arch", "Working memory, episodic memory and a planner form the "
             "cognitive architecture. A configurator allocates compute "
             "across modules."),
    ("food", "Carbohydrate loading tops up glycogen before a marathon. "
             "Protein after training supports muscle repair."),
]


def show(title, result):
    print(f"\n== {title} ==")
    print(f"answer ({result.finish_reason}): {result.answer}")
    print("stages: " + " -> ".join(
        f"{s['name']}[{s['status']}]" for s in result.stages))
    print(f"retrieved: {[h['id'] for h in result.retrieved]}  "
          f"rag_grounded={result.rag['grounded']}")
    print(f"plan: mode={result.blueprint.get('mode')} "
          f"action={result.blueprint.get('action')} "
          f"allowed={result.blueprint.get('allowed')}")
    for execution in result.tool_executions:
        status = execution["result"] if execution["ok"] else \
            f"ERROR: {execution['error']}"
        print(f"  tool {execution['name']}({execution['arguments']})"
              f" -> {status}")
    for decision in result.firewall_decisions:
        verdict = "allowed" if decision["allowed"] else \
            f"DENIED ({decision['reason']})"
        print(f"  firewall {decision['tool']}: {verdict}")
    print(f"evaluation: {result.evaluation}")
    print(f"learned: reward={result.learned['reward']} "
          f"episode_doc={result.learned['episode_doc_id']} "
          f"replayed={len(result.learned['replayed'])}")
    audit = result.audit_summary
    print(f"audit: trace={result.trace_id[:12]}... "
          f"spans={audit['this_run']['spans']} "
          f"audit_events={audit['this_run']['audit_events']} "
          f"chain_valid={audit['audit_chain_valid']}")


def scripted_backend(requests):
    """Mock backend that requests `requests` once, then reports results."""
    def handler(messages, tools):
        results = [m for m in messages if m.role == "tool"]
        if not results:
            return list(requests)
        return " | ".join(m.content for m in results)
    return MockChatBackend(handler=handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="print the first run's full result as JSON")
    args = parser.parse_args()

    agent = IntegratedAgent(documents=DOCS)
    result = agent.run(
        "Athlete asks about VO2 max and wants a calculation",
        "How does interval training improve VO2 max? Compute 6 * 7.",
        uncertainty=0.8, stakes=0.8)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    show("1. Grounded answer + calculator tool", result)

    show("2. Abstention (nothing relevant in memory)",
         agent.run("unknown topic",
                   "What is the stock price of the moon colony?"))

    # Firewall scenario: the model *requests* a destructive delete and an
    # external publish; policy decides.  Neither side effect happens
    # without approval, and the delete is denied outright by risk tier.
    side_effects = []
    guarded = IntegratedAgent(max_risk="external", documents=DOCS)
    guarded.register_tool(
        Tool("delete_record", "Delete a record",
             lambda record_id: side_effects.append(("deleted", record_id)),
             ("record_id",), risk=0.95),
        risk_tier="destructive")
    guarded.register_tool(
        Tool("publish_report", "Publish a report",
             lambda text: side_effects.append(("published", text))
             or "published (simulated)",
             ("text",), risk=0.8),
        risk_tier="external", requires_approval=True)
    guarded.backend = scripted_backend([
        ToolCallRequest("", "delete_record", {"record_id": "r1"}),
        ToolCallRequest("", "publish_report", {"text": "weekly report"}),
    ])
    show("3a. Firewall denies destructive + unapproved external tools",
         guarded.run("cleanup and publish request",
                     "Delete record r1 and publish the weekly report"))
    print(f"side effects so far: {side_effects}")

    guarded.approval_callback = lambda name, arguments, risk: True
    guarded.backend = scripted_backend([
        ToolCallRequest("", "publish_report", {"text": "weekly report"})])
    show("3b. Same publish, now with human approval",
         guarded.run("publish request", "Publish the weekly report"))
    print(f"side effects now: {side_effects}")

    print("\n== 4. Evaluation ==")
    report = evaluate_integrated([
        {"name": "grounded", "observation": "question",
         "goal": "How does interval training improve VO2 max?",
         "documents": [DOCS[0]], "expect": ["VO2"],
         "expect_docs": ["train"], "grounded": True},
        {"name": "calculator", "observation": "compute",
         "goal": "Compute 6 * 7", "expect": ["42"]},
        {"name": "abstain", "observation": "question",
         "goal": "What is the stock price of the moon colony?",
         "expect": ["don't have enough"], "grounded": False},
    ])
    for case in report["cases"]:
        print(f"  {case['name']}: success={case['success']} "
              f"grounded={case['grounded']} reward={case['reward']}")
    print(f"aggregate: n={report['n']} "
          f"success_rate={report['success_rate']} "
          f"grounded_rate={report['grounded_rate']} "
          f"mean_reward={report['mean_reward']} "
          f"firewall_denials={report['total_firewall_denials']} "
          f"audit_chain_valid={report['audit_chain_valid']}")
    print(f"retrieval metrics: {agent.evaluate_retrieval([
        {'query': 'VO2 max intervals', 'relevant': ['train']},
        {'query': 'glycogen marathon', 'relevant': ['food']},
        {'query': 'planner memory architecture', 'relevant': ['arch']},
    ], k=2)}")


if __name__ == "__main__":
    main()
