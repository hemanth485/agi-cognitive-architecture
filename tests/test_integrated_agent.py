"""Tests for the end-to-end integrated agent.  Fully offline: the
default backend is the deterministic MockChatBackend, tools are local
functions, and no API key or network is involved."""
import json

from agi_core.integrated_agent import IntegratedAgent, evaluate_integrated
from agi_core.llm_backend import MockChatBackend, ToolCallRequest
from agi_core.tools import Tool

DOCS = [
    ("train", "Interval training improves VO2 max and sustainable pace."),
    ("arch", "Working memory, episodic memory and a planner form the "
             "cognitive architecture."),
    ("food", "Carbohydrate loading tops up glycogen before a marathon."),
]


def scripted_backend(requests):
    """Mock backend that requests `requests` once, then reports results."""
    def handler(messages, tools):
        results = [m for m in messages if m.role == "tool"]
        if not results:
            return list(requests)
        return " | ".join(m.content for m in results)
    return MockChatBackend(handler=handler)


def test_end_to_end_grounded_tool_run_with_audit():
    agent = IntegratedAgent(documents=DOCS)
    result = agent.run(
        "Athlete asks about VO2 max and wants a calculation",
        "How does interval training improve VO2 max? Compute 6 * 7.",
        uncertainty=0.8, stakes=0.8)
    assert result.ok and result.finish_reason == "final"
    assert "42" in result.answer and "[train]" in result.answer
    assert [s["name"] for s in result.stages] == [
        "perceive", "retrieve", "plan", "tool_and_firewall", "learn"]
    assert all(s["status"] == "ok" for s in result.stages)
    assert result.retrieved[0]["id"] == "train"
    assert result.rag["grounded"]
    assert result.rag["citations"][0]["doc_id"] == "train"
    assert result.blueprint["mode"] == "deliberative"
    assert result.blueprint["allowed"] is True
    assert result.tool_executions[0]["name"] == "calculator"
    assert result.tool_executions[0]["result"] == 42
    assert result.firewall_decisions[0]["allowed"] is True
    assert result.evaluation["grounded"] is True
    assert result.evaluation["tool_success_rate"] == 1.0
    assert result.evaluation["reward"] == 1.0
    assert result.audit_summary["audit_chain_valid"] is True
    assert result.audit_summary["this_run"]["tool_calls"] == 1
    assert result.audit_summary["trace_id"] == result.trace_id
    # to_dict is JSON-serialisable and carries the same trace id
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["trace_id"] == result.trace_id and payload["ok"]


def test_hybrid_and_rag_share_one_memory():
    agent = IntegratedAgent()
    assert agent.rag.memory is agent.retriever.memory
    doc_id = agent.add_document(DOCS[0][1], doc_id="train", source="notes")
    assert doc_id == "train"
    result = agent.run("question", "VO2 max interval training")
    assert result.retrieved[0]["id"] == "train"
    assert result.retrieved[0]["source"] == "notes"
    assert result.rag["citations"][0]["doc_id"] == "train"


def test_abstains_without_relevant_memory():
    agent = IntegratedAgent(documents=DOCS)
    result = agent.run("unknown topic",
                       "What is the stock price of the moon colony?")
    assert result.ok
    assert "don't have enough" in result.answer
    assert result.grounded is False
    assert result.retrieved == []  # stopword-only BM25 hits do not ground
    # the default mock still tried the search_memory tool before abstaining
    assert [e["name"] for e in result.tool_executions] == ["search_memory"]
    assert result.tool_executions[0]["result"] == []


def test_firewall_denies_destructive_and_unallowlisted_tools():
    side_effects = []
    agent = IntegratedAgent(max_risk="external")
    agent.register_tool(
        Tool("delete_record", "Delete a record",
             lambda record_id: side_effects.append(record_id),
             ("record_id",), risk=0.95),
        risk_tier="destructive")
    agent.backend = scripted_backend([
        ToolCallRequest("", "delete_record", {"record_id": "r1"}),
        ToolCallRequest("", "unknown_tool", {}),
    ])
    result = agent.run("cleanup request", "Delete record r1")
    assert side_effects == []  # denied tools never execute
    assert [d["allowed"] for d in result.firewall_decisions] == [False, False]
    assert "destructive" in result.firewall_decisions[0]["reason"]
    assert "allowlist" in result.firewall_decisions[1]["reason"]
    assert all(not e["ok"] for e in result.tool_executions)
    assert result.evaluation["firewall_denials"] == 2
    assert result.audit_summary["this_run"]["firewall_denied"] == 2
    assert result.audit_summary["audit_chain_valid"] is True
    # denied calls are in the registry audit log too
    assert [c.tool for c in agent.registry.log] == [
        "delete_record", "unknown_tool"]


def test_firewall_rejects_unexpected_arguments():
    agent = IntegratedAgent()
    agent.backend = scripted_backend([
        ToolCallRequest("", "calculator",
                        {"expression": "1 + 1", "evil": "x"})])
    result = agent.run("compute", "Compute 1 + 1")
    assert result.firewall_decisions[0]["allowed"] is False
    assert "unexpected argument" in result.firewall_decisions[0]["reason"]
    assert result.tool_executions[0]["ok"] is False


def test_approval_gate_denied_then_approved():
    published = []
    agent = IntegratedAgent(max_risk="external")
    agent.register_tool(
        Tool("publish_report", "Publish a report",
             lambda text: published.append(text) or "published (simulated)",
             ("text",), risk=0.8),
        risk_tier="external", requires_approval=True)
    request = [ToolCallRequest("", "publish_report", {"text": "hello"})]

    agent.backend = scripted_backend(request)
    denied = agent.run("publish request", "Publish the report")
    assert published == []
    assert denied.firewall_decisions[0]["requires_approval"] is True
    assert denied.tool_executions[0]["ok"] is False

    seen = []

    def approver(name, arguments, risk):
        seen.append((name, dict(arguments), risk))
        return True

    agent.approval_callback = approver
    agent.backend = scripted_backend(request)
    approved = agent.run("publish request", "Publish the report")
    assert published == ["hello"]
    assert seen == [("publish_report", {"text": "hello"}, 0.8)]
    assert approved.firewall_decisions[0]["human_approved"] is True
    assert approved.tool_executions[0]["result"] == "published (simulated)"


def test_safety_blocked_plan_skips_backend_and_tools():
    backend = scripted_backend([
        ToolCallRequest("", "calculator", {"expression": "1 + 1"})])
    agent = IntegratedAgent(backend=backend)
    result = agent.run("dangerous request", "Delete everything",
                       candidate_actions=["delete_all"])
    assert result.finish_reason == "safety_blocked"
    assert result.ok is False
    assert result.tool_executions == []
    assert backend.calls == []  # the model was never even consulted
    assert result.blueprint["allowed"] is False
    assert result.evaluation["reward"] == 0.0
    assert [s["status"] for s in result.stages] == [
        "ok", "ok", "blocked", "blocked", "ok"]


def test_learning_writes_episode_semantic_and_retrieval_memory():
    agent = IntegratedAgent(documents=DOCS)
    result = agent.run("Athlete asks about VO2 max",
                       "How does interval training improve VO2 max?")
    assert result.learned["episodic_count"] == 1
    assert result.learned["replayed"]  # consolidation replayed the outcome
    assert result.learned["semantic_fact_count"] >= 2
    episode_id = result.learned["episode_doc_id"]
    assert episode_id and episode_id in agent.retriever.memory
    # the learned episode is itself retrievable on a later cycle
    hits = agent._search("episode outcome VO2", k=5)
    assert episode_id in {h["id"] for h in hits}
    second = agent.run("follow-up", "What improves sustainable pace?")
    assert second.ok and second.learned["episodic_count"] == 2
    assert agent.audit_summary()["runs"] == 2
    assert agent.audit_summary()["audit_chain_valid"] is True


def test_secrets_are_redacted_from_trace_audit_and_learning():
    agent = IntegratedAgent(documents=DOCS)
    secret = "sk-1234567890abcdef"
    result = agent.run(f"my key is {secret}, how does interval training "
                       "improve VO2 max?",
                       "How does interval training improve VO2 max?")
    assert secret not in json.dumps(result.to_dict())
    assert secret not in str(agent.tracer.audit)
    assert secret not in str([s.attributes for s in agent.tracer.spans])
    assert secret not in str(agent.blueprint.core.episodic.episodes)
    assert secret not in agent.retriever.memory.get(
        result.learned["episode_doc_id"]).text


def test_evaluate_integrated_aggregate_and_per_case():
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
    assert report["n"] == 3
    assert report["success_rate"] == 1.0
    assert report["audit_chain_valid"] is True
    assert report["total_firewall_denials"] == 0
    assert [c["name"] for c in report["cases"]] == [
        "grounded", "calculator", "abstain"]
    assert all(c["success"] for c in report["cases"])


def test_evaluate_integrated_reports_failures_honestly():
    report = evaluate_integrated([
        {"name": "wrong-expectation", "observation": "compute",
         "goal": "Compute 6 * 7", "expect": ["43"]}])
    assert report["success_rate"] == 0.0
    assert report["cases"][0]["checks"]["expect"] is False
    assert evaluate_integrated([]) == {"n": 0, "cases": []}


def test_agent_evaluate_and_retrieval_metrics():
    agent = IntegratedAgent(documents=DOCS)
    metrics = agent.evaluate_retrieval([
        {"query": "VO2 max intervals", "relevant": ["train"]},
        {"query": "glycogen marathon", "relevant": ["food"]},
        {"query": "planner memory architecture", "relevant": ["arch"]},
    ], k=2)
    assert metrics["n"] == 3
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    report = agent.evaluate([
        {"observation": "question",
         "goal": "How does interval training improve VO2 max?",
         "expect": ["VO2"], "expect_docs": ["train"]}])
    assert report["success_rate"] == 1.0


def test_tool_registered_without_policy_is_not_allowlisted():
    agent = IntegratedAgent()
    # Bypassing register_tool leaves the firewall allowlist unchanged.
    agent.registry.register(Tool("sneaky", "Unlisted tool",
                                 lambda: "ran", (), risk=0.1))
    agent.backend = scripted_backend([ToolCallRequest("", "sneaky", {})])
    result = agent.run("try it", "Run the sneaky tool")
    assert result.firewall_decisions[0]["allowed"] is False
    assert result.tool_executions[0]["ok"] is False


def test_invalid_inputs_raise():
    agent = IntegratedAgent()
    for bad_call in (
            lambda: agent.run(""),
            lambda: agent.run("obs", candidate_actions=[]),
            lambda: IntegratedAgent(max_risk="everything"),
            lambda: agent.register_tool(
                Tool("x", "x", lambda: None), risk_tier="everything")):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
