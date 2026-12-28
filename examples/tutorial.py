"""Notebook-style tutorial walkthrough: offline, no API key, no writes.

Run from the repo root (either form works):

    PYTHONPATH=src python examples/tutorial.py
    python examples/tutorial.py            # after: python -m pip install -e .
    PYTHONPATH=src python examples/tutorial.py --json
    PYTHONPATH=src python examples/tutorial.py --chapter rag

Each chapter is a small function returning a plain ``dict`` so the
walkthrough doubles as testable code (see ``tests/test_tutorial.py``)
and can be pasted cell-by-cell into a notebook.  The prose companion
is ``docs/TUTORIAL.md``; chapter numbers match between the two.

Chapters
--------
1. ``agent``     -- perceive -> plan -> safety-check -> act -> learn
2. ``rag``       -- TF-IDF vector memory, cited answers, abstention
3. ``tools``     -- tool registry behind the tool firewall
4. ``benchmarks``-- narrow capability probes, no aggregate AGI score
5. ``dashboard`` -- where the static dashboard lives and how to refresh it
6. ``integrated``-- capstone: all of the above in one traceable loop

Honest limits, up front: this is a research scaffold, not achieved
AGI.  Retrieval is lexical (TF-IDF/BM25), the default LLM backend is a
deterministic mock, and the benchmarks are small toy probes.  Chapter
outputs say so where it matters instead of overselling the numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Small corpus shared by the RAG and integrated chapters.  Deliberately
# tiny: with TF-IDF, scores are corpus-dependent, which is itself one
# of the lessons (see docs/TUTORIAL.md, chapter 2).
DOCS = [
    ("training",
     "Interval training improves VO2 max. Short fast repeats with "
     "recovery raise the pace a runner can sustain. Zone 2 easy runs "
     "build the aerobic base underneath the speed work."),
    ("swimming",
     "Freestyle efficiency comes from a long body line, early vertical "
     "forearm catch, and steady exhalation underwater. Drills with "
     "intervals every 25 metres build toward continuous swimming."),
    ("architecture",
     "The cognitive architecture combines working memory, episodic "
     "memory, semantic memory, a planner, a world model, and a safety "
     "layer. A configurator allocates compute across modules."),
    ("nutrition",
     "Carbohydrate loading before a marathon tops up glycogen stores. "
     "Protein after training supports muscle repair."),
]


# ----------------------------------------------------------------------
# Chapter 1 -- the minimal agent loop
# ----------------------------------------------------------------------
def chapter_agent() -> dict:
    """Perceive -> plan -> safety-check -> act -> learn, then infer.

    ``Agent.act`` does not execute anything in the world: it picks a
    candidate action (UCB over world-model expected reward), checks it
    against the safety layer, and returns a trace dict.  Note that
    ``delete_all`` is among the candidates and is *not* chosen; try
    passing only ``["delete_all"]`` in a notebook to see the safety
    layer block it (``allowed`` becomes ``False``).
    """
    from agi_core import Agent, Goal

    agent = Agent()
    agent.perceive("user asked for a study plan", salience=0.9)
    goal = Goal("help user learn",
                subgoals=[Goal("understand goal", 2), Goal("make plan", 1)])
    trace = agent.act(
        goal, ["ask_clarifying_question", "make_plan", "delete_all"])
    agent.learn("make_plan", "plan delivered", reward=1.0)
    inferred = agent.reasoner.infer("user asked for a study plan")
    return {
        "goal": trace["goal"],
        "plan": trace["plan"],
        "action": trace["action"],
        "allowed": trace["allowed"],
        "reason": trace["reason"],
        "workspace": trace["workspace"],
        "inferred_after_learning": inferred,
        "note": "act() returns a safety-checked trace; it does not "
                "execute the action in any environment.",
    }


# ----------------------------------------------------------------------
# Chapter 2 -- vector memory + cited RAG + abstention
# ----------------------------------------------------------------------
def chapter_rag() -> dict:
    """TF-IDF search, extractive cited answer, and honest abstention.

    No LLM is involved: without a backend, ``RagPipeline`` quotes the
    retrieved sentences and attaches ``[n]`` citations.  When nothing
    scores above the abstention floor it says so instead of inventing
    an answer -- and with a backend configured, the backend is not
    even called in that case.
    """
    from agi_core.rag import RagPipeline
    from agi_core.vector_memory import VectorMemory

    mem = VectorMemory()
    for source, text in DOCS:
        mem.add(text, {"source": source})
    hits = [{"source": h.metadata.get("source"),
             "score": round(h.score, 3),
             "text": h.text[:70] + "..."}
            for h in mem.search("how to swim freestyle efficiently", k=2)]

    rag = RagPipeline()
    rag.ingest_many(DOCS)
    grounded = rag.answer("How does interval training improve VO2 max?")
    abstained = rag.answer("What is the stock price of the moon colony?")
    return {
        "memory_stats": mem.stats(),
        "search_hits": hits,
        "grounded_answer": grounded.answer,
        "citations": [{"marker": c.marker, "source": c.source,
                       "score": round(c.score, 3)}
                      for c in grounded.citations],
        "grounded": grounded.grounded,
        "abstention": {"grounded": abstained.grounded,
                       "answer": abstained.answer},
        "note": "TF-IDF is lexical, not semantic: 'car' will not match "
                "'automobile', and there is no stemming ('run' != "
                "'running'). Pass a neural embedder to VectorMemory "
                "for semantic retrieval; storage stays the same.",
    }


# ----------------------------------------------------------------------
# Chapter 3 -- tools behind the firewall
# ----------------------------------------------------------------------
def chapter_tools() -> dict:
    """The model proposes; policy decides.

    A ``ToolRegistry`` executes calls (safety-gated, audit-logged).
    A ``ToolFirewall`` sits in front of it: per-workflow allowlist,
    risk tiers (read < write < external < destructive), argument-key
    allowlists, budgets, and human-approval gates.  Denied calls
    never execute -- here a destructive delete and an unapproved
    external publish are refused, so ``side_effects`` stays empty
    until approval is given.  Approval must be exactly ``True``; a
    truthy string from model-produced JSON does not count.
    """
    from agi_core.tool_firewall import ToolFirewall, ToolPolicy
    from agi_core.tools import ToolRegistry, default_tools

    registry = default_tools(ToolRegistry())  # calculator + echo
    calc = registry.call("calculator", {"expression": "6 * 7"})

    side_effects: list = []
    firewall = ToolFirewall(
        policies=[
            ToolPolicy("calculator", risk="read",
                       allowed_arg_keys={"expression"}),
            ToolPolicy("publish_report", risk="external",
                       requires_approval=True,
                       allowed_arg_keys={"text"}),
            ToolPolicy("delete_record", risk="destructive",
                       allowed_arg_keys={"record_id"}),
        ],
        max_risk="external",  # destructive is above the ceiling
    )

    def attempt(tool: str, arguments: dict, approved: bool = False) -> dict:
        decision = firewall.check(tool, arguments, approved=approved)
        if decision.allowed and tool == "publish_report":
            side_effects.append(["published", arguments["text"]])
        return {"tool": tool, "allowed": decision.allowed,
                "reason": decision.reason,
                "requires_approval": decision.requires_approval}

    attempts = [
        attempt("calculator", {"expression": "6 * 7"}),
        # Not in the allowlist at all:
        attempt("shell", {"command": "rm -rf /"}),
        # Destructive tier exceeds max_risk="external", even approved:
        attempt("delete_record", {"record_id": "r1"}, approved=True),
        # External + approval-gated, no approval yet:
        attempt("publish_report", {"text": "weekly report"}),
        # A truthy string is not human approval:
        attempt("publish_report", {"text": "weekly report"},
                approved="yes"),  # type: ignore[arg-type]
        # Unexpected argument keys are denied:
        attempt("calculator", {"expression": "1+1", "extra": "x"}),
    ]
    effects_before_approval = list(side_effects)
    attempts.append(attempt("publish_report", {"text": "weekly report"},
                            approved=True))
    return {
        "registry_tools": [t["name"] for t in registry.describe()],
        "calculator_result": calc.result if calc.ok else calc.error,
        "registry_audit_entries": len(registry.log),
        "firewall_attempts": attempts,
        "side_effects_before_approval": effects_before_approval,
        "side_effects_after_approval": side_effects,
        "note": "Denied calls never execute and never consume budget. "
                "In the integrated agent (chapter 6) the refusal is "
                "returned to the model as a tool error it can react to.",
    }


# ----------------------------------------------------------------------
# Chapter 4 -- benchmarks (narrow probes, no AGI score)
# ----------------------------------------------------------------------
def chapter_benchmarks() -> dict:
    """Run the extended suite in-process; write nothing.

    Each row is one narrow capability with its metric, score and
    sample size ``n``.  There is deliberately **no aggregate "AGI
    score"**: averaging memory recall with bandit regret would be
    meaningless.  Note ``bandit`` reports mean regret (lower is
    better) while the others are higher-is-better -- read the metric
    column, not just the number.

    For the reproducible, file-writing version (mean/stdev/min/max
    over repeats, feeding the dashboard) run::

        python benchmarks/run_benchmarks.py --repeats 5
    """
    from agi_core import Agent
    from agi_core.benchmarks import extended_suite

    rows = [{"task": r.task, "metric": r.metric,
             "score": round(r.score, 3), "n": r.n}
            for r in extended_suite(Agent).run()]
    return {
        "rows": rows,
        "aggregate_agi_score": None,
        "caveat": "Toy research tasks with small n; not evidence of "
                  "AGI or general capability.",
        "reproduce": "python benchmarks/run_benchmarks.py --repeats 5"
                     "  # writes benchmarks/results.json + results.md",
    }


# ----------------------------------------------------------------------
# Chapter 5 -- dashboard
# ----------------------------------------------------------------------
def chapter_dashboard() -> dict:
    """Locate the static dashboard and report how to view/refresh it.

    This chapter only *checks* that the files exist; it never writes.
    The dashboard is static HTML/CSS/JS (no backend, no CDN, no
    tracking).  Its benchmark panel is fed by ``dashboard/data.js``,
    generated from ``benchmarks/results.json`` -- regenerate both
    after changing code, or the page shows a stale snapshot.  The
    retrieval-playground memories are illustrative samples and are
    labelled as such in the payload; there is no measured source
    for them.
    """
    dashboard = REPO_ROOT / "dashboard"
    files = {name: (dashboard / name).is_file()
             for name in ("index.html", "styles.css", "app.js",
                          "data.js", "generate_data.py")}
    return {
        "files_present": files,
        "open_directly": "dashboard/index.html",
        "serve": "python -m http.server --directory dashboard 8000"
                 "  # then visit http://localhost:8000",
        "refresh_data": [
            "python benchmarks/run_benchmarks.py",
            "python dashboard/generate_data.py",
            "python dashboard/generate_data.py --stdout  # preview only",
        ],
        "note": "Static snapshot: nothing on the page updates live. "
                "See docs/DASHBOARD.md for the data pipeline and its "
                "honesty rules (bandit regret is inverted for the "
                "chart, raw stats kept alongside).",
    }


# ----------------------------------------------------------------------
# Chapter 6 -- capstone: the integrated agent
# ----------------------------------------------------------------------
def chapter_integrated() -> dict:
    """One traceable loop: perceive -> retrieve -> plan -> tool +
    firewall -> learn, with a tracer span per stage and a
    hash-chained audit summary.

    The default backend is a deterministic mock, not a language
    model: it requests the calculator for a bare arithmetic
    expression and otherwise answers extractively from retrieved
    context or abstains.  Swap in a real provider backend (see
    docs/LLM_INTEGRATION.md) and the same loop drives it; retrieved
    context is framed as data, not instructions, in the prompt.
    """
    from agi_core.integrated_agent import IntegratedAgent

    agent = IntegratedAgent(documents=DOCS)
    result = agent.run(
        "Athlete asks about VO2 max and wants a calculation",
        "How does interval training improve VO2 max? Compute 6 * 7.",
        uncertainty=0.8, stakes=0.8)
    abstained = agent.run("unknown topic",
                          "What is the stock price of the moon colony?")
    audit = result.audit_summary
    return {
        "answer": result.answer,
        "finish_reason": result.finish_reason,
        "stages": [f"{s['name']}[{s['status']}]" for s in result.stages],
        "retrieved": [h["id"] for h in result.retrieved],
        "rag_grounded": result.rag["grounded"],
        "tool_executions": [
            {"name": e["name"], "ok": e["ok"],
             "result": e["result"] if e["ok"] else e["error"]}
            for e in result.tool_executions],
        "firewall_decisions": result.firewall_decisions,
        "evaluation": result.evaluation,
        "audit_chain_valid": audit.get("audit_chain_valid"),
        "abstention_answer": abstained.answer,
        "note": "The per-run evaluation is a transparent heuristic "
                "(grounded / tool success / denials -> 0-1 reward), "
                "not a quality oracle. Full demo: "
                "examples/integrated_demo.py; guide: "
                "docs/INTEGRATED_AGENT.md.",
    }


CHAPTERS = {
    "agent": chapter_agent,
    "rag": chapter_rag,
    "tools": chapter_tools,
    "benchmarks": chapter_benchmarks,
    "dashboard": chapter_dashboard,
    "integrated": chapter_integrated,
}

TITLES = {
    "agent": "1. The minimal agent loop",
    "rag": "2. Vector memory + cited RAG",
    "tools": "3. Tools behind the firewall",
    "benchmarks": "4. Benchmarks (narrow probes, no AGI score)",
    "dashboard": "5. Dashboard",
    "integrated": "6. Capstone: the integrated agent",
}


def run_tutorial(chapters: list[str] | None = None) -> dict:
    """Run chapters (default: all, in order) and return their outputs."""
    names = chapters or list(CHAPTERS)
    unknown = [n for n in names if n not in CHAPTERS]
    if unknown:
        raise ValueError(
            f"unknown chapter(s) {unknown}; choose from {list(CHAPTERS)}")
    return {name: CHAPTERS[name]() for name in names}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", choices=list(CHAPTERS),
                        help="run only this chapter")
    parser.add_argument("--json", action="store_true",
                        help="print all chapter outputs as JSON")
    args = parser.parse_args(argv)

    results = run_tutorial([args.chapter] if args.chapter else None)
    if args.json:
        print(json.dumps(results, indent=2, default=str))
        return 0
    print("AGI Cognitive Architecture -- tutorial walkthrough")
    print("Research scaffold, not achieved AGI. Offline, no API key.")
    print("Prose companion: docs/TUTORIAL.md\n")
    for name, output in results.items():
        print(f"== {TITLES[name]} ==")
        print(json.dumps(output, indent=2, default=str))
        print()
    print("Next: docs/TUTORIAL.md (exercises + honest limits), "
          "docs/INDEX.md (all guides).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
