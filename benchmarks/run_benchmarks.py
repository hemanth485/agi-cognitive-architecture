"""Reproducible benchmark runner. Honest narrow metrics, no aggregate AGI score."""
from __future__ import annotations
import argparse, json, platform, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agi_core.benchmarks import extended_suite
from agi_core.agent import Agent

def run(repeats: int = 5) -> dict:
    rows = {}
    for _ in range(repeats):
        for r in extended_suite(Agent).run():
            rows.setdefault(r.task, []).append(r.score)
    summary = {}
    for name, scores in rows.items():
        summary[name] = {"mean": statistics.mean(scores), "stdev": statistics.pstdev(scores),
                         "min": min(scores), "max": max(scores), "repeats": len(scores)}
    return {"generated_at_unix": time.time(), "python": platform.python_version(),
            "platform": platform.platform(), "repeats": repeats, "tasks": summary,
            "caveat": "Toy research tasks with small n; not evidence of AGI or general capability."}

def to_markdown(data: dict) -> str:
    lines = ["# Benchmark results", "", data["caveat"], "",
             "| Task | Mean | Stdev | Min | Max | Repeats |", "|---|---:|---:|---:|---:|---:|"]
    for name, s in sorted(data["tasks"].items()):
        lines.append(f"| {name} | {s['mean']:.3f} | {s['stdev']:.3f} | {s['min']:.3f} | {s['max']:.3f} | {s['repeats']} |")
    return "\n".join(lines) + "\n"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="benchmarks/results.json"); a = ap.parse_args()
    data = run(a.repeats); Path(a.out).write_text(json.dumps(data, indent=2))
    Path(a.out).with_suffix(".md").write_text(to_markdown(data)); print(to_markdown(data))
