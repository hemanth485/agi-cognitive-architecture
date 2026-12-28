"""Evaluation harness: narrow, honest, reproducible capability tests.

Following Chollet (2019): measure skill-acquisition efficiency and
generalisation, not just task skill. Every result reports the task,
metric, and sample size; no aggregate 'AGI score' is computed.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field

@dataclass
class EvalResult:
    task: str; metric: str; score: float; n: int
    details: dict = field(default_factory=dict)

class EvalSuite:
    def __init__(self,name="suite"):
        self.name=name; self.tasks={}
    def register(self,name,fn): self.tasks[name]=fn
    def run(self):
        results=[]
        for name,fn in self.tasks.items():
            start=time.time(); result=fn()
            if isinstance(result,EvalResult):
                result.details.setdefault("seconds",round(time.time()-start,4))
                results.append(result)
        return results
    @staticmethod
    def report(results):
        lines=[f"{'task':<28}{'metric':<16}{'score':>8}{'n':>6}"]
        for r in results:
            lines.append(f"{r.task:<28}{r.metric:<16}{r.score:>8.3f}{r.n:>6}")
        return "\n".join(lines)

def eval_memory_recall(agent_factory, trials=20):
    """Store facts, query them back: recall accuracy."""
    agent=agent_factory(); correct=0
    from .memory import Fact
    for i in range(trials):
        agent.semantic.add(Fact(f"item{i}","colour",f"colour{i}"))
    for i in range(trials):
        hits=agent.semantic.query(subject=f"item{i}")
        if hits and hits[0].obj==f"colour{i}": correct+=1
    return EvalResult("memory_recall","accuracy",correct/trials,trials)

def eval_gridworld_planning(trials=5):
    from .environments import GridWorld
    from .search import bfs
    solved=0; lengths=[]
    for t in range(trials):
        env=GridWorld(walls=[(2,1),(2,2),(2,3)])
        path=bfs(env.start,env.goal,env.neighbours)
        if path: solved+=1; lengths.append(len(path))
    return EvalResult("gridworld_planning","solve_rate",solved/trials,trials,
                      {"mean_path":sum(lengths)/len(lengths) if lengths else None})

def eval_calibration(agent_factory):
    agent=agent_factory()
    for predicted,actual in [(0.9,1),(0.8,1),(0.2,0),(0.1,0),(0.5,1)]:
        agent.meta.record(predicted,actual)
    err=agent.meta.calibration_error()
    return EvalResult("calibration","1-error",1-err,5,{"error":err})

def default_suite(agent_factory):
    suite=EvalSuite("agi-core-baseline")
    suite.register("memory_recall",lambda:eval_memory_recall(agent_factory))
    suite.register("gridworld_planning",eval_gridworld_planning)
    suite.register("calibration",lambda:eval_calibration(agent_factory))
    return suite
