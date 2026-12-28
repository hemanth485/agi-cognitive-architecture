"""Skill-acquisition efficiency: intelligence as learning speed, not score.

Implements Chollet-style measurement: given a learning curve (experience vs
performance) and priors, compute area-under-curve, experience-to-threshold,
and transfer gain. Two agents with equal final score but different experience
needed are NOT equally intelligent under this metric.
"""
from __future__ import annotations
import math
from dataclasses import dataclass

@dataclass
class LearningCurve:
    task: str
    points: list[tuple[float, float]]  # (experience, performance 0..1)
    def experience_to(self, threshold: float) -> float | None:
        for exp, perf in sorted(self.points):
            if perf >= threshold: return exp
        return None
    def auc(self) -> float:
        pts = sorted(self.points)
        if len(pts) < 2: return pts[0][1] if pts else 0.0
        area = 0.0
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            area += (x2 - x1) * (y1 + y2) / 2
        span = pts[-1][0] - pts[0][0]
        return area / span if span else pts[-1][1]
    def efficiency(self, threshold: float = 0.8) -> float:
        exp = self.experience_to(threshold)
        if exp is None: return 0.0
        return 1.0 / (1.0 + math.log1p(exp))

def transfer_gain(baseline: LearningCurve, with_prior: LearningCurve, threshold: float = 0.8) -> float:
    """Fraction of experience saved by prior knowledge. Negative = interference."""
    b, w = baseline.experience_to(threshold), with_prior.experience_to(threshold)
    if b is None or w is None or b == 0: return 0.0
    return (b - w) / b

def generality_profile(curves: list[LearningCurve]) -> dict:
    """Report per-task efficiency + worst-case; deliberately no single AGI score."""
    effs = {c.task: round(c.efficiency(), 4) for c in curves}
    vals = list(effs.values())
    return {"per_task_efficiency": effs,
            "mean_efficiency": round(sum(vals)/len(vals), 4) if vals else 0.0,
            "worst_task_efficiency": min(vals) if vals else 0.0,
            "tasks_solved": sum(1 for v in vals if v > 0), "tasks_total": len(vals)}
