"""Generate-Verify-Judge adjudication.

Two independent generators propose solutions; a verifier checks each against
explicit criteria; a judge picks by verified score, not fluency. Includes
improvement-to-degradation tracking so self-correction must prove it helps.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class Candidate:
    author: str
    answer: str
    verified_score: float = 0.0
    checks: dict = field(default_factory=dict)

class Debate:
    def __init__(self, verifiers: dict[str, Callable[[str], bool]]):
        self.verifiers = verifiers
        self.improvements = 0; self.degradations = 0
    def evaluate(self, candidates: list[Candidate]) -> Candidate | None:
        for c in candidates:
            c.checks = {name: bool(fn(c.answer)) for name, fn in self.verifiers.items()}
            c.verified_score = sum(c.checks.values())/max(1,len(self.verifiers))
        return max(candidates, key=lambda c: c.verified_score) if candidates else None
    def correct(self, original: Candidate, revised: Candidate, ground_truth_ok: Callable[[str], bool]) -> Candidate:
        """Accept revision only if it verifies better; track harm."""
        self.evaluate([original, revised])
        if revised.verified_score > original.verified_score:
            if ground_truth_ok(revised.answer) and not ground_truth_ok(original.answer):
                self.improvements += 1
            return revised
        if ground_truth_ok(original.answer) and not ground_truth_ok(revised.answer):
            self.degradations += 1
        return original
    def correction_precision(self) -> float:
        total = self.improvements + self.degradations
        return self.improvements/total if total else 1.0
