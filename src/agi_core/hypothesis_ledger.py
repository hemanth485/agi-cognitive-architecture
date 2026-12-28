"""Competing-hypothesis ledger with information-gain experiment selection.

Original idea: an agent should not commit to one world explanation. It keeps
a ledger of hypotheses with priors, updates them Bayes-style from evidence,
and chooses the next experiment by expected information gain (reduction in
entropy), not by expected reward alone. Falsifiable: on ambiguous worlds it
should identify the true rule in fewer probes than greedy/reward-only agents.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

@dataclass
class Hypothesis:
    name: str
    prior: float
    # predictions: experiment -> {outcome: probability}
    predictions: dict = field(default_factory=dict)
    log_posterior: float = 0.0
    def __post_init__(self):
        self.log_posterior = math.log(max(self.prior, 1e-12))

class HypothesisLedger:
    def __init__(self):
        self.hypotheses: list[Hypothesis] = []
        self.evidence: list[tuple[str, str]] = []
    def add(self, h: Hypothesis) -> None:
        self.hypotheses.append(h)
    def posteriors(self) -> dict[str, float]:
        if not self.hypotheses: return {}
        m = max(h.log_posterior for h in self.hypotheses)
        weights = {h.name: math.exp(h.log_posterior - m) for h in self.hypotheses}
        total = sum(weights.values()) or 1.0
        return {k: v / total for k, v in weights.items()}
    def observe(self, experiment: str, outcome: str) -> dict[str, float]:
        self.evidence.append((experiment, outcome))
        for h in self.hypotheses:
            p = h.predictions.get(experiment, {}).get(outcome, 0.01)
            h.log_posterior += math.log(max(p, 1e-12))
        return self.posteriors()
    def entropy(self) -> float:
        return -sum(p * math.log(p) for p in self.posteriors().values() if p > 0)
    def expected_information_gain(self, experiment: str) -> float:
        post = self.posteriors()
        outcomes = set()
        for h in self.hypotheses:
            outcomes.update(h.predictions.get(experiment, {}).keys())
        expected_h = 0.0
        for outcome in outcomes:
            p_outcome = sum(post[h.name] * h.predictions.get(experiment, {}).get(outcome, 0.01)
                            for h in self.hypotheses)
            if p_outcome <= 0: continue
            # posterior given outcome
            weights = {h.name: post[h.name] * h.predictions.get(experiment, {}).get(outcome, 0.01)
                       for h in self.hypotheses}
            total = sum(weights.values()) or 1.0
            cond = [w / total for w in weights.values()]
            expected_h += p_outcome * (-sum(p * math.log(p) for p in cond if p > 0))
        return max(0.0, self.entropy() - expected_h)
    def choose_experiment(self, experiments: list[str]) -> str | None:
        if not experiments: return None
        return max(experiments, key=self.expected_information_gain)
    def best(self) -> tuple[str, float] | None:
        post = self.posteriors()
        if not post: return None
        name = max(post, key=post.get)
        return name, post[name]
