"""Counterfactual causal reasoning with do-interventions.

Correlation is not enough for agency: the agent must predict what happens if
it *intervenes*, which differs from observing. Implements a small structural
causal model: variables with parents and deterministic/noisy functions;
do(X=x) cuts incoming edges to X before propagation.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class Variable:
    name: str
    parents: list[str] = field(default_factory=list)
    func: Callable[[dict], float] | None = None
    base: float = 0.0

class CausalModel:
    def __init__(self):
        self.variables: dict[str, Variable] = {}
    def add(self, var: Variable) -> None:
        self.variables[var.name] = var
    def _order(self) -> list[str]:
        order, seen = [], set()
        def visit(name, stack):
            if name in seen: return
            if name in stack: raise ValueError(f"cycle at {name}")
            stack.add(name)
            for p in self.variables[name].parents: visit(p, stack)
            stack.discard(name); seen.add(name); order.append(name)
        for n in self.variables: visit(n, set())
        return order
    def predict(self, interventions: dict[str, float] | None = None,
                observations: dict[str, float] | None = None) -> dict[str, float]:
        interventions = interventions or {}; observations = observations or {}
        values: dict[str, float] = {}
        for name in self._order():
            var = self.variables[name]
            if name in interventions:
                values[name] = interventions[name]  # do(): parents ignored
            elif name in observations and not var.parents:
                values[name] = observations[name]
            elif var.func:
                values[name] = var.func({p: values.get(p, observations.get(p, 0.0)) for p in var.parents})
            else:
                values[name] = observations.get(name, var.base)
        return values
    def counterfactual(self, factual: dict[str, float], intervention: dict[str, float],
                       target: str) -> dict:
        before = self.predict(observations=factual)[target]
        after = self.predict(interventions=intervention, observations=factual)[target]
        return {"target": target, "factual": before, "counterfactual": after,
                "effect": after - before}
