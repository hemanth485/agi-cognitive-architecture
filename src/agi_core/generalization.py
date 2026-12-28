"""Generalisation evaluation: held-out novel variants, efficiency frontier.

No aggregate AGI score. Report accuracy, cost, and transfer gap.
"""
from dataclasses import dataclass

@dataclass
class EvalCard:
    name: str; priors: str; experience: int; cost: float
    train_accuracy: float; heldout_accuracy: float
    @property
    def transfer_gap(self) -> float: return self.train_accuracy - self.heldout_accuracy
    @property
    def efficiency(self) -> float:
        return self.heldout_accuracy / max(1e-9, self.cost + self.experience)

def compositional_split(items: list, seed: int = 0, heldout_frac: float = 0.3):
    """Deterministic split; held-out items are novel combinations by construction of caller."""
    import random; rng = random.Random(seed); idx = list(range(len(items))); rng.shuffle(idx)
    cut = int(len(items) * (1 - heldout_frac))
    return [items[i] for i in idx[:cut]], [items[i] for i in idx[cut:]]

def frontier(cards: list[EvalCard]) -> list[EvalCard]:
    """Pareto frontier: higher heldout accuracy, lower cost."""
    out = []
    for c in cards:
        dominated = any(o is not c and o.heldout_accuracy >= c.heldout_accuracy and o.cost <= c.cost
                        and (o.heldout_accuracy > c.heldout_accuracy or o.cost < c.cost) for o in cards)
        if not dominated: out.append(c)
    return sorted(out, key=lambda c: c.cost)
