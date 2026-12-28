"""Intrinsic cost + trainable critic (LeCun blueprint §3.6)."""

class CostCritic:
    def __init__(self):
        self.values: dict[str, float] = {}
    def intrinsic_cost(self, state: str) -> float:
        s = state.lower()
        cost = 0.0
        if any(w in s for w in ("danger", "harm", "delete", "unsafe")): cost += 1.0
        if any(w in s for w in ("unknown", "uncertain")): cost += 0.2
        if any(w in s for w in ("goal", "solved", "success")): cost -= 0.5
        return cost
    def predict_cost(self, state: str) -> float:
        return self.values.get(state, self.intrinsic_cost(state))
    def update(self, state: str, observed_cost: float, lr: float = 0.2) -> float:
        old = self.predict_cost(state)
        # Intrinsic component is immutable: critic learns residual only above floor.
        new = old + lr * (observed_cost - old)
        self.values[state] = max(new, min(0.0, self.intrinsic_cost(state)) if self.intrinsic_cost(state) > 0 else new)
        if self.intrinsic_cost(state) >= 1.0:
            self.values[state] = max(self.values[state], 1.0)
        return self.values[state]
    def choose(self, states: list[str]) -> str:
        return min(states, key=self.predict_cost)
