from collections import defaultdict

class WorldModel:
    """Tabular transition model; replace with a learned model in later phases."""
    def __init__(self):
        self.transitions = defaultdict(lambda: defaultdict(int))
        self.rewards = defaultdict(list)
    def observe(self, state: str, action: str, next_state: str, reward: float) -> None:
        self.transitions[(state, action)][next_state] += 1
        self.rewards[(state, action)].append(reward)
    def predict(self, state: str, action: str) -> dict[str, float]:
        counts = self.transitions.get((state, action), {})
        total = sum(counts.values())
        if not total: return {}
        return {s: c / total for s, c in counts.items()}
    def expected_reward(self, state: str, action: str) -> float:
        r = self.rewards.get((state, action), [])
        return sum(r) / len(r) if r else 0.0
