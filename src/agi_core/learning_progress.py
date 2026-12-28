"""Learning-progress curiosity: reward improvement, not surprise (noisy-TV guard)."""
class LearningProgress:
    def __init__(self, window: int = 5):
        self.errors: dict[str, list[float]] = {}; self.window = window
    def observe(self, topic: str, error: float) -> float:
        hist = self.errors.setdefault(topic, []); hist.append(error)
        if len(hist) < 2: return 0.0
        old = sum(hist[-self.window-1:-1]) / max(1, len(hist[-self.window-1:-1]))
        return max(0.0, old - error)  # progress = error reduction
    def choose_topic(self, topics: list[str]) -> str:
        def score(t):
            h = self.errors.get(t, [])
            if len(h) < 2: return 0.5  # unknown: moderate exploration bonus
            return max(0.0, h[-2] - h[-1])
        return max(topics, key=score)
