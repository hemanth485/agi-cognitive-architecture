"""Learning: Q-learning, Dyna-style simulated replay, consolidation.

- Tabular Q-learning (Watkins) for action values.
- Dyna (Sutton, 1990): real experience updates both values and a model;
  imagined experience from the model updates values further.
- Consolidation (complementary learning systems): replay episodes to
  extract semantic regularities slowly, avoiding catastrophic interference.
"""
from __future__ import annotations
import random
from collections import defaultdict

class QLearner:
    def __init__(self, alpha=0.1, gamma=0.95, epsilon=0.1, seed=None):
        self.q = defaultdict(dict); self.alpha=alpha; self.gamma=gamma
        self.epsilon=epsilon; self.rng=random.Random(seed)
    def value(self, state, action): return self.q[state].get(action, 0.0)
    def best_action(self, state, actions):
        return max(actions, key=lambda a: self.value(state,a)) if actions else None
    def choose(self, state, actions):
        if actions and self.rng.random() < self.epsilon:
            return self.rng.choice(actions)
        return self.best_action(state, actions)
    def update(self, state, action, reward, next_state, next_actions):
        future = max((self.value(next_state,a) for a in next_actions), default=0.0)
        old = self.value(state, action)
        self.q[state][action] = old + self.alpha*(reward + self.gamma*future - old)
        return self.q[state][action]

class DynaAgent:
    """Q-learning + learned model + planning by simulated replay."""
    def __init__(self, planning_steps=10, seed=None, **kw):
        self.learner = QLearner(seed=seed, **kw)
        self.model = {}          # (state,action) -> (reward,next_state)
        self.planning_steps = planning_steps
        self.rng = random.Random(seed)
    def observe(self, state, action, reward, next_state, next_actions):
        self.learner.update(state, action, reward, next_state, next_actions)
        self.model[(state,action)] = (reward, next_state, list(next_actions))
        for _ in range(self.planning_steps):
            if not self.model: break
            (s,a),(r,ns,na) = self.rng.choice(list(self.model.items()))
            self.learner.update(s,a,r,ns,na)
    def choose(self, state, actions): return self.learner.choose(state, actions)

class Consolidator:
    """Replay episodes into semantic memory (fast episodic -> slow semantic)."""
    def __init__(self, min_support=2):
        self.min_support=min_support
    def consolidate(self, episodic, semantic):
        from collections import Counter
        from .memory import Fact
        counts = Counter((e.observation, e.action, e.outcome) for e in episodic.episodes)
        added=0
        for (obs,act,out),n in counts.items():
            if n >= self.min_support:
                semantic.add(Fact(obs, f"via:{act}", out,
                                  confidence=min(1.0, 0.5+0.1*n), source="consolidation"))
                added+=1
        return added
