"""Model-free episodic control (Blundell et al., 2016).

Q^EC(s,a) = highest return ever obtained from (s,a), retrieved by
similarity. One-shot learning: a single rewarding episode immediately
changes behaviour, before any slow value learning catches up.
"""
from __future__ import annotations

class EpisodicControl:
    def __init__(self):
        self.table={}   # (state, action) -> best return seen
    def record(self, state, action, ret):
        key=(state,action)
        if ret>self.table.get(key,float("-inf")):
            self.table[key]=ret
    def value(self, state, action):
        return self.table.get((state,action),0.0)
    def best_action(self, state, actions):
        return max(actions,key=lambda a:self.value(state,a)) if actions else None
    def blend(self, state, actions, critic_values, alpha=0.5):
        """Blend episodic (fast) with critic (slow) values."""
        return {a: alpha*self.value(state,a)+(1-alpha)*critic_values.get(a,0.0)
                for a in actions}
