"""Theory of mind (lite): model other agents' beliefs separately.

Tracks what another agent believes (which may be false), enabling
false-belief style reasoning and better communication choices.
"""
from __future__ import annotations

class BeliefModel:
    def __init__(self):
        self.beliefs={}   # agent -> {key: value}
    def observe(self,agent,key,value):
        self.beliefs.setdefault(agent,{})[key]=value
    def belief(self,agent,key,default=None):
        return self.beliefs.get(agent,{}).get(key,default)
    def false_belief(self,agent,key,actual):
        believed=self.belief(agent,key)
        return believed is not None and believed!=actual
    def predict_action(self,agent,key,action_map):
        """Predict action from the agent's belief, not from reality."""
        believed=self.belief(agent,key)
        return action_map.get(believed)
    def who_knows(self,key,value):
        return [a for a,b in self.beliefs.items() if b.get(key)==value]
