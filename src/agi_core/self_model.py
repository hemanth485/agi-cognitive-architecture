"""Self-model: capabilities, limits, and autobiographical summary.

An inspectable record of what the agent believes it can/cannot do,
updated from outcomes. Supports honest abstention and reporting.
"""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class Capability:
    name: str; attempts: int = 0; successes: int = 0
    @property
    def competence(self): return (self.successes+1)/(self.attempts+2)

class SelfModel:
    def __init__(self, name="agent"):
        self.name=name; self.capabilities={}; self.traits={}
        self.limitations=["tabular world model","no open-world grounding",
                          "hand-authored productions do not scale"]
    def record(self, capability, success):
        cap=self.capabilities.setdefault(capability,Capability(capability))
        cap.attempts+=1; cap.successes+=int(success)
    def competence(self, capability):
        cap=self.capabilities.get(capability)
        return cap.competence if cap else 0.5
    def can_attempt(self, capability, threshold=0.3):
        return self.competence(capability)>=threshold
    def strongest(self, k=3):
        return sorted(self.capabilities.values(),
                      key=lambda c:-c.competence)[:k]
    def summary(self):
        caps={name:round(c.competence,3) for name,c in self.capabilities.items()}
        return {"name":self.name,"capabilities":caps,
                "limitations":list(self.limitations)}
