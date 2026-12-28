"""Procedural memory: production rules and skills (ACT-R / Soar).

Productions match conditions and propose actions; utility is learned
from outcomes (ACT-R: U = P*G - C). Skills are compiled action sequences
(Soar chunking): repeated successful subgoals become fast procedures.
"""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class Production:
    name: str
    conditions: dict          # key -> required value in state dict
    action: str
    utility: float = 0.0
    attempts: int = 0
    successes: int = 0
    def matches(self, state: dict) -> bool:
        return all(state.get(k)==v for k,v in self.conditions.items())
    def expected_utility(self, goal_value=1.0, cost=0.1):
        p = (self.successes+1)/(self.attempts+2)   # Laplace smoothing
        return p*goal_value - cost + self.utility*0.01
    def record(self, success: bool, reward=0.0):
        self.attempts+=1; self.successes+= int(success)
        self.utility += 0.1*(reward - self.utility)

class ProceduralMemory:
    def __init__(self): self.productions=[]
    def add(self, p: Production): self.productions.append(p)
    def matching(self, state: dict):
        return [p for p in self.productions if p.matches(state)]
    def select(self, state: dict, goal_value=1.0):
        m=self.matching(state)
        return max(m, key=lambda p:p.expected_utility(goal_value)) if m else None

@dataclass
class Skill:
    name: str
    steps: list
    uses: int = 0
    successes: int = 0
    @property
    def success_rate(self): return (self.successes+1)/(self.uses+2)

class SkillLibrary:
    """Voyager-style skill accumulation, verified by execution outcomes."""
    def __init__(self): self.skills={}
    def add(self, skill: Skill): self.skills[skill.name]=skill
    def get(self, name): return self.skills.get(name)
    def record(self, name, success):
        s=self.skills[name]; s.uses+=1; s.successes+=int(success)
    def compile_from_trace(self, name, action_trace, success):
        """Soar-style chunking: cache a successful trace as a skill."""
        if not success or not action_trace: return None
        skill=Skill(name, list(action_trace), uses=1, successes=1)
        self.add(skill); return skill
    def best(self):
        return max(self.skills.values(), key=lambda s:s.success_rate) if self.skills else None
