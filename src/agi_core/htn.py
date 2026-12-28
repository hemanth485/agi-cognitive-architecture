"""Hierarchical task network planning: methods decompose tasks into subtasks."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Method:
    task: str
    subtasks: list
    conditions: dict = None
    def applicable(self, state):
        return all(state.get(k)==v for k,v in (self.conditions or {}).items())

class HTNPlanner:
    def __init__(self):
        self.methods={}; self.primitive=set()
    def add_method(self, method):
        self.methods.setdefault(method.task,[]).append(method)
    def add_primitive(self, name): self.primitive.add(name)
    def plan(self, task, state=None, depth=0, max_depth=20):
        """Returns flat primitive action list, or None if no plan."""
        state=state or {}
        if depth>max_depth: return None
        if task in self.primitive: return [task]
        for method in self.methods.get(task,[]):
            if not method.applicable(state): continue
            plan=[]; ok=True
            for subtask in method.subtasks:
                sub=self.plan(subtask,state,depth+1,max_depth)
                if sub is None: ok=False; break
                plan.extend(sub)
            if ok: return plan
        return None
