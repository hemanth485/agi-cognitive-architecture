"""Reasoning: forward-chaining inference, analogy, causal graphs."""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass

@dataclass
class Rule:
    premises: tuple      # facts that must hold, e.g. ("cat is mammal",)
    conclusion: str
    confidence: float = 1.0

class ForwardChainer:
    def __init__(self): self.rules=[]
    def add_rule(self, rule: Rule): self.rules.append(rule)
    def infer(self, facts: set, max_rounds=20):
        known=set(facts); derived=[]
        for _ in range(max_rounds):
            progress=False
            for r in self.rules:
                if r.conclusion not in known and all(p in known for p in r.premises):
                    known.add(r.conclusion); derived.append(r.conclusion); progress=True
            if not progress: break
        return derived

class CausalGraph:
    """Directed causal links with effect strengths; supports intervention queries."""
    def __init__(self): self.edges=defaultdict(dict)
    def add(self, cause, effect, strength=1.0):
        self.edges[cause][effect]=strength
    def effects_of(self, cause, max_depth=5):
        seen={}; queue=deque([(cause,1.0,0)])
        while queue:
            node,weight,depth=queue.popleft()
            if depth>=max_depth: continue
            for eff,s in self.edges.get(node,{}).items():
                w=weight*s
                if eff not in seen or abs(w)>abs(seen[eff]):
                    seen[eff]=w; queue.append((eff,w,depth+1))
        return seen
    def intervene(self, node):
        """do(node): cut incoming edges, return removed causes."""
        removed=[]
        for cause in list(self.edges):
            if node in self.edges[cause]:
                del self.edges[cause][node]; removed.append(cause)
        return removed

def analogy(source: dict, target: dict):
    """Structure mapping: shared relation keys between two domains."""
    shared=set(source)&set(target)
    return {k:(source[k],target[k]) for k in shared}
