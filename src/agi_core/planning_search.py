"""Tree-of-thoughts style deliberation: branch, evaluate, prune, backtrack.

Yao et al. (2023) Tree of Thoughts: search over intermediate reasoning
states with a value heuristic, instead of greedy single-path decoding.
Here the evaluator is pluggable (rule-based, LLM, or learned).
"""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class ThoughtNode:
    thought: str
    score: float = 0.0
    parent: object = None
    children: list = field(default_factory=list)
    depth: int = 0
    def path(self):
        nodes=[]; node=self
        while node is not None:
            nodes.append(node.thought); node=node.parent
        return list(reversed(nodes))

class TreeOfThoughts:
    def __init__(self, generator, evaluator, beam_width=3, max_depth=3):
        """generator(thought, depth) -> list of next thoughts
        evaluator(thought) -> float score"""
        self.generator=generator; self.evaluator=evaluator
        self.beam_width=beam_width; self.max_depth=max_depth
    def search(self, root_thought):
        root=ThoughtNode(root_thought,self.evaluator(root_thought))
        frontier=[root]; best=root
        for depth in range(self.max_depth):
            candidates=[]
            for node in frontier:
                for text in self.generator(node.thought,depth):
                    child=ThoughtNode(text,self.evaluator(text),node,depth=depth+1)
                    node.children.append(child); candidates.append(child)
            if not candidates: break
            candidates.sort(key=lambda n:-n.score)
            frontier=candidates[:self.beam_width]
            if frontier[0].score>best.score: best=frontier[0]
        return {"best_path":best.path(),"best_score":best.score,"root":root}
