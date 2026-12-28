from dataclasses import dataclass, field

@dataclass
class Goal:
    name: str
    priority: float = 1.0
    subgoals: list["Goal"] = field(default_factory=list)
    done: bool = False
    def decompose(self) -> list["Goal"]:
        if not self.subgoals: return [self]
        out = []
        for g in sorted(self.subgoals, key=lambda x: -x.priority):
            out.extend(g.decompose())
        return out

class Planner:
    def __init__(self, world_model=None):
        self.world_model = world_model
    def plan(self, goal: Goal, state: str, candidate_actions: list[str]) -> list[str]:
        steps = [g.name for g in goal.decompose() if not g.done]
        if self.world_model and candidate_actions:
            best = max(candidate_actions, key=lambda a: self.world_model.expected_reward(state, a))
            steps.append(f"act:{best}")
        return steps
