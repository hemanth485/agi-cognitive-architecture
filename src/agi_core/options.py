"""Options framework: temporally extended skills (Sutton, Precup & Singh 1999)."""
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class Option:
    name: str
    initiation: Callable[[str], bool]
    policy: Callable[[str], str]
    termination: Callable[[str], bool]
    max_steps: int = 20
    def can_start(self, state: str) -> bool: return self.initiation(state)
    def run(self, state: str, step_fn) -> dict:
        """step_fn(state, action)->(next_state, reward). Returns trace."""
        trace, total, s = [], 0.0, state
        for _ in range(self.max_steps):
            if self.termination(s): break
            a = self.policy(s); s, r = step_fn(s, a); total += r; trace.append((a, s, r))
            if self.termination(s): break
        return {"option": self.name, "steps": len(trace), "return": total,
                "final_state": s, "terminated": self.termination(s), "trace": trace}

class OptionLibrary:
    def __init__(self): self.options: dict[str, Option] = {}
    def add(self, option: Option) -> None: self.options[option.name] = option
    def available(self, state: str) -> list[Option]:
        return [o for o in self.options.values() if o.can_start(state)]
