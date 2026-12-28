"""Agent configuration: explicit, inspectable hyperparameters."""
from __future__ import annotations
from dataclasses import dataclass, asdict

@dataclass
class AgentConfig:
    working_memory_capacity: int = 7
    workspace_capacity: int = 3
    ignition_threshold: float = 0.35
    exploration_epsilon: float = 0.1
    learning_rate: float = 0.1
    discount: float = 0.95
    curiosity_weight: float = 1.0
    approval_threshold: float = 0.7
    planning_steps: int = 10
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls, data):
        known={k:v for k,v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)
