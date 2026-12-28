from .memory import WorkingMemory, EpisodicMemory, SemanticMemory, Percept, Episode, Fact
from .world_model import WorldModel
from .planner import Planner, Goal
from .safety import SafetyLayer
from .reasoner import Reasoner
from .metacognition import Metacognition

class Agent:
    """Perceive -> remember -> plan -> safety-check -> act -> learn loop."""
    def __init__(self, name: str = "agi-agent"):
        self.name = name
        self.working = WorkingMemory()
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory()
        self.world = WorldModel()
        self.planner = Planner(self.world)
        self.safety = SafetyLayer()
        self.reasoner = Reasoner(self.semantic)
        self.meta = Metacognition()
        self.state = "idle"
    def perceive(self, observation: str, salience: float = 0.5) -> None:
        self.working.add(Percept(observation, salience))
        self.state = observation
    def act(self, goal: Goal, candidate_actions: list[str]) -> dict:
        plan = self.planner.plan(goal, self.state, candidate_actions)
        action = candidate_actions[0] if candidate_actions else "observe"
        if self.world and candidate_actions:
            action = max(candidate_actions, key=lambda a: self.world.expected_reward(self.state, a))
        allowed, reason = self.safety.check(action)
        trace = {"goal": goal.name, "plan": plan, "action": action, "allowed": allowed, "reason": reason,
                 "workspace": self.working.broadcast()}
        return trace
    def learn(self, action: str, outcome: str, reward: float) -> None:
        self.episodic.record(Episode(self.state, action, outcome, reward))
        self.world.observe(self.state, action, outcome, reward)
        self.semantic.add(Fact(self.state, "leads_to", outcome, confidence=0.6, source="experience"))
