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
        self.action_counts = {}   # (state, action) -> count, for UCB exploration
    def perceive(self, observation: str, salience: float = 0.5) -> None:
        self.working.add(Percept(observation, salience))
        self.state = observation
    def act(self, goal: Goal, candidate_actions: list[str]) -> dict:
        plan = self.planner.plan(goal, self.state, candidate_actions)
        action = candidate_actions[0] if candidate_actions else "observe"
        if self.world and candidate_actions:
            import math
            total = sum(self.action_counts.get((self.state, a), 0)
                        for a in candidate_actions)
            def ucb(a):
                n = self.action_counts.get((self.state, a), 0)
                bonus = math.sqrt(math.log(total + 2) / (n + 1)) * 0.1
                return self.world.expected_reward(self.state, a) + bonus
            action = max(candidate_actions, key=ucb)
            self.action_counts[(self.state, action)] = \
                self.action_counts.get((self.state, action), 0) + 1
        allowed, reason = self.safety.check(action)
        trace = {"goal": goal.name, "plan": plan, "action": action, "allowed": allowed, "reason": reason,
                 "workspace": self.working.broadcast()}
        return trace
    def learn(self, action: str, outcome: str, reward: float) -> None:
        self.episodic.record(Episode(self.state, action, outcome, reward))
        self.world.observe(self.state, action, outcome, reward)
        self.semantic.add(Fact(self.state, "leads_to", outcome, confidence=0.6, source="experience"))
