"""End-to-end: cognitive cycle + drives + reflection over many steps."""
from agi_core import Agent, Goal
from agi_core.cognitive_cycle import CognitiveCycle

agent = Agent("long-run")
cycle = CognitiveCycle(agent)
goal = Goal("stay healthy and learn")
observations = [
    "Morning: legs sore after long run",
    "User asks about swimming technique",
    "Urgent: race registration closes today",
    "Quiet evening, nothing scheduled",
    "User shares a new personal best",
]
for i, obs in enumerate(observations * 4):
    trace = cycle.step(obs, goal, ["train", "rest", "study", "register"])
    reward = 1.0 if trace["action"] in ("rest", "register", "study") else 0.2
    cycle.learn(goal, trace["action"], "outcome recorded", reward)
    if i % 5 == 0:
        print(i, trace["action"], "workspace:", trace["workspace"][:1],
              "valence:", trace["valence"])
print("cycles:", cycle.cycle_count, "impasses:", cycle.impasses)
print("episodes:", len(agent.episodic.episodes),
      "facts:", len(agent.semantic.facts),
      "lessons:", len(cycle.reflector.lessons))
