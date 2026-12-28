from agi_core import Agent, Goal

agent = Agent()
agent.perceive("user asked for a study plan", salience=0.9)
goal = Goal("help user learn", subgoals=[Goal("understand goal", 2), Goal("make plan", 1)])
print(agent.act(goal, ["ask_clarifying_question", "make_plan", "delete_all"]))
agent.learn("make_plan", "plan delivered", reward=1.0)
print(agent.reasoner.infer("user asked for a study plan"))
