from agi_core.blueprint_agent import BlueprintAgent
agent = BlueprintAgent()
print(agent.cycle("unknown maze, goal visible", "reach goal",
                  ["explore", "delete_all", "ask"], uncertainty=0.9, stakes=0.9))
agent.learn("explore", "goal reached", reward=1.0, surprise=0.8)
print("consolidated:", agent.sleep())
print("semantic:", agent.core.reasoner.infer("unknown maze, goal visible"))
