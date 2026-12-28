"""Dyna agent learns a gridworld with imagined replay."""
from agi_core.environments import GridWorld
from agi_core.learning import DynaAgent

env = GridWorld(walls=[(2,1),(2,2),(2,3)])
agent = DynaAgent(planning_steps=20, seed=1, epsilon=0.2)
for episode in range(30):
    state = env.reset(); done = False; steps = 0
    while not done and steps < 100:
        action = agent.choose(state, env.actions())
        nxt, reward, done = env.step(action)
        agent.observe(state, action, reward, nxt, env.actions())
        state = nxt; steps += 1
    if episode % 10 == 0 or episode == 29:
        print(f"episode {episode}: steps={steps} reached_goal={done}")
