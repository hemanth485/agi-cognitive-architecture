"""Ablation: does Dyna-style imagined replay help? Measure, don't assert."""
from agi_core.environments import GridWorld
from agi_core.learning import DynaAgent, QLearner

def run(planning_steps, episodes=15, seed=1):
    env = GridWorld(walls=[(2,1),(2,2),(2,3)])
    if planning_steps:
        agent = DynaAgent(planning_steps=planning_steps, seed=seed, epsilon=0.2)
        choose, observe = agent.choose, agent.observe
    else:
        learner = QLearner(epsilon=0.2, seed=seed)
        choose = learner.choose
        observe = lambda s,a,r,ns,na: learner.update(s,a,r,ns,na)
    total_steps = 0
    for _ in range(episodes):
        state = env.reset(); done = False; steps = 0
        while not done and steps < 100:
            action = choose(state, env.actions())
            nxt, reward, done = env.step(action)
            observe(state, action, reward, nxt, env.actions())
            state = nxt; steps += 1
        total_steps += steps
    return total_steps

for planning in (0, 5, 20):
    print(f"planning_steps={planning}: total steps over 15 episodes = {run(planning)}")
