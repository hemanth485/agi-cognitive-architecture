from agi_core.search import bfs, astar, mcts
from agi_core.environments import GridWorld, MultiArmedBandit
from agi_core.evaluation import default_suite, EvalSuite
from agi_core import Agent
from agi_core.multi_agent import AgentSociety, Message, negotiate, majority_vote
from agi_core.reflection import Reflector
from agi_core.theory_of_mind import BeliefModel

def test_bfs_astar_gridworld():
    env=GridWorld(walls=[(2,1),(2,2),(2,3)])
    path=bfs(env.start,env.goal,env.neighbours)
    assert path and len(path)==8
    path2,cost=astar(env.start,env.goal,
        lambda s:[(a,n,1) for a,n in env.neighbours(s)],
        lambda s:abs(s[0]-4)+abs(s[1]-4))
    assert cost==8

def test_mcts_prefers_rewarding_action():
    env=GridWorld()
    action=mcts((3,4),lambda s:env.actions(),
        lambda s,a: GridWorld(start=s).step(a)[0] if False else _step(s,a),
        lambda s: 1.0 if s==(4,4) else -0.1*(abs(s[0]-4)+abs(s[1]-4)),iterations=300,seed=2,terminal_fn=lambda s:s==(4,4))
    assert action=="right"
def _step(s,a):
    e=GridWorld(start=s); return e.step(a)[0]

def test_bandit_and_eval_suite():
    b=MultiArmedBandit([0.0,1.0],seed=1); assert b.best_arm==1
    results=default_suite(Agent).run()
    assert len(results)==3 and all(0<=r.score<=1 for r in results)
    assert "memory_recall" in EvalSuite.report(results)

def test_multi_agent():
    soc=AgentSociety(); soc.add(Agent("a")); soc.add(Agent("b"))
    soc.send(Message("a","b","inform","goal reached"))
    assert soc.inbox("b")[0].content=="goal reached"
    assert negotiate(["x","y"],["y","z"])=="y"
    assert majority_vote({"a":"x","b":"x","c":"y"})=="x"
    assert majority_vote({"a":"x","b":"y"}) is None

def test_reflection_and_tom():
    r=Reflector(); r.reflect("open door","push","locked",-1)
    assert r.lessons_for("open door") and r.should_retry_differently("open door","push")
    bm=BeliefModel(); bm.observe("sally","marble","basket")
    assert bm.false_belief("sally","marble","box")
    assert bm.predict_action("sally","marble",{"basket":"look in basket"})=="look in basket"
