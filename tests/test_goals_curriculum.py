import time
from agi_core.goal_management import GoalManager, ManagedGoal
from agi_core.curriculum import Curriculum
from agi_core.uncertainty import entropy, disagreement, information_gain, UncertaintyEstimator

def test_goal_manager():
    gm=GoalManager()
    gm.add(ManagedGoal("easy",priority=0.5)); gm.add(ManagedGoal("important",priority=2.0))
    assert gm.current().name=="important"
    gm.complete("important"); assert gm.current().name=="easy"
    stale=ManagedGoal("stale",created=time.time()-10000); gm.add(stale)
    assert gm.abandon_stale(3600)==["stale"]

def test_curriculum():
    c=Curriculum(["a","b","c"])
    for _ in range(5): c.record("a",True)
    for _ in range(5): c.record("b",False)
    assert c.next_task()=="c"   # unknown task is at the edge of competence
    assert "a" in c.mastered()

def test_uncertainty():
    assert abs(entropy([0.5,0.5])-1.0)<1e-9
    assert entropy([1.0])==0.0
    assert disagreement(["x","x","y"])>0.3
    assert information_gain({"a":0.5,"b":0.5},{"a":1.0,"b":0.0})>0.9
    u=UncertaintyEstimator()
    assert u.should_explore({"a":0.5,"b":0.5})
    assert not u.should_explore({"a":0.99,"b":0.01})
