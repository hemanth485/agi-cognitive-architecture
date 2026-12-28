from agi_core import Agent, Goal, WorkingMemory, SemanticMemory
from agi_core.memory import Percept, Fact
from agi_core.safety import SafetyLayer

def test_working_memory_capacity():
    wm = WorkingMemory(capacity=3)
    for i in range(5): wm.add(Percept(str(i), salience=i/10))
    assert len(wm.items) == 3

def test_semantic_memory():
    sm = SemanticMemory(); sm.add(Fact("cat", "is", "animal"))
    assert sm.query(subject="cat")[0].obj == "animal"

def test_safety_blocks():
    ok, _ = SafetyLayer().check("delete_all"); assert not ok

def test_agent_loop():
    a = Agent(); a.perceive("task")
    result = a.act(Goal("solve"), ["think", "delete_all"])
    assert result["action"] in ("think", "delete_all")
    a.learn("think", "solved", 1.0)
    assert len(a.episodic.episodes) == 1
