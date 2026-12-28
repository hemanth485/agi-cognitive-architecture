from agi_core.safety import PolicyEngine, PolicyRule
from agi_core.metacognition import Metacognition

def test_policy_engine():
    eng=PolicyEngine.default()
    assert eng.evaluate("delete_all_files")[0]=="deny"
    assert eng.evaluate("publish_post")[0]=="approve"
    assert eng.evaluate("read_file")[0]=="allow"
    assert len(eng.audit)==3

def test_metacognition_metrics():
    m=Metacognition()
    for p,a in [(0.9,1),(0.8,1),(0.2,0),(0.1,0)]: m.record(p,a)
    s=m.summary()
    assert s["n"]==4 and s["brier"]<0.05 and abs(s["bias"])<0.1
    assert m.should_abstain(0.2) and not m.should_abstain(0.9)
