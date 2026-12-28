from agi_core.self_model import SelfModel
from agi_core.simulation import Simulator
from agi_core.world_model import WorldModel

def test_self_model():
    sm=SelfModel("billu-test")
    for _ in range(8): sm.record("planning",True)
    for _ in range(8): sm.record("singing",False)
    assert sm.competence("planning")>0.8
    assert not sm.can_attempt("singing")
    assert sm.strongest(1)[0].name=="planning"
    assert sm.summary()["limitations"]

def test_simulator():
    wm=WorldModel()
    wm.observe("start","go","middle",0.0); wm.observe("middle","go","goal",1.0)
    wm.observe("start","wait","start",-0.1)
    sim=Simulator(wm)
    best_return,best_seq=sim.compare("start",[["go","go"],["wait","wait"]])
    assert best_seq==["go","go"] and best_return>0
    assert sim.rollout("start",["go","go"])["final_state"]=="goal"
