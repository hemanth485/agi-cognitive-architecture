from agi_core.curiosity import RandomNetworkDistillation
from agi_core.metacognition import Metacognition
from agi_core.episodic_control import EpisodicControl

def test_rnd_novelty_decays():
    rnd=RandomNetworkDistillation(seed=1)
    first=rnd.observe("new_state")
    for _ in range(20): last=rnd.observe("new_state")
    assert last<first
    assert rnd.novelty("never_seen")>=0

def test_ece():
    m=Metacognition()
    for p,a in [(0.9,1)]*9+[(0.9,0)]: m.record(p,a)
    assert m.expected_calibration_error()<0.05
    over=Metacognition()
    for _ in range(10): over.record(0.99,0)
    assert over.expected_calibration_error()>0.9

def test_episodic_control_one_shot():
    ec=EpisodicControl()
    ec.record("door","open",1.0)
    assert ec.best_action("door",["open","knock"])=="open"
    blended=ec.blend("door",["open","knock"],{"open":0.0,"knock":0.4},alpha=0.5)
    assert blended["open"]>blended["knock"]
