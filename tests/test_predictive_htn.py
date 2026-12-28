from agi_core.predictive import PredictiveCoder, ActiveInferenceAgent
from agi_core.htn import HTNPlanner, Method

def test_predictive_coder_converges():
    pc=PredictiveCoder(prior_mean=0.0)
    for _ in range(20): pc.update(10.0)
    assert abs(pc.mean-10.0)<0.5
    assert pc.surprise(10.0) < pc.surprise(0.0)

def test_active_inference_prefers_preferred_obs():
    A={"hungry":{"no_food":1.0},"fed":{"food":1.0}}
    B={("hungry","eat"):{"fed":1.0},("hungry","wait"):{"hungry":1.0},
        ("fed","eat"):{"fed":1.0},("fed","wait"):{"fed":1.0}}
    C={"food":2.0,"no_food":-2.0}; D={"hungry":1.0,"fed":0.0}
    agent=ActiveInferenceAgent(A,B,C,D)
    assert agent.choose_action(["eat","wait"])=="eat"
    agent.act("eat"); assert agent.beliefs["fed"]==1.0
    agent.infer_state("food"); assert agent.beliefs["fed"]>0.9

def test_htn():
    p=HTNPlanner()
    for prim in ["boil_water","add_tea","pour","drink"]: p.add_primitive(prim)
    p.add_method(Method("make_tea",["boil_water","add_tea","pour"]))
    p.add_method(Method("tea_time",["make_tea","drink"]))
    assert p.plan("tea_time")==["boil_water","add_tea","pour","drink"]
    assert p.plan("fly_to_moon") is None
