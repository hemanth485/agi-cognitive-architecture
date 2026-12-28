from agi_core.perception import TextPerceptor, MultiModalPerceptor
from agi_core.attention import AttentionMechanism, Bid
from agi_core.drives import DriveSystem
from agi_core.curiosity import CuriosityModule
from agi_core.events import EventBus, Event

def test_perception_features():
    o = TextPerceptor().perceive("Urgent: Hemanth ran 21 km?")
    assert o.features["is_question"] and 21.0 in o.features["numbers"]
    assert o.salience > 0.5

def test_prediction_error():
    o = TextPerceptor().perceive("cat sat", expected="dog ran fast")
    assert o.prediction_error > 0.5

def test_attention_competition():
    a = AttentionMechanism(workspace_capacity=2)
    winners = a.compete([Bid("x","low",0.1,0.1,0.1), Bid("y","high",0.9,0.9,0.9),
                         Bid("z","mid",0.6,0.6,0.6)])
    assert [w.content for w in winners] == ["high","mid"]

def test_drives_propose_goal():
    d = DriveSystem(); d.drives["knowledge"].level = 0.0
    assert d.propose_goal() == "learn something new"

def test_curiosity_decays_and_error():
    c = CuriosityModule()
    first = c.intrinsic_reward("s1", "a", "b")
    later = c.intrinsic_reward("s1", "b", "b")
    assert first > later
    assert c.most_curious(["s1","new"]) == "new"

def test_event_bus():
    bus = EventBus(); seen = []
    bus.subscribe("goal", lambda e: seen.append(e.payload["name"]))
    bus.publish(Event("goal", {"name":"run"}))
    assert seen == ["run"] and len(bus.recent("goal")) == 1
