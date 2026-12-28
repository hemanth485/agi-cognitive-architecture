from agi_core.cognitive_map import CognitiveMap
from agi_core.continual_eval import metrics
def test_cognitive_map_transfer():
    m = CognitiveMap(); m.observe("A", "red", "east", "B"); m.observe("B", "blue")
    assert m.predict_place("A", "east") == "B"
    assert m.transfer({"A": "green"})["A"] == "green"
def test_continual_metrics():
    m = metrics([[0.9, 0.1], [0.7, 0.9]])
    assert abs(m["mean_forgetting"] - 0.2) < 1e-9
    assert m["average_accuracy"] == 0.8
