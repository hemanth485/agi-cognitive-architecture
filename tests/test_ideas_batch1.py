from agi_core.hypothesis_ledger import Hypothesis, HypothesisLedger
from agi_core.skill_acquisition import LearningCurve, transfer_gain, generality_profile
from agi_core.counterfactual import CausalModel, Variable

def test_ledger_identifies_true_hypothesis():
    led = HypothesisLedger()
    led.add(Hypothesis("even", 0.5, {"probe": {"yes": 0.9, "no": 0.1}}))
    led.add(Hypothesis("odd", 0.5, {"probe": {"yes": 0.1, "no": 0.9}}))
    led.observe("probe", "yes"); led.observe("probe", "yes")
    name, p = led.best(); assert name == "even" and p > 0.9

def test_information_gain_prefers_discriminating_experiment():
    led = HypothesisLedger()
    led.add(Hypothesis("a", 0.5, {"split": {"x": 0.95, "y": 0.05}, "same": {"x": 0.5, "y": 0.5}}))
    led.add(Hypothesis("b", 0.5, {"split": {"x": 0.05, "y": 0.95}, "same": {"x": 0.5, "y": 0.5}}))
    assert led.choose_experiment(["same", "split"]) == "split"
    assert led.expected_information_gain("split") > led.expected_information_gain("same")

def test_skill_efficiency_rewards_faster_learning():
    fast = LearningCurve("t", [(0,0.1),(5,0.85),(10,0.9)])
    slow = LearningCurve("t2", [(0,0.1),(500,0.85),(1000,0.9)])
    assert fast.efficiency() > slow.efficiency()
    assert transfer_gain(slow, fast) > 0.9
    prof = generality_profile([fast, slow]); assert prof["tasks_solved"] == 2

def test_counterfactual_intervention_differs_from_observation():
    m = CausalModel()
    m.add(Variable("rain", base=1.0))
    m.add(Variable("sprinkler", parents=["rain"], func=lambda v: 1.0 - v["rain"]))
    m.add(Variable("wet", parents=["rain","sprinkler"], func=lambda v: max(v["rain"], v["sprinkler"])))
    # factual: rain=1 -> sprinkler off, wet=1. do(rain=0): sprinkler on, still wet.
    cf = m.counterfactual({"rain": 1.0}, {"rain": 0.0}, "wet")
    assert cf["factual"] == 1.0 and cf["counterfactual"] == 1.0
    cf2 = m.counterfactual({"rain": 1.0}, {"sprinkler": 0.0, "rain": 0.0}, "wet")
    assert cf2["counterfactual"] == 0.0
