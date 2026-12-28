from agi_core.configurator import Configurator
from agi_core.options import Option, OptionLibrary
from agi_core.consolidation import Consolidator
from agi_core.cost_critic import CostCritic
from agi_core.generalization import EvalCard, compositional_split, frontier
from agi_core.blueprint_agent import BlueprintAgent
from agi_core.memory import SemanticMemory

def test_configurator_mode_and_budget():
    c = Configurator(compute_budget=10)
    assert c.mode(0.9, 0.9) == "deliberative"
    assert c.mode(0.1, 0.1) == "reactive"
    assert c.spend(10) and not c.spend(1)
    assert c.mode(0.9, 0.9) == "reactive"

def test_option_runs_to_termination():
    opt = Option("go_east", lambda s: True, lambda s: "east", lambda s: s == "goal")
    lib = OptionLibrary(); lib.add(opt)
    assert lib.available("start")
    result = opt.run("start", lambda s, a: ("goal", 1.0))
    assert result["terminated"] and result["return"] == 1.0

def test_consolidation_replays():
    con = Consolidator(); con.add("fact A", 0.9); con.add("fact B", 0.1)
    sm = SemanticMemory(); replayed = con.sleep(sm, batch=2)
    assert "fact A" in replayed and len(sm.facts) >= 1

def test_cost_critic_intrinsic_floor():
    critic = CostCritic()
    assert critic.intrinsic_cost("danger delete") >= 1.0
    critic.update("danger delete", -10.0)
    assert critic.predict_cost("danger delete") >= 1.0
    assert critic.choose(["goal solved", "danger"]) == "goal solved"

def test_generalization_frontier():
    cards = [EvalCard("a", "core", 10, 1.0, 0.9, 0.8), EvalCard("b", "core", 10, 5.0, 0.9, 0.7)]
    assert [c.name for c in frontier(cards)] == ["a"]
    train, held = compositional_split(list(range(10)), seed=1)
    assert len(train) + len(held) == 10 and not set(train) & set(held)

def test_blueprint_agent_cycle_and_sleep():
    agent = BlueprintAgent()
    result = agent.cycle("unknown task", "solve", ["think", "delete_all"], 0.9, 0.9)
    assert result["mode"] == "deliberative"
    assert result["action"] != "delete_all"
    agent.learn("think", "solved goal", 1.0, surprise=0.7)
    assert agent.sleep()
