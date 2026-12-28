from agi_core import Agent, Goal
from agi_core.cognitive_cycle import CognitiveCycle
from agi_core.config import AgentConfig
from agi_core.cli import main

def test_cognitive_cycle_and_impasse():
    cycle=CognitiveCycle(Agent())
    trace=cycle.step("Urgent: server error?",Goal("fix server"),["restart","inspect_logs"])
    assert trace["workspace"] and trace["action"] in ("restart","inspect_logs")
    trace2=cycle.step("nothing to do",Goal("idle"),[])
    assert trace2["impasse"]=="no-operator" and cycle.impasses==1
    out=cycle.learn(Goal("fix server"),"inspect_logs","found bug",1.0)
    assert "worked" in out["lesson"]

def test_config_roundtrip():
    c=AgentConfig.from_dict({"learning_rate":0.2,"unknown":1})
    assert c.learning_rate==0.2 and c.to_dict()["discount"]==0.95

def test_cli(capsys):
    assert main(["eval"])==0
    assert "memory_recall" in capsys.readouterr().out
    assert main(["modules"])==0
    assert "cognitive_cycle" in capsys.readouterr().out
    assert main(["demo"])==0
