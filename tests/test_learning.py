from agi_core.learning import QLearner, DynaAgent, Consolidator
from agi_core.procedural import Production, ProceduralMemory, SkillLibrary
from agi_core.inference import Rule, ForwardChainer, CausalGraph, analogy
from agi_core.activation import Chunk, ActivationMemory
from agi_core.memory import EpisodicMemory, SemanticMemory, Episode

def test_q_learning():
    q=QLearner(alpha=1.0,gamma=0.0,epsilon=0.0)
    q.update("s","a",1.0,"s2",[])
    assert q.value("s","a")==1.0 and q.best_action("s",["a","b"])=="a"

def test_dyna_planning_propagates_value():
    d=DynaAgent(planning_steps=50,seed=1,alpha=0.5,gamma=0.9,epsilon=0.0)
    d.observe("s1","go",0.0,"s2",["go"])
    for _ in range(5): d.observe("s2","go",1.0,"goal",[])
    assert d.learner.value("s1","go")>0  # imagined replay propagated value

def test_consolidation():
    ep=EpisodicMemory(); sem=SemanticMemory()
    for _ in range(3): ep.record(Episode("rain","carry umbrella","dry",1.0))
    assert Consolidator().consolidate(ep,sem)==1
    assert sem.query(subject="rain")

def test_productions_and_skills():
    pm=ProceduralMemory()
    pm.add(Production("greet",{"user_present":True},"say hello"))
    assert pm.select({"user_present":True}).action=="say hello"
    assert pm.select({"user_present":False}) is None
    lib=SkillLibrary()
    assert lib.compile_from_trace("make tea",["boil","pour"],True)
    assert lib.compile_from_trace("bad",["x"],False) is None

def test_inference_and_causal():
    fc=ForwardChainer()
    fc.add_rule(Rule(("cat is mammal",),"cat is animal"))
    fc.add_rule(Rule(("cat is animal",),"cat needs food"))
    assert fc.infer({"cat is mammal"})==["cat is animal","cat needs food"]
    g=CausalGraph(); g.add("rain","wet ground",0.9); g.add("wet ground","slippery",0.8)
    assert abs(g.effects_of("rain")["slippery"]-0.72)<1e-9
    assert g.intervene("wet ground")==["rain"]
    assert analogy({"orbits":"planet"},{"orbits":"electron"})=={"orbits":("planet","electron")}

def test_activation_recency_and_fan():
    m=ActivationMemory(threshold=-5)
    m.store(Chunk("old",{"kind":"animal"})); m.store(Chunk("new",{"kind":"animal"}))
    import time
    m.chunks["old"].access_times=[time.time()-100000]
    assert m.retrieve(cues=["animal"]).name=="new"
