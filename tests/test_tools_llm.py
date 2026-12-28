import tempfile, os
from agi_core.tools import ToolRegistry, Tool, default_tools
from agi_core.llm import MockBackend, ReActLoop
from agi_core.language import parse_intent, DialogueState, summarise
from agi_core.embeddings import VectorStore, cosine
from agi_core import Agent, Goal
from agi_core.persistence import save_agent, load_agent

def test_tools_safety_and_calc():
    r=default_tools(ToolRegistry())
    assert r.call("calculator",{"expression":"2+3*4"}).result==14
    assert not r.call("calculator",{}).ok
    assert not r.call("nope").ok
    r.register(Tool("send_money","pay",lambda amount: amount,("amount",),risk=0.9))
    assert not r.call("send_money",{"amount":5}).ok
    assert r.call("send_money",{"amount":5},approved=True).ok

def test_react_loop():
    r=default_tools(ToolRegistry())
    backend=MockBackend({"task": "Action: calculator(6*7)"})
    # first call returns action, then default; use stateful backend instead
    class Seq(MockBackend):
        def __init__(self): super().__init__(); self.n=0
        def complete(self,prompt,system=""):
            self.n+=1
            from agi_core.llm import LLMResponse
            return LLMResponse("Action: calculator(6*7)" if self.n==1 else "Final: 42")
    out=ReActLoop(Seq(),r).run("compute")
    assert out["answer"]=="42" and out["trace"][0]["observation"]=="42"

def test_language():
    assert parse_intent("Hello there")== "greeting"
    assert parse_intent("What is this?")=="question"
    d=DialogueState(); d.add("user","hi"); assert d.last_intent()=="greeting"
    s=summarise(["Cats sleep a lot. Dogs bark. Cats purr and sleep."],1)
    assert "Cats" in s

def test_vector_store():
    vs=VectorStore()
    vs.add("the cat sat on the mat"); vs.add("stocks fell sharply today")
    assert "cat" in vs.search("cat mat")[0][0]

def test_persistence_roundtrip():
    a=Agent(); a.perceive("rainy day"); a.learn("carry umbrella","stayed dry",1.0)
    with tempfile.TemporaryDirectory() as td:
        p=os.path.join(td,"agent.json"); save_agent(a,p)
        b=load_agent(Agent(),p)
    assert len(b.episodic.episodes)==1 and b.semantic.query(subject="rainy day")
