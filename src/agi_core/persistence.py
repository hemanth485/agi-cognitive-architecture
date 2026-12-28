"""Persistence: save/load agent memory to JSON (inspectable, portable)."""
from __future__ import annotations
import json, pathlib

def save_agent(agent, path):
    data={
        "name": agent.name, "state": agent.state,
        "episodes":[{"observation":e.observation,"action":e.action,
                     "outcome":e.outcome,"reward":e.reward,"timestamp":e.timestamp}
                    for e in agent.episodic.episodes],
        "facts":[{"subject":f.subject,"predicate":f.predicate,"obj":f.obj,
                  "confidence":f.confidence,"source":f.source}
                 for f in agent.semantic.facts],
        "workspace": agent.working.broadcast(),
    }
    pathlib.Path(path).write_text(json.dumps(data, indent=2))
    return path

def load_agent(agent, path):
    from .memory import Episode, Fact
    data=json.loads(pathlib.Path(path).read_text())
    agent.name=data.get("name",agent.name); agent.state=data.get("state","idle")
    for e in data.get("episodes",[]):
        agent.episodic.record(Episode(e["observation"],e["action"],e["outcome"],
                                      e["reward"],e.get("timestamp",0)))
        agent.world.observe(e["observation"],e["action"],e["outcome"],e["reward"])
    for f in data.get("facts",[]):
        agent.semantic.add(Fact(f["subject"],f["predicate"],f["obj"],
                                f.get("confidence",1.0),f.get("source","loaded")))
    return agent
