"""Multi-agent: message passing, roles, simple negotiation.

Agents keep separate memories (separate minds); coordination happens
through explicit messages, so beliefs can diverge and be reconciled.
"""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class Message:
    sender: str; receiver: str; performative: str; content: str
    # performatives: inform, request, propose, accept, reject, query

class AgentSociety:
    def __init__(self):
        self.agents={}; self.inboxes={}; self.history=[]
    def add(self,agent):
        self.agents[agent.name]=agent; self.inboxes[agent.name]=[]
    def send(self,msg: Message):
        if msg.receiver not in self.agents: raise KeyError(msg.receiver)
        self.inboxes[msg.receiver].append(msg); self.history.append(msg)
    def inbox(self,name): return list(self.inboxes.get(name,[]))
    def broadcast(self,sender,performative,content):
        for name in self.agents:
            if name!=sender:
                self.send(Message(sender,name,performative,content))

def negotiate(offers_a, offers_b):
    """Find a mutually acceptable offer (intersection), preferring A's order."""
    set_b=set(offers_b)
    for offer in offers_a:
        if offer in set_b: return offer
    return None

def majority_vote(votes: dict):
    """votes: agent -> choice. Returns winning choice or None on tie."""
    from collections import Counter
    if not votes: return None
    counts=Counter(votes.values())
    top=counts.most_common()
    if len(top)>1 and top[0][1]==top[1][1]: return None
    return top[0][0]
