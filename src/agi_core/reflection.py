"""Reflection: verbal self-critique stored in episodic memory (Reflexion).

After a failed attempt the agent writes a short lesson; lessons are
retrieved before the next attempt. No weight updates involved.
"""
from __future__ import annotations

class Reflector:
    def __init__(self):
        self.lessons=[]
    def reflect(self, task, action, outcome, reward):
        if reward>=0:
            lesson=f"On '{task}', '{action}' worked ({outcome}); repeat similar approach."
        else:
            lesson=(f"On '{task}', '{action}' failed ({outcome}); "
                    f"avoid it and try a different approach next time.")
        self.lessons.append({"task":task,"lesson":lesson,"reward":reward})
        return lesson
    def lessons_for(self, task, k=3):
        words=set(task.lower().split())
        scored=[]
        for entry in self.lessons:
            overlap=len(words & set(entry["task"].lower().split()))
            scored.append((overlap,entry["lesson"]))
        return [l for s,l in sorted(scored,key=lambda x:-x[0])[:k] if s>0]
    def should_retry_differently(self, task, action):
        return any(action in e["lesson"] and e["reward"]<0 and
                   set(task.lower().split()) & set(e["task"].lower().split())
                   for e in self.lessons)
