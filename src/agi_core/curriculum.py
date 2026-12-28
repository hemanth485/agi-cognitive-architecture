"""Automatic curriculum: propose next task at the edge of competence.

Voyager-style: choose tasks neither trivial nor impossible, based on
recorded success rates (zone of proximal development).
"""
from __future__ import annotations

class Curriculum:
    def __init__(self, tasks):
        self.tasks=list(tasks); self.stats={t:[0,0] for t in self.tasks}  # attempts, successes
    def record(self, task, success):
        if task not in self.stats: self.stats[task]=[0,0]; self.tasks.append(task)
        self.stats[task][0]+=1; self.stats[task][1]+=int(success)
    def success_rate(self, task):
        a,s=self.stats.get(task,[0,0]); return (s+1)/(a+2)
    def next_task(self, target=0.5):
        """Task whose success rate is closest to target (not mastered, not hopeless)."""
        if not self.tasks: return None
        return min(self.tasks, key=lambda t: abs(self.success_rate(t)-target))
    def mastered(self, threshold=0.85):
        return [t for t in self.tasks if self.stats[t][0]>=3 and self.success_rate(t)>=threshold]
