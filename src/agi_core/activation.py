"""ACT-R style activation: base-level learning + spreading activation.

B_i = ln(sum_j t_j^-d)  (frequency/recency, power-law forgetting)
A_i = B_i + sum_j W_j * S_ji   (context cues, fan effect)
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass, field

@dataclass
class Chunk:
    name: str
    slots: dict = field(default_factory=dict)
    access_times: list = field(default_factory=list)
    def touch(self, when=None): self.access_times.append(when or time.time())

def base_level(chunk: Chunk, now=None, decay=0.5):
    now = now or time.time()
    total=sum(max(1e-6, now-t)**-decay for t in chunk.access_times)
    return math.log(total) if total>0 else -10.0

class ActivationMemory:
    def __init__(self, threshold=-1.0):
        self.chunks={}; self.threshold=threshold
    def store(self, chunk: Chunk):
        chunk.touch(); self.chunks[chunk.name]=chunk
    def activation(self, chunk, cues=(), now=None):
        a=base_level(chunk, now)
        for cue in cues:
            fan=sum(1 for c in self.chunks.values() if cue in c.slots.values())
            if cue in chunk.slots.values() and fan:
                a += 1.0 - math.log(fan)   # fan effect
        return a
    def retrieve(self, cues=(), now=None):
        if not self.chunks: return None
        best=max(self.chunks.values(), key=lambda c:self.activation(c,cues,now))
        if self.activation(best,cues,now) < self.threshold: return None
        best.touch(now); return best
