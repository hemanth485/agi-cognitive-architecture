"""Memory stream with recency/importance/relevance retrieval.

Park et al. (2023), Generative Agents: score = normalised recency
(exponential decay since last access) + importance (rated at write
time) + relevance (similarity to query). Reflection triggers when
cumulative recent importance crosses a threshold.
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass, field

@dataclass
class MemoryRecord:
    text: str
    importance: float = 5.0      # 1 mundane .. 10 poignant
    created: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    kind: str = "observation"    # observation|reflection|plan

class MemoryStream:
    def __init__(self, decay_per_hour=0.995, reflection_threshold=30.0):
        self.records=[]; self.decay=decay_per_hour
        self.reflection_threshold=reflection_threshold
        self._importance_since_reflection=0.0
    def add(self, text, importance=5.0, kind="observation", when=None):
        rec=MemoryRecord(text,importance,when or time.time(),when or time.time(),kind)
        self.records.append(rec)
        self._importance_since_reflection+=importance
        return rec
    def _recency(self, rec, now):
        hours=max(0.0,(now-rec.last_accessed)/3600)
        return self.decay**hours
    @staticmethod
    def _relevance(text, query):
        a=set(text.lower().split()); b=set(query.lower().split())
        return len(a&b)/max(1,len(a|b))
    @staticmethod
    def _normalise(values):
        lo,hi=min(values),max(values)
        if hi==lo: return [0.5]*len(values)
        return [(v-lo)/(hi-lo) for v in values]
    def retrieve(self, query, k=5, now=None):
        if not self.records: return []
        now=now or time.time()
        rec=self._normalise([self._recency(r,now) for r in self.records])
        imp=self._normalise([r.importance for r in self.records])
        rel=self._normalise([self._relevance(r.text,query) for r in self.records])
        scored=sorted(zip(self.records,rec,imp,rel),
                      key=lambda t:-(t[1]+t[2]+t[3]))[:k]
        for record,*_ in scored: record.last_accessed=now
        return [r for r,*_ in scored]
    def should_reflect(self):
        return self._importance_since_reflection>=self.reflection_threshold
    def reflect(self, summariser=None):
        """Synthesise recent records into a reflection stored in-stream."""
        recent=self.records[-20:]
        if summariser:
            text=summariser([r.text for r in recent])
        else:
            themes={}
            for r in recent:
                for w in set(r.text.lower().split()):
                    if len(w)>3: themes[w]=themes.get(w,0)+1
            top=sorted(themes,key=lambda w:-themes[w])[:3]
            text=f"Reflection: recurring themes are {', '.join(top)}."
        self._importance_since_reflection=0.0
        return self.add(text,importance=7.0,kind="reflection")

class TieredMemory:
    """MemGPT-style virtual context: working (RAM) / recall / archival (disk).

    Packer et al. (2023). Working context has a character budget; overflow
    pages out to recall storage. Archival is explicit long-term storage.
    """
    def __init__(self, working_budget=2000):
        self.working_budget=working_budget
        self.working=[]      # list of strings in "context"
        self.recall=[]       # paged-out history, searchable
        self.archival={}     # key -> text
    @property
    def working_size(self): return sum(len(x) for x in self.working)
    @property
    def memory_pressure(self): return self.working_size/self.working_budget
    def append_working(self, text):
        self.working.append(text); paged=0
        while self.working_size>self.working_budget and len(self.working)>1:
            self.recall.append(self.working.pop(0)); paged+=1
        return paged
    def search_recall(self, query, k=3):
        words=set(query.lower().split())
        scored=sorted(self.recall,
                      key=lambda t:-len(words & set(t.lower().split())))
        return [t for t in scored[:k] if words & set(t.lower().split())]
    def archive(self, key, text): self.archival[key]=text
    def retrieve_archival(self, key): return self.archival.get(key)
