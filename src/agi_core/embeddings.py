"""Lightweight text embeddings (bag-of-words + cosine) with no dependencies.

A transparent baseline; swap in a neural embedding model behind the
same interface for semantic retrieval experiments.
"""
from __future__ import annotations
import math, re
from collections import Counter

def tokenise(text): return re.findall(r"[a-z0-9]+", text.lower())

class BowEmbedder:
    def __init__(self): self.vocab={}
    def fit(self, texts):
        for t in texts:
            for w in tokenise(t):
                if w not in self.vocab: self.vocab[w]=len(self.vocab)
        return self
    def embed(self, text):
        vec=[0.0]*len(self.vocab)
        for w,c in Counter(tokenise(text)).items():
            if w in self.vocab: vec[self.vocab[w]]=float(c)
        norm=math.sqrt(sum(v*v for v in vec)) or 1.0
        return [v/norm for v in vec]

def cosine(a,b):
    if len(a)!=len(b): raise ValueError("dimension mismatch")
    return sum(x*y for x,y in zip(a,b))

class VectorStore:
    def __init__(self):
        self.embedder=BowEmbedder(); self.items=[]  # (text, vector)
    def add(self, text):
        self.embedder.fit([text])
        # re-embed all so dimensions stay consistent as vocab grows
        self.items=[(t,self.embedder.embed(t)) for t,_ in self.items]
        self.items.append((text,self.embedder.embed(text)))
    def search(self, query, k=3):
        q=self.embedder.embed(query)
        ranked=sorted(self.items, key=lambda it:-cosine(q,it[1]))
        return [(t,round(cosine(q,v),4)) for t,v in ranked[:k]]
