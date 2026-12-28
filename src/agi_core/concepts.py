"""Concept learning: prototypes, exemplars, few-shot classification.

Lake et al. (2017): people learn rich concepts from few examples.
Prototype model = average of examples; exemplar model = nearest stored
example. Both are transparent baselines for few-shot experiments.
"""
from __future__ import annotations
import math

def _dist(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

class PrototypeClassifier:
    def __init__(self): self.prototypes={}; self.counts={}
    def learn(self, label, vector):
        if label not in self.prototypes:
            self.prototypes[label]=list(vector); self.counts[label]=1
        else:
            n=self.counts[label]
            self.prototypes[label]=[(p*n+v)/(n+1)
                                    for p,v in zip(self.prototypes[label],vector)]
            self.counts[label]=n+1
    def classify(self, vector):
        if not self.prototypes: return None
        return min(self.prototypes, key=lambda l:_dist(vector,self.prototypes[l]))

class ExemplarClassifier:
    def __init__(self): self.examples=[]
    def learn(self, label, vector): self.examples.append((label,list(vector)))
    def classify(self, vector, k=1):
        if not self.examples: return None
        ranked=sorted(self.examples, key=lambda e:_dist(vector,e[1]))[:k]
        from collections import Counter
        return Counter(label for label,_ in ranked).most_common(1)[0][0]
