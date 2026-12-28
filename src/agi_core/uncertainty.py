"""Uncertainty: entropy, ensembles, disagreement, information gain."""
from __future__ import annotations
import math
from collections import Counter

def entropy(distribution):
    return -sum(p*math.log2(p) for p in distribution if p>0)

def disagreement(predictions):
    """Fraction of ensemble members disagreeing with the majority."""
    if not predictions: return 0.0
    majority=Counter(predictions).most_common(1)[0][1]
    return 1-majority/len(predictions)

def information_gain(prior, posterior):
    """KL(posterior || prior) in bits: how much beliefs moved."""
    total=0.0
    for key,p in posterior.items():
        q=prior.get(key,1e-9)
        if p>0: total+=p*math.log2(p/q)
    return total

class UncertaintyEstimator:
    def __init__(self): self.history=[]
    def estimate(self, distribution):
        e=entropy(list(distribution.values()))
        max_e=math.log2(len(distribution)) if len(distribution)>1 else 1.0
        normalised=e/max_e if max_e else 0.0
        self.history.append(normalised)
        return normalised
    def should_explore(self, distribution, threshold=0.6):
        return self.estimate(distribution)>threshold
