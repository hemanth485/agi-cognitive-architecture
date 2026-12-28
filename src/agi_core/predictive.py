"""Predictive coding + discrete active inference (toy, exact, falsifiable).

Predictive coding (Rao & Ballard, 1999): top-down predictions, bottom-up
precision-weighted prediction errors. Active inference (Friston, 2010):
policies scored by expected free energy = pragmatic + epistemic value.
Only claims what this specific generative model computes.
"""
from __future__ import annotations
import math

class PredictiveCoder:
    """Gaussian belief updated by precision-weighted prediction error."""
    def __init__(self, prior_mean=0.0, prior_precision=1.0, sensory_precision=1.0):
        self.mean=prior_mean; self.precision=prior_precision
        self.sensory_precision=sensory_precision; self.errors=[]
    def predict(self): return self.mean
    def update(self, observation):
        error=observation-self.mean
        self.errors.append(error)
        # Bayesian update for Gaussians: precision-weighted average
        new_precision=self.precision+self.sensory_precision
        self.mean=(self.precision*self.mean+self.sensory_precision*observation)/new_precision
        self.precision=new_precision
        return {"prediction_error":error,"belief":self.mean,"precision":self.precision}
    def surprise(self, observation):
        """Negative log-likelihood under current belief (approx)."""
        var=1.0/self.precision
        return 0.5*math.log(2*math.pi*var)+((observation-self.mean)**2)/(2*var)

class ActiveInferenceAgent:
    """Discrete active inference over a small state space.

    A: P(observation | state) as dict state -> {obs: prob}
    B: P(next_state | state, action)
    C: preferences over observations (log-probabilities)
    D: prior over states
    """
    def __init__(self, A, B, C, D):
        self.A=A; self.B=B; self.C=C; self.beliefs=dict(D)
    def infer_state(self, observation):
        posterior={}
        for state,prior in self.beliefs.items():
            likelihood=self.A.get(state,{}).get(observation,1e-9)
            posterior[state]=prior*likelihood
        total=sum(posterior.values()) or 1.0
        self.beliefs={s:p/total for s,p in posterior.items()}
        return dict(self.beliefs)
    def expected_free_energy(self, action):
        """Lower is better: -pragmatic value - epistemic value."""
        pragmatic=0.0; epistemic=0.0
        for state,p_state in self.beliefs.items():
            for nxt,p_trans in self.B.get((state,action),{}).items():
                for obs,p_obs in self.A.get(nxt,{}).items():
                    p=p_state*p_trans*p_obs
                    pragmatic+=p*self.C.get(obs,0.0)
                    if p_obs>0: epistemic+=p*(-math.log(p_obs))
        return -pragmatic - 0.1*epistemic
    def choose_action(self, actions):
        return min(actions, key=self.expected_free_energy) if actions else None
    def act(self, action):
        new={}
        for state,p in self.beliefs.items():
            for nxt,p_trans in self.B.get((state,action),{}).items():
                new[nxt]=new.get(nxt,0.0)+p*p_trans
        if new: self.beliefs=new
        return dict(self.beliefs)
