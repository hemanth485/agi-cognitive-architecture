"""Toy environments for evaluation: gridworld, bandit, blocks-lite."""
from __future__ import annotations
import random

class GridWorld:
    """Deterministic grid with walls, start and goal. State = (x,y)."""
    ACTIONS={"up":(0,-1),"down":(0,1),"left":(-1,0),"right":(1,0)}
    def __init__(self,width=5,height=5,walls=(),start=(0,0),goal=(4,4)):
        self.width=width; self.height=height; self.walls=set(walls)
        self.start=start; self.goal=goal; self.state=start; self.steps=0
    def reset(self): self.state=self.start; self.steps=0; return self.state
    def actions(self): return list(self.ACTIONS)
    def step(self,action):
        dx,dy=self.ACTIONS[action]
        nxt=(self.state[0]+dx,self.state[1]+dy); self.steps+=1
        if 0<=nxt[0]<self.width and 0<=nxt[1]<self.height and nxt not in self.walls:
            self.state=nxt
        done=self.state==self.goal
        reward=1.0 if done else -0.01
        return self.state,reward,done
    def neighbours(self,state):
        out=[]
        for a,(dx,dy) in self.ACTIONS.items():
            nxt=(state[0]+dx,state[1]+dy)
            if 0<=nxt[0]<self.width and 0<=nxt[1]<self.height and nxt not in self.walls:
                out.append((a,nxt))
        return out

class MultiArmedBandit:
    def __init__(self,means,seed=None):
        self.means=list(means); self.rng=random.Random(seed); self.pulls=[0]*len(means)
    def pull(self,arm):
        self.pulls[arm]+=1
        return self.rng.gauss(self.means[arm],1.0)
    @property
    def best_arm(self): return max(range(len(self.means)),key=lambda i:self.means[i])
