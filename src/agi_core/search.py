"""Search: BFS, A*, and Monte Carlo tree search (lite).

Planning as search in a problem space (Soar; MuZero-style tree search
over a learned model, here over an explicit transition function).
"""
from __future__ import annotations
import heapq, math, random
from collections import deque

def bfs(start, goal, neighbours):
    """neighbours(state) -> iterable of (action, next_state)"""
    queue=deque([(start,[])]); seen={start}
    while queue:
        state,path=queue.popleft()
        if state==goal: return path
        for action,nxt in neighbours(state):
            if nxt not in seen:
                seen.add(nxt); queue.append((nxt,path+[action]))
    return None

def astar(start, goal, neighbours, heuristic):
    """neighbours(state) -> (action,next,cost); heuristic(state)->estimate"""
    open_heap=[(heuristic(start),0,start,[])]; best={start:0}
    while open_heap:
        _,cost,state,path=heapq.heappop(open_heap)
        if state==goal: return path,cost
        if cost>best.get(state,float("inf")): continue
        for action,nxt,step in neighbours(state):
            new=cost+step
            if new<best.get(nxt,float("inf")):
                best[nxt]=new
                heapq.heappush(open_heap,(new+heuristic(nxt),new,nxt,path+[action]))
    return None,float("inf")

class MCTSNode:
    def __init__(self,state,parent=None,action=None):
        self.state=state; self.parent=parent; self.action=action
        self.children={}; self.visits=0; self.value=0.0
    def ucb(self, exploration=1.4):
        if self.visits==0: return float("inf")
        return self.value/self.visits + exploration*math.sqrt(math.log(self.parent.visits)/self.visits)

def mcts(root_state, actions_fn, transition_fn, reward_fn, iterations=200, seed=None, terminal_fn=None, horizon=10, discount=0.95):
    """actions_fn(state)->[actions]; transition_fn(state,action)->state;
    reward_fn(state)->float. Returns best action by visit count."""
    rng=random.Random(seed); root=MCTSNode(root_state)
    for _ in range(iterations):
        node=root
        while node.children and len(node.children)==len(actions_fn(node.state)):
            node=max(node.children.values(), key=lambda n:n.ucb())
        untried=[a for a in actions_fn(node.state) if a not in node.children]
        if untried:
            a=rng.choice(untried)
            child=MCTSNode(transition_fn(node.state,a),node,a)
            node.children[a]=child; node=child
        # rollout
        state=node.state; total=reward_fn(state)
        for step in range(horizon):
            if terminal_fn and terminal_fn(state): break
            acts=actions_fn(state)
            if not acts: break
            state=transition_fn(state,rng.choice(acts))
            total+=(discount**(step+1))*reward_fn(state)
        while node is not None:
            node.visits+=1; node.value+=total; node=node.parent
    if not root.children: return None
    return max(root.children.items(), key=lambda kv:kv[1].visits)[0]
