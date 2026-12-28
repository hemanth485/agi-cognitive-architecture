"""Mental simulation: roll out candidate action sequences in the world model
before acting (imagination / Dyna-style planning at decision time)."""
from __future__ import annotations

class Simulator:
    def __init__(self, world_model, discount=0.95):
        self.world=world_model; self.discount=discount
    def rollout(self, state, actions):
        """Expected discounted return of an action sequence."""
        total=0.0; current=state; trace=[]
        for i,action in enumerate(actions):
            reward=self.world.expected_reward(current,action)
            total+=(self.discount**i)*reward
            dist=self.world.predict(current,action)
            nxt=max(dist,key=dist.get) if dist else current
            trace.append({"state":current,"action":action,
                          "expected_reward":reward,"predicted_next":nxt,
                          "distribution":dist})
            current=nxt
        return {"return":total,"trace":trace,"final_state":current}
    def compare(self, state, candidate_sequences):
        scored=[(self.rollout(state,seq)["return"],seq)
                for seq in candidate_sequences]
        return max(scored) if scored else (0.0,[])
