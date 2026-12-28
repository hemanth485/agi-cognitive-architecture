"""The cognitive cycle: predict -> compete -> decide -> act -> learn.

Synthesis of the Common Model of Cognition (working/declarative/
procedural memory, serial cycle), Global Workspace competition/broadcast,
Soar impasses, and predictive-processing prediction error. Every step is
logged in a trace so behaviour can be inspected and ablated.
"""
from __future__ import annotations
from .attention import AttentionMechanism, Bid
from .curiosity import CuriosityModule
from .drives import DriveSystem
from .events import Event, EventBus
from .perception import MultiModalPerceptor
from .reflection import Reflector

class CognitiveCycle:
    def __init__(self, agent, config=None):
        from .config import AgentConfig
        self.agent=agent; self.config=config or AgentConfig()
        self.perceptor=MultiModalPerceptor()
        self.attention=AttentionMechanism(self.config.workspace_capacity,
                                          self.config.ignition_threshold)
        self.drives=DriveSystem(); self.curiosity=CuriosityModule()
        self.reflector=Reflector(); self.bus=EventBus()
        self.cycle_count=0; self.impasses=0
    def step(self, observation, goal, candidate_actions):
        self.cycle_count+=1; agent=self.agent
        obs=self.perceptor.perceive(observation)
        predicted=None
        # 1. Predict + perceive
        agent.perceive(obs.raw, salience=obs.salience)
        # 2. Compete for the global workspace
        bids=[Bid("perception",obs.raw,obs.salience,0.7,obs.prediction_error)]
        for ep in agent.episodic.retrieve(obs.raw,k=2):
            bids.append(Bid("episodic",f"{ep.observation}->{ep.outcome}",0.5,0.6,0.3))
        drive_goal=self.drives.propose_goal()
        if drive_goal: bids.append(Bid("drives",drive_goal,0.6,0.5,0.4))
        for lesson in self.reflector.lessons_for(goal.name,k=1):
            bids.append(Bid("reflection",lesson,0.7,0.8,0.2))
        winners=self.attention.compete(bids)
        self.bus.publish(Event("broadcast",
            {"contents":[w.content for w in winners]},source="workspace"))
        # 3. Decide (impasse if no candidate actions: Soar-style subgoal)
        impasse=None
        if not candidate_actions:
            impasse="no-operator"; self.impasses+=1
            action="observe"
        else:
            result=agent.act(goal,candidate_actions); action=result["action"]
            if not result["allowed"]:
                impasse="blocked-action"; self.impasses+=1
        trace={"cycle":self.cycle_count,"observation":obs.raw,
               "salience":round(obs.salience,3),
               "prediction_error":round(obs.prediction_error,3),
               "workspace":[w.content for w in winners],
               "goal":goal.name,"action":action,"impasse":impasse,
               "drive_goal":drive_goal,
               "valence":round(self.drives.valence,3)}
        self.bus.publish(Event("cycle",trace,source="cognitive_cycle"))
        return trace
    def learn(self, goal, action, outcome, reward):
        self.agent.learn(action,outcome,reward)
        self.drives.register_outcome(reward); self.drives.tick()
        lesson=self.reflector.reflect(goal.name,action,outcome,reward)
        intrinsic=self.curiosity.intrinsic_reward(self.agent.state,None,outcome)
        return {"lesson":lesson,"intrinsic_reward":round(intrinsic,3)}
