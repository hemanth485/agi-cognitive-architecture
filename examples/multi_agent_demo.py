"""Two agents coordinate through explicit messages."""
from agi_core import Agent
from agi_core.multi_agent import AgentSociety, Message, negotiate

society = AgentSociety()
society.add(Agent("planner")); society.add(Agent("runner"))
society.send(Message("planner","runner","propose","run 5k at 6am"))
print("runner inbox:", society.inbox("runner")[0].content)
print("agreed:", negotiate(["5k 6am","10k 7am"],["10k 7am","5k 8am"]))
