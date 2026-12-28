from agi_core import Agent
from agi_core.evaluation import default_suite, EvalSuite
print(EvalSuite.report(default_suite(Agent).run()))
