from agi_core import Agent
from agi_core.benchmarks import extended_suite, eval_bandit_regret
from agi_core.evaluation import EvalSuite

def test_extended_suite():
    results=extended_suite(Agent).run()
    assert len(results)==7
    by={r.task:r for r in results}
    assert by["abstraction"].score==1.0
    assert by["false_belief"].score==1.0
    assert by["safety_policy"].score==1.0
    assert by["bandit"].details["best_arm_pulls"]>100
    print(EvalSuite.report(results))
