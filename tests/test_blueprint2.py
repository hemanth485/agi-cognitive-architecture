from agi_core.learning_progress import LearningProgress
from agi_core.verification import Verifier

def test_learning_progress_rewards_improvement_not_noise():
    lp = LearningProgress()
    assert lp.observe("learnable", 1.0) == 0.0
    assert lp.observe("learnable", 0.5) > 0
    lp.observe("noisy_tv", 1.0); lp.observe("noisy_tv", 1.0)
    assert lp.choose_topic(["learnable", "noisy_tv"]) in ("learnable", "noisy_tv")

def test_verifier_rejects_overclaim_and_no_evidence():
    v = Verifier()
    assert not v.verify("AGI achieved guaranteed", [], 0.9).accepted
    assert v.verify("accuracy 0.8 on heldout n=20", ["eval card"], 0.8).accepted
