from agi_core.novelty import NoveltyDetector
from agi_core.autotelic import AutotelicCurriculum
from agi_core.debate import Candidate, Debate
from agi_core.dream_replay import DreamReplay, Experience

def test_novelty_abstains_on_shift():
    d = NoveltyDetector(threshold=3.0); d.fit([[0.0,0.0],[0.1,-0.1],[-0.1,0.1],[0.0,0.2]])
    assert d.decide([0.0,0.0])["action"] == "act"
    assert d.decide([10.0,10.0])["action"] == "abstain_and_explore"

def test_autotelic_picks_goldilocks():
    c = AutotelicCurriculum(); c.propose(["easy","medium","hard"])
    for _ in range(5): c.goals["easy"].record(1.0)
    for s in [0,1,0,1,1]: c.goals["medium"].record(float(s))
    for _ in range(5): c.goals["hard"].record(0.0)
    assert c.next_goal().name == "medium"
    assert "easy" in c.mastered()

def test_debate_judge_uses_verification_not_fluency():
    debate = Debate({"has_number": lambda a: any(ch.isdigit() for ch in a),
                     "short": lambda a: len(a) < 20})
    fluent = Candidate("a", "a very long fluent answer with no digits at all here")
    correct = Candidate("b", "42")
    assert debate.evaluate([fluent, correct]).answer == "42"

def test_dream_replay_learns_rules_and_forgets():
    dr = DreamReplay()
    dr.store(Experience("s1","good",1.0,surprise=0.9))
    dr.store(Experience("s1","bad",-1.0,surprise=0.1))
    dr.store(Experience("s2","go",0.5,surprise=0.8))
    out = dr.sleep(cycles=2)
    assert out["replayed"] == 2 and dr.act("s1") == "good"
