from agi_core.trajectory import Trajectory, Step

def test_trajectory_budget_and_loop():
    t=Trajectory(max_steps=3,max_cost=10)
    for _ in range(3): t.add(Step("retry","failed",cost=4,ok=False))
    s=t.summary()
    assert s["budget_exhausted"] and s["looping"] and s["failures"]==3
