from agi_core.compute_allocation import allocate
def test_allocate_by_difficulty():
    assert allocate(0.1, 64)["strategy"] == "sequential_revision"
    assert allocate(0.5, 64)["strategy"] == "beam_search_verifier"
    assert allocate(0.95, 64)["samples"] < 64
