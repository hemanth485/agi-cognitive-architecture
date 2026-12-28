"""Compute-optimal test-time allocation (Snell et al. 2024/ICLR2025):
strategy depends on difficulty; hardest prompts gain little from more samples.
"""
def allocate(difficulty: float, budget: int) -> dict:
    d = max(0.0, min(1.0, difficulty))
    if d < 0.2: return {"strategy": "sequential_revision", "samples": max(1, budget//4)}
    if d < 0.8: return {"strategy": "beam_search_verifier", "samples": budget}
    return {"strategy": "abstain_or_escalate", "samples": max(1, budget//8)}
