"""Continual-learning metrics: R-matrix, forgetting, transfer. No AGI score."""
def metrics(r: list[list[float]]) -> dict:
    """r[i][j] = accuracy on task j after training task i."""
    n = len(r)
    if n == 0: return {}
    avg = sum(r[-1]) / n
    forgetting = []
    for j in range(n-1):
        best = max(r[i][j] for i in range(n-1))
        forgetting.append(best - r[-1][j])
    return {"average_accuracy": avg,
            "mean_forgetting": sum(forgetting)/len(forgetting) if forgetting else 0.0,
            "backward_transfer": -sum(forgetting)/len(forgetting) if forgetting else 0.0}
