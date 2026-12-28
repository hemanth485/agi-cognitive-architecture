"""Retrieval evaluation: Recall@k, MRR, nDCG. Small labelled sets, honest n."""
from __future__ import annotations
import math

def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant: return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)

def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant: return 1.0 / i
    return 0.0

def ndcg_at_k(ranked: list[str], relevance: dict[str, float], k: int) -> float:
    dcg = sum(relevance.get(d, 0.0) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 1) for i, v in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0

def evaluate_retriever(search_fn, cases: list[dict], k: int = 5) -> dict:
    """cases: [{"query": str, "relevant": [doc_id, ...]}]"""
    if not cases: return {"n": 0}
    recalls, rrs, ndcgs = [], [], []
    for c in cases:
        ranked = [str(r["id"]) if isinstance(r, dict) else str(getattr(r, "id", r)) for r in search_fn(c["query"], k)]
        rel = set(map(str, c["relevant"]))
        recalls.append(recall_at_k(ranked, rel, k)); rrs.append(reciprocal_rank(ranked, rel))
        ndcgs.append(ndcg_at_k(ranked, {d: 1.0 for d in rel}, k))
    n = len(cases)
    return {"n": n, "k": k, "recall_at_k": sum(recalls)/n, "mrr": sum(rrs)/n, "ndcg_at_k": sum(ndcgs)/n}
