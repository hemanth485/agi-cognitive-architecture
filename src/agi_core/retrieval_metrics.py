"""Retrieval evaluation: Recall@k, MRR, nDCG. Small labelled sets, honest n.

Invariants: every metric lies in [0, 1] for any ranked list -- including
one with duplicate ids from a buggy retriever -- and ``k`` must be
positive (a negative k would slice from the end and silently inflate
scores).  Relevance grades must be finite and >= 0.
"""
from __future__ import annotations
import math

def _check(ranked, k: int | None = None) -> list:
    if isinstance(ranked, (str, bytes)):
        raise TypeError("ranked must be a list of doc ids, not a string")
    if k is not None and k <= 0:
        raise ValueError("k must be positive")
    return list(ranked)

def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    ranked = _check(ranked, k)
    if not relevant: return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)

def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(_check(ranked), start=1):
        if d in relevant: return 1.0 / i
    return 0.0

def ndcg_at_k(ranked: list[str], relevance: dict[str, float], k: int) -> float:
    ranked = _check(ranked, k)
    for grade in relevance.values():
        if not math.isfinite(grade) or grade < 0:
            raise ValueError("relevance grades must be finite and >= 0")
    # Dedupe keeping first occurrence: counting a repeated doc's gain at
    # every rank pushes nDCG above 1, which no ranking can legitimately do.
    seen, unique = set(), []
    for d in ranked:
        if d not in seen:
            seen.add(d); unique.append(d)
    dcg = sum(relevance.get(d, 0.0) / math.log2(i + 1) for i, d in enumerate(unique[:k], start=1))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 1) for i, v in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0

def evaluate_retriever(search_fn, cases: list[dict], k: int = 5) -> dict:
    """cases: [{"query": str, "relevant": [doc_id, ...]}]"""
    if k <= 0:
        raise ValueError("k must be positive")
    if not cases: return {"n": 0}
    recalls, rrs, ndcgs = [], [], []
    for c in cases:
        if isinstance(c["relevant"], (str, bytes)):
            raise TypeError("relevant must be a list of doc ids, not a string")
        ranked = [str(r["id"]) if isinstance(r, dict) else str(getattr(r, "id", r)) for r in search_fn(c["query"], k)]
        rel = set(map(str, c["relevant"]))
        recalls.append(recall_at_k(ranked, rel, k)); rrs.append(reciprocal_rank(ranked, rel))
        ndcgs.append(ndcg_at_k(ranked, {d: 1.0 for d in rel}, k))
    n = len(cases)
    return {"n": n, "k": k, "recall_at_k": sum(recalls)/n, "mrr": sum(rrs)/n, "ndcg_at_k": sum(ndcgs)/n}
