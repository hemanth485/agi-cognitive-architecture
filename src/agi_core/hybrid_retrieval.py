"""Hybrid retrieval: BM25 lexical + TF-IDF vector, fused with Reciprocal Rank Fusion.

Research basis: lexical search catches exact tokens, dense/vector catches
paraphrase; RRF fuses incompatible score scales by rank only. Evaluate with
Recall@k / MRR / nDCG (see retrieval_metrics) rather than vibes.
"""
from __future__ import annotations
import math, re
from collections import Counter, defaultdict
from .vector_memory import VectorMemory

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: dict[str, str] = {}
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.docs:
            for t in set(_tokens(self.docs[doc_id])): self._df[t] -= 1
        toks = _tokens(text); self.docs[doc_id] = text; self._tf[doc_id] = Counter(toks)
        for t in set(toks): self._df[t] += 1
    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self.docs: return []
        avg = sum(sum(c.values()) for c in self._tf.values()) / len(self.docs)
        scores = defaultdict(float); n = len(self.docs)
        for term in _tokens(query):
            df = self._df.get(term, 0)
            if not df: continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, tf in self._tf.items():
                f = tf.get(term, 0)
                if not f: continue
                dl = sum(tf.values())
                scores[doc_id] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / max(avg, 1e-9)))
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])

class HybridRetriever:
    """Combines VectorMemory search with BM25 over the same documents."""
    def __init__(self, memory: VectorMemory | None = None):
        self.memory = memory or VectorMemory()
        self.bm25 = BM25Index()
        self._texts: dict[str, str] = {}
    def add(self, text: str, doc_id: str | None = None, **metadata) -> str:
        doc_id = self.memory.add(text, metadata=metadata or None, doc_id=doc_id)
        # VectorMemory.add may return id or Document depending on version; normalise
        doc_id = getattr(doc_id, "id", doc_id)
        self.bm25.add(str(doc_id), text); self._texts[str(doc_id)] = text
        return str(doc_id)
    def search(self, query: str, k: int = 5, candidates: int = 20) -> list[dict]:
        vec = self.memory.search(query, k=candidates)
        vec_ids = [str(getattr(r, "id", getattr(getattr(r, "document", None), "id", r))) for r in vec]
        bm_ids = [d for d, _ in self.bm25.search(query, k=candidates)]
        fused = reciprocal_rank_fusion([vec_ids, bm_ids])[:k]
        return [{"id": d, "score": s, "text": self._texts.get(d, "")} for d, s in fused]
