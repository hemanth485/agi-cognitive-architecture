"""Hybrid retrieval: BM25 lexical + TF-IDF vector, fused with Reciprocal Rank Fusion.

Research basis: lexical search catches exact tokens, dense/vector catches
paraphrase; RRF fuses incompatible score scales by rank only. Evaluate with
Recall@k / MRR / nDCG (see retrieval_metrics) rather than vibes.
"""
from __future__ import annotations
import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any
from .vector_memory import VectorMemory

def _tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    # Accent-fold (café -> cafe) and keep non-Latin scripts searchable:
    # a plain [a-z0-9] split silently drops e.g. CJK documents entirely.
    folded = "".join(c for c in unicodedata.normalize("NFKD", text.lower())
                     if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", folded)

def _require_positive_k(k: int, name: str = "k") -> None:
    # Matches VectorMemory.search: k <= 0 is a caller bug, and a negative
    # k would otherwise slice results from the end instead of failing.
    if k <= 0:
        raise ValueError(f"{name} must be positive")

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if not math.isfinite(k1) or k1 < 0:
            raise ValueError("k1 must be a finite number >= 0")
        if not math.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must be a finite number in [0, 1]")
        self.k1, self.b = k1, b
        self.docs: dict[str, str] = {}
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
    def add(self, doc_id: str, text: str) -> None:
        doc_id = str(doc_id)
        toks = _tokens(text)  # validate before mutating any state
        if doc_id in self.docs:
            for t in set(_tokens(self.docs[doc_id])):
                self._df[t] -= 1
                if self._df[t] <= 0: del self._df[t]
        self.docs[doc_id] = text; self._tf[doc_id] = Counter(toks)
        for t in set(toks): self._df[t] += 1
    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        _require_positive_k(k)
        terms = _tokens(query)
        if not self.docs or not terms: return []
        avg = sum(sum(c.values()) for c in self._tf.values()) / len(self.docs)
        scores = defaultdict(float); n = len(self.docs)
        for term in terms:
            df = self._df.get(term, 0)
            if not df: continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, tf in self._tf.items():
                f = tf.get(term, 0)
                if not f: continue
                dl = sum(tf.values())
                denom = f + self.k1 * (1 - self.b + self.b * dl / max(avg, 1e-9))
                scores[doc_id] += idf * f * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:k]

def reciprocal_rank_fusion(rankings: list[list[str]],
                           k: int = 60) -> list[tuple[str, float]]:
    if not math.isfinite(k) or k < 0:
        raise ValueError("k (RRF smoothing constant) must be finite and >= 0")
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen: continue  # a ranking lists each doc once
            seen.add(doc_id)
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])

class HybridRetriever:
    """Combines VectorMemory search with BM25 over the same documents.

    A supplied ``memory`` is used as-is -- including when it is empty
    (``VectorMemory`` is falsy via ``__len__``, so ``memory or ...``
    would silently swap in a disjoint store) and when it already holds
    documents, which are indexed into BM25 up front so their text and
    lexical matches are not missing from hybrid results.
    """
    def __init__(self, memory: VectorMemory | None = None):
        self.memory = memory if memory is not None else VectorMemory()
        self.bm25 = BM25Index()
        self._texts: dict[str, str] = {}
        for doc in getattr(self.memory, "documents", []):
            self.bm25.add(str(doc.id), doc.text)
            self._texts[str(doc.id)] = doc.text
    def add(self, text: str, doc_id: str | None = None,
            **metadata: Any) -> str:
        doc_id = self.memory.add(text, metadata=metadata or None, doc_id=doc_id)
        # VectorMemory.add may return id or Document depending on version; normalise
        doc_id = getattr(doc_id, "id", doc_id)
        self.bm25.add(str(doc_id), text); self._texts[str(doc_id)] = text
        return str(doc_id)
    def search(self, query: str, k: int = 5, candidates: int = 20) -> list[dict]:
        _require_positive_k(k); _require_positive_k(candidates, "candidates")
        _tokens(query)  # type-check before either index sees it
        candidates = max(candidates, k)  # pool must be able to fill k slots
        vec = self.memory.search(query, k=candidates)
        vec_ids = [str(getattr(r, "id",
                               getattr(getattr(r, "document", None), "id", r)))
                   for r in vec]
        bm_ids = [d for d, _ in self.bm25.search(query, k=candidates)]
        fused = reciprocal_rank_fusion([vec_ids, bm_ids])[:k]
        return [{"id": d, "score": s, "text": self._texts.get(d, "")} for d, s in fused]
