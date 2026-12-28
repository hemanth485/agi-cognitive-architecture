"""Vector memory: TF-IDF + cosine retrieval, pure Python, no keys/deps.

This upgrades the bag-of-words baseline in :mod:`agi_core.embeddings`
(which stays untouched) with the pieces a usable retrieval memory needs:

* **TF-IDF weighting** -- sublinear term frequency, smoothed inverse
  document frequency, L2-normalised sparse vectors, so rare informative
  terms outweigh words that appear in every document.
* **An inverted index** -- search only scores documents that share at
  least one term with the query instead of scanning the whole store.
* **Metadata + filtering**, replace-by-id, deletion, and JSON
  persistence, so it can back the RAG pipeline in :mod:`agi_core.rag`
  or serve as long-term archival memory next to ``memory_stream``.

Honest limits: TF-IDF is lexical, not semantic -- "car" will not match
"automobile".  That is why ``VectorMemory`` also accepts a custom
``embedder`` object with an ``embed(text)`` method returning either a
sparse ``dict`` or a dense ``list[float]``; drop in a neural embedding
model behind that interface when semantic recall matters, and the
storage/filter/persistence behaviour stays identical.  No API key or
network access is ever required by this module itself.

Example:
    >>> mem = VectorMemory()
    >>> mem.add("the cat sat on the mat", {"source": "notes"})
    'doc-1'
    >>> mem.search("cat mat")[0].text
    'the cat sat on the mat'
"""
from __future__ import annotations

import json
import math
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Union

from .embeddings import tokenise

__all__ = [
    "DEFAULT_STOPWORDS",
    "Document",
    "SearchResult",
    "TfidfEmbedder",
    "VectorMemory",
    "sparse_cosine",
]

# Function words carry almost no retrieval signal; without removing
# them, "what is the capital of the moon?" matches any document
# containing "the"/"of" and defeats relevance thresholds.  Pass
# ``stopwords=None`` (or your own set) to TfidfEmbedder/VectorMemory
# to change this.
DEFAULT_STOPWORDS = frozenset(
    "a an the and or but if then else of at by for with about into "
    "through after over between out against during without before "
    "under around among is are was were be been being have has had "
    "do does did will would shall should can could may might must "
    "i you he she it we they me him her us them my your his its our "
    "their this that these those am as to in on what which who whom "
    "how when where why".split()
)

# A sparse vector is term -> weight; a dense vector is a list of floats.
Vector = Union[dict, list]


def sparse_cosine(a: Mapping, b: Mapping) -> float:
    """Cosine similarity between two sparse ``term -> weight`` vectors.

    Works for un-normalised vectors too (norms are computed here), and
    iterates over the smaller mapping.
    """
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _dense_cosine(a, b) -> float:
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _cosine(a: Vector, b: Vector) -> float:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return sparse_cosine(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return _dense_cosine(a, b)
    raise TypeError("embedder must consistently return dicts or lists")


class TfidfEmbedder:
    """Incremental TF-IDF embedder producing L2-normalised sparse vectors.

    ``fit``/``add_document`` update document-frequency counts; ``embed``
    weights terms by ``(1 + log tf) * idf`` where
    ``idf = log((1 + N) / (1 + df)) + 1`` (the smoothed variant used by
    scikit-learn, so idf is always >= 1 and unseen terms get the
    maximum weight rather than infinity).
    """

    def __init__(self, stopwords: Optional[Iterable[str]] = DEFAULT_STOPWORDS) -> None:
        self.stopwords = frozenset(stopwords) if stopwords else frozenset()
        self.document_count = 0
        self._df: Counter = Counter()

    def tokenise(self, text: str) -> list:
        return [t for t in tokenise(text) if t not in self.stopwords]

    # -- fitting -----------------------------------------------------
    def add_document(self, text: str) -> Counter:
        """Register one document's terms; returns its term counts."""
        counts = Counter(self.tokenise(text))
        for term in counts:
            self._df[term] += 1
        self.document_count += 1
        return counts

    def remove_document(self, counts: Mapping) -> None:
        """Undo :meth:`add_document` for a document being replaced/deleted."""
        for term in counts:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
        self.document_count = max(0, self.document_count - 1)

    def fit(self, texts: Iterable[str]) -> "TfidfEmbedder":
        for text in texts:
            self.add_document(text)
        return self

    # -- inspection --------------------------------------------------
    @property
    def vocabulary(self) -> set:
        return set(self._df)

    def idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log((1 + self.document_count) / (1 + df)) + 1.0

    # -- embedding ---------------------------------------------------
    def embed_counts(self, counts: Mapping) -> dict:
        vec = {
            term: (1.0 + math.log(count)) * self.idf(term)
            for term, count in counts.items()
            if count > 0
        }
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm == 0.0:
            return {}
        return {term: w / norm for term, w in vec.items()}

    def embed(self, text: str) -> dict:
        return self.embed_counts(Counter(self.tokenise(text)))


@dataclass
class Document:
    """One stored memory item."""

    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "Document":
        return cls(
            id=str(data["id"]),
            text=str(data["text"]),
            metadata=dict(data.get("metadata") or {}),
            created_at=float(data.get("created_at") or time.time()),
        )


@dataclass
class SearchResult:
    """A document plus its cosine score for a query (higher is closer)."""

    document: Document
    score: float

    @property
    def id(self) -> str:
        return self.document.id

    @property
    def text(self) -> str:
        return self.document.text

    @property
    def metadata(self) -> dict:
        return self.document.metadata


# A filter is either an exact-match metadata mapping or a predicate.
MetadataFilter = Union[Mapping, Callable[[Document], bool], None]


def _matches(doc: Document, filter_: MetadataFilter) -> bool:
    if filter_ is None:
        return True
    if callable(filter_):
        return bool(filter_(doc))
    return all(doc.metadata.get(k) == v for k, v in filter_.items())


class VectorMemory:
    """In-memory vector store with TF-IDF retrieval by default.

    Args:
        embedder: Optional custom embedder with ``embed(text)`` ->
            sparse dict or dense list.  When given, vectors are computed
            once at insert time and every document is scored on search
            (no inverted index, since terms are unknown).  When omitted,
            the built-in :class:`TfidfEmbedder` is used and vectors are
            derived from stored term counts at query time, so IDF always
            reflects the current corpus even as documents come and go.
    """

    def __init__(self, embedder: Optional[Any] = None,
                 stopwords: Optional[Iterable[str]] = DEFAULT_STOPWORDS) -> None:
        self._custom_embedder = embedder
        self._stopwords = stopwords
        self._tfidf = TfidfEmbedder(stopwords=stopwords)
        self._docs: dict = {}          # id -> Document (insertion ordered)
        self._counts: dict = {}        # id -> Counter (TF-IDF mode)
        self._vectors: dict = {}       # id -> Vector (custom mode)
        self._index: dict = {}         # term -> set[id] (TF-IDF mode)
        self._counter = 0

    # -- basic container protocol ------------------------------------
    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._docs

    @property
    def documents(self) -> list:
        return list(self._docs.values())

    def get(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def clear(self) -> None:
        self.__init__(embedder=self._custom_embedder,
                      stopwords=self._stopwords)

    def stats(self) -> dict:
        return {
            "documents": len(self._docs),
            "vocabulary": len(self._tfidf.vocabulary)
            if self._custom_embedder is None else None,
            "embedder": type(self._custom_embedder).__name__
            if self._custom_embedder is not None else "TfidfEmbedder",
        }

    # -- writing ------------------------------------------------------
    def add(
        self,
        text: str,
        metadata: Optional[Mapping] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """Add ``text`` and return its id.

        Re-adding an existing ``doc_id`` replaces that document in
        place (useful for updating a memory rather than duplicating it).
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if doc_id is None:
            self._counter += 1
            doc_id = f"doc-{self._counter}"
            while doc_id in self._docs:  # after a load(), ids may collide
                self._counter += 1
                doc_id = f"doc-{self._counter}"
        if doc_id in self._docs:
            self._remove_from_index(doc_id)
        doc = Document(id=doc_id, text=text, metadata=dict(metadata or {}))
        self._docs[doc_id] = doc
        if self._custom_embedder is not None:
            self._vectors[doc_id] = self._custom_embedder.embed(text)
        else:
            counts = self._tfidf.add_document(text)
            self._counts[doc_id] = counts
            for term in counts:
                self._index.setdefault(term, set()).add(doc_id)
        return doc_id

    def add_many(self, items: Iterable) -> list:
        """Add many items: strings, or ``(text, metadata)`` pairs, or dicts
        with ``text``/``metadata``/``id`` keys.  Returns the ids."""
        ids = []
        for item in items:
            if isinstance(item, str):
                ids.append(self.add(item))
            elif isinstance(item, Mapping):
                ids.append(self.add(item["text"], item.get("metadata"),
                                    item.get("id")))
            else:
                text, metadata = item
                ids.append(self.add(text, metadata))
        return ids

    def _remove_from_index(self, doc_id: str) -> None:
        counts = self._counts.pop(doc_id, None)
        if counts is not None:
            self._tfidf.remove_document(counts)
            for term in counts:
                ids = self._index.get(term)
                if ids is not None:
                    ids.discard(doc_id)
                    if not ids:
                        del self._index[term]
        self._vectors.pop(doc_id, None)

    def delete(self, doc_id: str) -> bool:
        """Remove a document; True if it existed."""
        if doc_id not in self._docs:
            return False
        self._remove_from_index(doc_id)
        del self._docs[doc_id]
        return True

    remove = delete  # alias

    # -- searching ----------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.0,
        filter: MetadataFilter = None,
    ) -> list:
        """Return up to ``k`` :class:`SearchResult`\\ s, best first.

        Only results with ``score > min_score`` are returned, so the
        default drops zero-overlap documents entirely.  ``filter`` is an
        exact-match metadata dict or a ``Document -> bool`` predicate.
        Ties break by insertion order for determinism.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if not query or not query.strip() or not self._docs:
            return []

        scored: list = []  # (score, insertion_index, doc)
        order = {doc_id: i for i, doc_id in enumerate(self._docs)}

        if self._custom_embedder is not None:
            qvec = self._custom_embedder.embed(query)
            candidates = list(self._docs.values())
            for doc in candidates:
                if _matches(doc, filter):
                    scored.append((_cosine(qvec, self._vectors[doc.id]),
                                   order[doc.id], doc))
        else:
            qcounts = Counter(self._tfidf.tokenise(query))
            if not qcounts:
                return []
            qvec = self._tfidf.embed_counts(qcounts)
            candidate_ids: set = set()
            for term in qcounts:
                candidate_ids |= self._index.get(term, set())
            for doc_id in candidate_ids:
                doc = self._docs[doc_id]
                if not _matches(doc, filter):
                    continue
                dvec = self._tfidf.embed_counts(self._counts[doc_id])
                scored.append((sparse_cosine(qvec, dvec), order[doc_id], doc))

        scored = [s for s in scored if s[0] > min_score]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [SearchResult(document=doc, score=round(score, 6))
                for score, _, doc in scored[:k]]

    # ``retrieve`` mirrors the naming in memory.py / memory_stream.py.
    retrieve = search

    # -- persistence --------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": 1,
                "documents": [d.to_dict() for d in self._docs.values()]}

    @classmethod
    def from_dict(cls, data: Mapping, embedder: Optional[Any] = None,
                  stopwords: Optional[Iterable[str]] = DEFAULT_STOPWORDS
                  ) -> "VectorMemory":
        mem = cls(embedder=embedder, stopwords=stopwords)
        for entry in data.get("documents", []):
            doc = Document.from_dict(entry)
            mem.add(doc.text, doc.metadata, doc_id=doc.id)
            mem._docs[doc.id].created_at = doc.created_at
        return mem

    def save(self, path: Union[str, Path]) -> Path:
        """Write documents (not vectors -- they are rebuilt on load) as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2,
                                   ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path], embedder: Optional[Any] = None,
             stopwords: Optional[Iterable[str]] = DEFAULT_STOPWORDS
             ) -> "VectorMemory":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, embedder=embedder, stopwords=stopwords)


def new_id(prefix: str = "mem") -> str:
    """Short unique id helper for callers that want stable-looking ids."""
    return f"{prefix}-{uuid.uuid4().hex[:8]}"
