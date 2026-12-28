"""Retrieval-augmented generation (RAG) over :class:`VectorMemory`.

Pipeline: chunk -> embed/index -> retrieve -> build cited context ->
generate.  Everything runs offline with no API key:

* Retrieval is the pure-Python TF-IDF/cosine store in
  :mod:`agi_core.vector_memory` (lexical, not semantic -- see its
  docstring for the custom-embedder escape hatch).
* Generation uses any backend with the ``complete(prompt, system=...)``
  interface from :mod:`agi_core.llm` (``MockBackend``/``EchoBackend``
  work for demos/tests; a real provider backend can be supplied by the
  caller with their own key -- this module never reads keys itself).
* With **no backend**, answers are *extractive*: the most relevant
  sentences from the retrieved chunks, each with a ``[n]`` citation.
  That keeps the demo honest and useful without pretending a language
  model was involved.
* With **no sufficiently relevant chunk**, the pipeline abstains
  (``grounded=False``) instead of fabricating an answer, and does not
  call the backend at all.

It also ingests the scaffold's existing memory types -- a
``MemoryStream`` (generative-agents records), ``EpisodicMemory``
episodes, and ``SemanticMemory`` facts -- so an agent's own history can
be queried through the same cited-answer interface as external docs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from .embeddings import tokenise
from .vector_memory import MetadataFilter, VectorMemory

__all__ = [
    "Citation",
    "RagAnswer",
    "RagPipeline",
    "RAGPipeline",
    "chunk_text",
]

_SYSTEM = (
    "Answer the question using only the numbered context passages. "
    "Cite passages inline like [1]. If the context does not contain "
    "the answer, say so plainly instead of guessing."
)

_ABSTAIN = ("I don't have enough relevant information in memory to "
            "answer that.")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` chars.

    Splits prefer paragraph, then sentence, then word boundaries so
    chunks stay readable; ``overlap`` repeats the tail of each chunk at
    the start of the next so facts straddling a boundary remain
    retrievable from either side.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Back off to the nicest boundary in the second half.
            window = text[start:end]
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep, chunk_size // 2)
                if cut != -1:
                    end = start + cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # Don't start mid-word after applying overlap.
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks


@dataclass
class Citation:
    """One retrieved chunk backing an answer; ``marker`` is e.g. ``[1]``."""

    marker: str
    doc_id: str
    source: str
    score: float
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RagAnswer:
    answer: str
    citations: list = field(default_factory=list)
    grounded: bool = False       # True only if backed by retrieved chunks
    context: str = ""            # the cited context block that was built
    prompt: str = ""             # exact prompt sent to the backend (if any)
    results: list = field(default_factory=list)  # raw SearchResults


class RagPipeline:
    """Chunk, index, retrieve, and answer with citations.

    Args:
        memory: A :class:`VectorMemory` to use (created if omitted).
            Pass one with a custom embedder for semantic retrieval.
        backend: Optional LLM backend (see module docstring).  ``None``
            selects extractive answers.
        chunk_size / overlap: Chunking for :meth:`ingest`.
        top_k: Default number of chunks retrieved per question.
        min_score: Retrieval floor; below it the pipeline abstains.
            TF-IDF cosine scores are corpus-dependent, so treat the
            default as a starting point, not a calibrated threshold.
    """

    def __init__(
        self,
        memory: Optional[VectorMemory] = None,
        backend: Optional[Any] = None,
        chunk_size: int = 500,
        overlap: int = 50,
        top_k: int = 4,
        min_score: float = 0.05,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.memory = memory if memory is not None else VectorMemory()
        self.backend = backend
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.min_score = min_score

    # -- ingestion ----------------------------------------------------
    def ingest(
        self,
        text: str,
        source: str = "document",
        metadata: Optional[Mapping] = None,
    ) -> list:
        """Chunk and index ``text``; returns the chunk document ids."""
        chunks = chunk_text(text, self.chunk_size, self.overlap)
        ids = []
        for i, chunk in enumerate(chunks):
            meta = dict(metadata or {})
            meta.update({"source": source, "chunk_index": i,
                         "chunk_count": len(chunks)})
            ids.append(self.memory.add(chunk, meta))
        return ids

    # Friendlier aliases for the common cases.
    ingest_document = ingest
    add_document = ingest

    def ingest_many(self, documents: Iterable) -> list:
        """Ingest ``(source, text)`` pairs or ``{"source","text"}`` dicts."""
        ids = []
        for doc in documents:
            if isinstance(doc, Mapping):
                ids += self.ingest(doc["text"], doc.get("source", "document"),
                                   doc.get("metadata"))
            else:
                source, text = doc
                ids += self.ingest(text, source)
        return ids

    # -- ingestion from the scaffold's own memory types ---------------
    def ingest_memory_stream(self, stream: Any,
                             source: str = "memory_stream") -> list:
        """Index every record of a ``memory_stream.MemoryStream``."""
        ids = []
        for record in stream.records:
            ids.append(self.memory.add(record.text, {
                "source": source,
                "kind": record.kind,
                "importance": record.importance,
            }))
        return ids

    def ingest_episodes(self, episodic: Any,
                        source: str = "episodic_memory") -> list:
        """Index episodes from a ``memory.EpisodicMemory``."""
        ids = []
        for ep in episodic.episodes:
            text = (f"Observed: {ep.observation}. Action: {ep.action}. "
                    f"Outcome: {ep.outcome} (reward {ep.reward}).")
            ids.append(self.memory.add(text, {
                "source": source, "reward": ep.reward,
            }))
        return ids

    def ingest_facts(self, semantic: Any,
                     source: str = "semantic_memory") -> list:
        """Index facts from a ``memory.SemanticMemory``."""
        ids = []
        for fact in semantic.facts:
            text = f"{fact.subject} {fact.predicate} {fact.obj}."
            ids.append(self.memory.add(text, {
                "source": source,
                "confidence": fact.confidence,
                "fact_source": fact.source,
            }))
        return ids

    # -- retrieval / context ------------------------------------------
    def retrieve(self, question: str, k: Optional[int] = None,
                 min_score: Optional[float] = None,
                 filter: MetadataFilter = None) -> list:
        return self.memory.search(
            question,
            k=self.top_k if k is None else k,
            min_score=self.min_score if min_score is None else min_score,
            filter=filter,
        )

    @staticmethod
    def _citations(results: list) -> list:
        return [
            Citation(
                marker=f"[{i + 1}]",
                doc_id=r.id,
                source=str(r.metadata.get("source", "memory")),
                score=r.score,
                text=r.text,
                metadata=dict(r.metadata),
            )
            for i, r in enumerate(results)
        ]

    @staticmethod
    def build_context(results: list, max_chars: int = 4000) -> str:
        """Numbered context block: ``[1] (source) text`` per chunk."""
        lines, used = [], 0
        for i, r in enumerate(results):
            line = f"[{i + 1}] ({r.metadata.get('source', 'memory')}) {r.text}"
            if used + len(line) > max_chars and lines:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    def build_prompt(self, question: str, results: list) -> str:
        return (f"Context:\n{self.build_context(results)}\n\n"
                f"Question: {question}\nAnswer:")

    # -- answering ------------------------------------------------------
    def answer(self, question: str, k: Optional[int] = None,
               min_score: Optional[float] = None,
               filter: MetadataFilter = None) -> RagAnswer:
        """Answer ``question`` from memory, with citations, or abstain."""
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")
        results = self.retrieve(question, k=k, min_score=min_score,
                                filter=filter)
        if not results:
            return RagAnswer(answer=_ABSTAIN, grounded=False, results=[])

        citations = self._citations(results)
        context = self.build_context(results)

        if self.backend is None:
            text = self._extractive_answer(question, citations)
            return RagAnswer(answer=text, citations=citations, grounded=True,
                             context=context, results=results)

        prompt = self.build_prompt(question, results)
        response = self.backend.complete(prompt, system=_SYSTEM)
        text = getattr(response, "text", response)
        return RagAnswer(answer=str(text).strip(), citations=citations,
                         grounded=True, context=context, prompt=prompt,
                         results=results)

    ask = answer  # alias

    @staticmethod
    def _extractive_answer(question: str, citations: list,
                           max_sentences: int = 3) -> str:
        """Pick the sentences most overlapping the question, cited inline."""
        q_terms = set(tokenise(question))
        # Ignore chunks far weaker than the best hit -- their sentences
        # usually share only a stray keyword with the question.
        floor = 0.4 * citations[0].score
        scored = []  # (overlap, -citation_index, sentence, marker)
        for idx, citation in enumerate(citations):
            if citation.score < floor:
                continue
            sentences = re.split(r"(?<=[.!?])\s+", citation.text)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                overlap = len(q_terms & set(tokenise(sentence)))
                scored.append((overlap, -idx, sentence, citation.marker))
        if not scored:
            return f"{citations[0].text} {citations[0].marker}"
        scored.sort(key=lambda s: (-s[0], -s[1]))
        picked, seen = [], set()
        for overlap, _neg_idx, sentence, marker in scored:
            if sentence in seen:
                continue
            seen.add(sentence)
            picked.append(f"{sentence} {marker}")
            if len(picked) >= max_sentences:
                break
        return " ".join(picked)


# Conventional acronym spelling.
RAGPipeline = RagPipeline
