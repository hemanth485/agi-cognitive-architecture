"""SQLite persistence for vector and episodic memory (stdlib only).

The existing persistence options are in-memory stores plus JSON files
(:mod:`agi_core.persistence` for a whole agent, ``VectorMemory.save`` /
``load`` for documents).  JSON is inspectable and portable, but every
save rewrites the whole file and there is no safe way for two writers
to share it.  This module adds the durable middle ground: a single
SQLite database file (via :mod:`sqlite3`, no new dependencies) that
stores

* **documents** -- the ``id`` / ``text`` / ``metadata`` / ``created_at``
  of :class:`~agi_core.vector_memory.Document`, metadata as JSON, and
* **episodes** -- the ``observation`` / ``action`` / ``outcome`` /
  ``reward`` / ``timestamp`` of :class:`~agi_core.memory.Episode`, in
  insertion order,

so a :class:`~agi_core.vector_memory.VectorMemory` and an
:class:`~agi_core.memory.EpisodicMemory` survive process restarts and
can be rebuilt on demand.

Search is *rebuilt, not stored*: no vectors or index tables are
persisted.  ``search`` loads the documents into a TF-IDF
``VectorMemory`` (cached, invalidated on every write) and
``hybrid_search`` rebuilds a
:class:`~agi_core.hybrid_retrieval.HybridRetriever` (BM25 + TF-IDF,
reciprocal-rank fusion) the same way.  That keeps one source of truth
(the rows) and means the index can never disagree with the data, at
the cost of an O(N) rebuild after writes -- fine for the research
scale of this project, and stated plainly in ``docs/PERSISTENCE.md``.

Safety: every value that reaches SQL is a bound parameter (``?``
placeholders); table and column names are fixed literals in this
file, never built from input.  Hostile text, ids or metadata values
such as ``'); DROP TABLE documents; --`` are stored and returned
literally.  Metadata must be JSON-serialisable -- it is validated on
write so a bad value fails at insert time, not at some later load.

Example:
    >>> store = SQLiteMemoryStore(":memory:")
    >>> doc_id = store.add_document("the cat sat on the mat",
    ...                             {"source": "notes"})
    >>> store.search("cat mat")[0].id == doc_id
    True
    >>> store.close()
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from .hybrid_retrieval import HybridRetriever
from .memory import Episode, EpisodicMemory
from .vector_memory import (
    DEFAULT_STOPWORDS,
    Document,
    MetadataFilter,
    SearchResult,
    VectorMemory,
    _matches,
)

__all__ = [
    "SCHEMA_VERSION",
    "SQLiteMemoryStore",
    "SqliteMemoryStore",
    "load_episodic_memory",
    "load_vector_memory",
    "save_episodic_memory",
    "save_vector_memory",
]

SCHEMA_VERSION = 1

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS meta (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        seq           INTEGER PRIMARY KEY AUTOINCREMENT,
        id            TEXT NOT NULL UNIQUE,
        text          TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at    REAL NOT NULL,
        updated_at    REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS episodes (
        seq         INTEGER PRIMARY KEY AUTOINCREMENT,
        observation TEXT NOT NULL,
        action      TEXT NOT NULL,
        outcome     TEXT NOT NULL,
        reward      REAL NOT NULL,
        timestamp   REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_created_at "
    "ON documents (created_at)",
    "CREATE INDEX IF NOT EXISTS idx_episodes_timestamp "
    "ON episodes (timestamp)",
)


def _validate_text(text) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return text


def _validate_doc_id(doc_id) -> str:
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    return doc_id


def _encode_metadata(metadata: Optional[Mapping]) -> str:
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping or None")
    try:
        return json.dumps(dict(metadata), ensure_ascii=False,
                          sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"metadata must be JSON-serialisable: {exc}") from exc


def _decode_metadata(raw: str) -> dict:
    data = json.loads(raw) if raw else {}
    return dict(data) if isinstance(data, dict) else {}


def _row_to_document(row: sqlite3.Row) -> Document:
    return Document(
        id=row["id"],
        text=row["text"],
        metadata=_decode_metadata(row["metadata_json"]),
        created_at=float(row["created_at"]),
    )


def _row_to_episode(row: sqlite3.Row) -> Episode:
    return Episode(
        observation=row["observation"],
        action=row["action"],
        outcome=row["outcome"],
        reward=float(row["reward"]),
        timestamp=float(row["timestamp"]),
    )


class SQLiteMemoryStore:
    """Durable document + episode store backed by one SQLite file.

    Args:
        path: Database file path, or ``":memory:"`` for a private
            in-memory database (tests, demos).  Parent directories of
            a file path are created.  File databases run in WAL mode,
            so readers do not block the single writer; expect
            ``-wal`` / ``-shm`` sidecar files next to the database
            while it is open.

    The store is safe to share between threads of one process (all
    operations serialise on a lock).  It is not a multi-writer
    database service: SQLite itself arbitrates between processes, and
    concurrent writers will see ``database is locked`` rather than
    silent corruption.

    Use as a context manager or call :meth:`close` when done.
    """

    def __init__(self, path: Union[str, Path] = ":memory:") -> None:
        self._is_memory = str(path) == ":memory:"
        self.path: Optional[Path] = None if self._is_memory else Path(path)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # uri=False (the default) is deliberate: a path is a path,
        # never a sqlite URI with query-string options smuggled in.
        self._conn = sqlite3.connect(
            ":memory:" if self._is_memory else str(self.path),
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._closed = False
        self._vector_cache: Optional[VectorMemory] = None
        self._hybrid_cache: Optional[HybridRetriever] = None
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
            self._initialise_schema()

    # -- lifecycle ----------------------------------------------------
    def _initialise_schema(self) -> None:
        with self._conn:
            for statement in _SCHEMA:
                self._conn.execute(statement)
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                ("schema_version",)).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("schema_version", str(SCHEMA_VERSION)))
            elif int(row["value"]) > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema version {row['value']} is newer "
                    f"than this code supports ({SCHEMA_VERSION}); "
                    "refusing to open it")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True
                self._vector_cache = None
                self._hybrid_cache = None

    def __enter__(self) -> "SQLiteMemoryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("SQLiteMemoryStore is closed")

    def _invalidate_caches(self) -> None:
        self._vector_cache = None
        self._hybrid_cache = None

    # -- documents: writing -------------------------------------------
    def add_document(
        self,
        text: str,
        metadata: Optional[Mapping] = None,
        doc_id: Optional[str] = None,
        created_at: Optional[float] = None,
    ) -> str:
        """Insert a document, or replace the one with the same id.

        Replacing keeps the original ``created_at`` unless a new one
        is given explicitly; ``updated_at`` always moves to now.
        Returns the document id (generated when not supplied).
        """
        _validate_text(text)
        metadata_json = _encode_metadata(metadata)
        if doc_id is None:
            doc_id = f"doc-{uuid.uuid4().hex[:12]}"
        _validate_doc_id(doc_id)
        now = time.time()
        with self._lock:
            self._check_open()
            existing = self._conn.execute(
                "SELECT created_at FROM documents WHERE id = ?",
                (doc_id,)).fetchone()
            if created_at is not None:
                created = float(created_at)
            elif existing is not None:
                created = float(existing["created_at"])
            else:
                created = now
            with self._conn:
                self._conn.execute(
                    "INSERT INTO documents "
                    "(id, text, metadata_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET "
                    "text = excluded.text, "
                    "metadata_json = excluded.metadata_json, "
                    "created_at = excluded.created_at, "
                    "updated_at = excluded.updated_at",
                    (doc_id, text, metadata_json, created, now))
            self._invalidate_caches()
        return doc_id

    def add_documents(self, items: Iterable, *,
                      replace: bool = False) -> list:
        """Add many documents in one transaction; returns their ids.

        Items may be strings, ``(text, metadata)`` pairs, mappings
        with ``text`` / ``metadata`` / ``id`` (or ``doc_id``) /
        ``created_at`` keys, or :class:`Document` objects -- the same
        shapes ``VectorMemory.add_many`` accepts, plus ``Document``.
        With ``replace=True`` all existing documents are deleted
        first, inside the same transaction, so a failed batch leaves
        the previous contents untouched.
        """
        prepared = []  # validate everything before touching the DB
        for item in items:
            if isinstance(item, Document):
                text, metadata = item.text, item.metadata
                doc_id, created_at = item.id, item.created_at
            elif isinstance(item, str):
                text, metadata, doc_id, created_at = item, None, None, None
            elif isinstance(item, Mapping):
                text = item["text"]
                metadata = item.get("metadata")
                doc_id = item.get("id", item.get("doc_id"))
                created_at = item.get("created_at")
            else:
                text, metadata = item
                doc_id, created_at = None, None
            _validate_text(text)
            if doc_id is None:
                doc_id = f"doc-{uuid.uuid4().hex[:12]}"
            _validate_doc_id(doc_id)
            prepared.append((doc_id, text, _encode_metadata(metadata),
                             created_at))
        now = time.time()
        ids = []
        with self._lock:
            self._check_open()
            with self._conn:
                if replace:
                    self._conn.execute("DELETE FROM documents")
                for doc_id, text, metadata_json, created_at in prepared:
                    existing = self._conn.execute(
                        "SELECT created_at FROM documents WHERE id = ?",
                        (doc_id,)).fetchone()
                    if created_at is not None:
                        created = float(created_at)
                    elif existing is not None:
                        created = float(existing["created_at"])
                    else:
                        created = now
                    self._conn.execute(
                        "INSERT INTO documents "
                        "(id, text, metadata_json, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET "
                        "text = excluded.text, "
                        "metadata_json = excluded.metadata_json, "
                        "created_at = excluded.created_at, "
                        "updated_at = excluded.updated_at",
                        (doc_id, text, metadata_json, created, now))
                    ids.append(doc_id)
            self._invalidate_caches()
        return ids

    # ``VectorMemory`` calls this add_many; mirror the name.
    add_many = add_documents

    def save_documents(self, documents: Iterable[Document], *,
                       replace: bool = False) -> int:
        """Persist ``Document`` objects; returns how many were saved."""
        return len(self.add_documents(list(documents), replace=replace))

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document; True if it existed."""
        with self._lock:
            self._check_open()
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM documents WHERE id = ?", (doc_id,))
            deleted = cursor.rowcount > 0
            if deleted:
                self._invalidate_caches()
            return deleted

    remove_document = delete_document

    def clear_documents(self) -> int:
        """Delete every document; returns how many were removed."""
        with self._lock:
            self._check_open()
            with self._conn:
                cursor = self._conn.execute("DELETE FROM documents")
            self._invalidate_caches()
            return cursor.rowcount

    # -- documents: reading -------------------------------------------
    def get_document(self, doc_id: str) -> Optional[Document]:
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT id, text, metadata_json, created_at "
                "FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return _row_to_document(row) if row is not None else None

    get = get_document

    def list_documents(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
        filter: MetadataFilter = None,
    ) -> list:
        """Documents in insertion order (replacing a document
        keeps its original position, as in ``VectorMemory``).

        ``filter`` is an exact-match metadata dict or a
        ``Document -> bool`` predicate, as in ``VectorMemory.search``;
        it is applied in Python after loading, so it is exact for any
        JSON value type but does not use an index.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative or None")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        with self._lock:
            self._check_open()
            if filter is None:
                rows = self._conn.execute(
                    "SELECT id, text, metadata_json, created_at "
                    "FROM documents ORDER BY seq "
                    "LIMIT ? OFFSET ?",
                    (-1 if limit is None else limit, offset)).fetchall()
                return [_row_to_document(row) for row in rows]
            rows = self._conn.execute(
                "SELECT id, text, metadata_json, created_at "
                "FROM documents ORDER BY seq").fetchall()
            docs = [doc for doc in (_row_to_document(r) for r in rows)
                    if _matches(doc, filter)]
            return docs[offset:] if limit is None \
                else docs[offset:offset + limit]

    load_documents = list_documents

    def count_documents(self) -> int:
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM documents").fetchone()
            return int(row["n"])

    def __len__(self) -> int:
        return self.count_documents()

    def __contains__(self, doc_id: str) -> bool:
        return self.get_document(doc_id) is not None

    # -- vector memory bridge ------------------------------------------
    def save_vector_memory(self, memory: VectorMemory, *,
                           replace: bool = False) -> int:
        """Persist every document in ``memory``; returns the count.

        With ``replace=True`` the stored documents become exactly the
        memory's documents.  Without it, documents merge by id
        (same-id rows are overwritten, others are kept).
        """
        return self.save_documents(memory.documents, replace=replace)

    def load_vector_memory(self, embedder: Optional[Any] = None,
                           stopwords: Optional[Iterable[str]] = DEFAULT_STOPWORDS
                           ) -> VectorMemory:
        """Rebuild a ``VectorMemory`` from the stored documents.

        Ids, metadata and ``created_at`` are preserved; TF-IDF
        vectors / the inverted index are recomputed by
        ``VectorMemory`` itself, so IDF reflects the loaded corpus.
        """
        memory = VectorMemory(embedder=embedder, stopwords=stopwords)
        for doc in self.list_documents():
            memory.add(doc.text, doc.metadata, doc_id=doc.id)
            memory.get(doc.id).created_at = doc.created_at
        return memory

    # -- episodes -------------------------------------------------------
    @staticmethod
    def _episode_row(episode: Episode) -> tuple:
        for field_name in ("observation", "action", "outcome"):
            value = getattr(episode, field_name)
            if not isinstance(value, str):
                raise TypeError(f"episode {field_name} must be a string")
        reward = float(episode.reward)
        timestamp = float(episode.timestamp)
        if not (math.isfinite(reward) and math.isfinite(timestamp)):
            raise ValueError("episode reward/timestamp must be finite")
        return (episode.observation, episode.action, episode.outcome,
                reward, timestamp)

    def record_episode(self, episode: Episode) -> int:
        """Append one episode; returns its sequence number."""
        row = self._episode_row(episode)
        with self._lock:
            self._check_open()
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO episodes "
                    "(observation, action, outcome, reward, timestamp) "
                    "VALUES (?, ?, ?, ?, ?)", row)
            return int(cursor.lastrowid)

    def save_episodes(self, episodes: Union[EpisodicMemory,
                                            Iterable[Episode]], *,
                      replace: bool = False) -> int:
        """Persist episodes from an ``EpisodicMemory`` or an iterable
        of ``Episode``; returns how many were saved.

        Episodes have no ids, so saving the same memory twice appends
        duplicates unless ``replace=True`` (delete-then-insert in one
        transaction) -- use ``replace=True`` for "snapshot this
        memory", plain append for "record these new experiences".
        """
        if isinstance(episodes, EpisodicMemory):
            episodes = episodes.episodes
        rows = [self._episode_row(ep) for ep in episodes]
        with self._lock:
            self._check_open()
            with self._conn:
                if replace:
                    self._conn.execute("DELETE FROM episodes")
                self._conn.executemany(
                    "INSERT INTO episodes "
                    "(observation, action, outcome, reward, timestamp) "
                    "VALUES (?, ?, ?, ?, ?)", rows)
            return len(rows)

    save_episodic_memory = save_episodes

    def list_episodes(self, limit: Optional[int] = None,
                      offset: int = 0) -> list:
        """Episodes in the order they were recorded."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative or None")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        with self._lock:
            self._check_open()
            rows = self._conn.execute(
                "SELECT observation, action, outcome, reward, timestamp "
                "FROM episodes ORDER BY seq LIMIT ? OFFSET ?",
                (-1 if limit is None else limit, offset)).fetchall()
            return [_row_to_episode(row) for row in rows]

    def load_episodes(self) -> EpisodicMemory:
        """Rebuild an ``EpisodicMemory`` with every stored episode."""
        memory = EpisodicMemory()
        memory.episodes = self.list_episodes()
        return memory

    load_episodic_memory = load_episodes

    def count_episodes(self) -> int:
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM episodes").fetchone()
            return int(row["n"])

    def clear_episodes(self) -> int:
        with self._lock:
            self._check_open()
            with self._conn:
                cursor = self._conn.execute("DELETE FROM episodes")
            return cursor.rowcount

    def search_episodes(self, query: str, k: int = 5) -> list:
        """Recall episodes via ``EpisodicMemory.retrieve``
        (word overlap + recency) over the stored episodes."""
        if k <= 0:
            raise ValueError("k must be positive")
        return self.load_episodes().retrieve(query, k=k)

    # -- search (index rebuilt from rows, cached between writes) -------
    def _vector_index(self) -> VectorMemory:
        if self._vector_cache is None:
            self._vector_cache = self.load_vector_memory()
        return self._vector_cache

    def search(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.0,
        filter: MetadataFilter = None,
    ) -> list:
        """TF-IDF search over stored documents.

        Returns ``SearchResult`` objects exactly like
        ``VectorMemory.search`` (best first, zero-overlap dropped by
        the default ``min_score``).  The index is rebuilt from the
        rows after any write and cached between searches.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        with self._lock:
            self._check_open()
            return self._vector_index().search(
                query, k=k, min_score=min_score, filter=filter)

    retrieve = search

    def _hybrid_index(self) -> HybridRetriever:
        if self._hybrid_cache is None:
            memory = self._vector_index()
            retriever = HybridRetriever(memory=memory)
            # Populate BM25 from the same documents.  Going through
            # HybridRetriever.add(**metadata) would break on metadata
            # keys that are not valid Python identifiers, and would
            # re-add documents the vector memory already holds.
            for doc in memory.documents:
                retriever.bm25.add(doc.id, doc.text)
                retriever._texts[doc.id] = doc.text
            self._hybrid_cache = retriever
        return self._hybrid_cache

    def hybrid_search(self, query: str, k: int = 5,
                      candidates: int = 20) -> list:
        """BM25 + TF-IDF hybrid search (reciprocal-rank fusion).

        Returns ``{"id", "score", "text", "metadata"}`` dicts, best
        first -- ``HybridRetriever.search``'s shape plus the stored
        metadata for each hit.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        with self._lock:
            self._check_open()
            hits = self._hybrid_index().search(
                query, k=k, candidates=candidates)
            for hit in hits:
                doc = self.get_document(hit["id"])
                hit["metadata"] = doc.metadata if doc else {}
            return hits

    # -- housekeeping ---------------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                ("schema_version",)).fetchone()
            return {
                "path": ":memory:" if self._is_memory else str(self.path),
                "schema_version": int(row["value"]) if row else None,
                "documents": self.count_documents(),
                "episodes": self.count_episodes(),
            }

    def backup_to(self, path: Union[str, Path]) -> Path:
        """Write a consistent copy of the database to ``path``
        (SQLite online backup; safe while the store is open)."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._check_open()
            target = sqlite3.connect(str(destination))
            try:
                self._conn.backup(target)
            finally:
                target.close()
        return destination


# Friendly alias matching the module name.
SqliteMemoryStore = SQLiteMemoryStore


# -- one-shot helpers -----------------------------------------------------

def save_vector_memory(memory: VectorMemory, path: Union[str, Path], *,
                       replace: bool = True) -> int:
    """Snapshot ``memory`` into the database at ``path``.

    Defaults to ``replace=True``: the file afterwards holds exactly
    this memory's documents.  Episodes already in the file are kept.
    """
    with SQLiteMemoryStore(path) as store:
        return store.save_vector_memory(memory, replace=replace)


def load_vector_memory(path: Union[str, Path],
                       embedder: Optional[Any] = None,
                       stopwords: Optional[Iterable[str]] = DEFAULT_STOPWORDS
                       ) -> VectorMemory:
    """Load the documents at ``path`` as a ``VectorMemory``."""
    with SQLiteMemoryStore(path) as store:
        return store.load_vector_memory(embedder=embedder,
                                        stopwords=stopwords)


def save_episodic_memory(memory: EpisodicMemory, path: Union[str, Path], *,
                         replace: bool = True) -> int:
    """Snapshot ``memory``'s episodes into the database at ``path``.
    Documents already in the file are kept."""
    with SQLiteMemoryStore(path) as store:
        return store.save_episodes(memory, replace=replace)


def load_episodic_memory(path: Union[str, Path]) -> EpisodicMemory:
    """Load the episodes at ``path`` as an ``EpisodicMemory``."""
    with SQLiteMemoryStore(path) as store:
        return store.load_episodes()
