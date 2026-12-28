# Persistence: JSON snapshots and the SQLite memory store

*Research scaffold, not achieved AGI. Everything here is stdlib-only
and works offline; no API key or network is involved.*

An agent whose memory dies with the process cannot learn across
sessions. This project now has two persistence layers, for two
different jobs:

| | JSON (`persistence.py`, `VectorMemory.save/load`) | SQLite (`sqlite_memory.py`) |
|---|---|---|
| Stores | Whole agent state / document list | Documents + metadata, episodes |
| Format | Human-readable, diffable, portable | One binary database file |
| Write cost | Rewrites the whole file every save | Incremental, transactional |
| Sharing | One writer, last save wins | WAL mode: readers don't block the writer |
| Search | Rebuild in memory after load | Same rebuild, cached between writes |
| Best for | Inspection, sharing, tests, small snapshots | Long-lived memory across restarts |

Keep JSON for looking at state and handing it to someone else; use
SQLite for the memory an agent actually lives in.

## Quick start

```python
from agi_core.sqlite_memory import SQLiteMemoryStore
from agi_core.memory import Episode

with SQLiteMemoryStore("memory.db") as store:   # parent dirs are created
    store.add_document(
        "Interval training improves VO2 max",
        {"source": "training"}, doc_id="training")
    store.record_episode(Episode(
        "saw the start line", "started running", "found a rhythm", 0.5))

# Later -- a new process, same file:
with SQLiteMemoryStore("memory.db") as store:
    store.search("VO2 max intervals")[0].metadata   # {"source": "training"}
    store.hybrid_search("VO2 max")                  # BM25 + TF-IDF, fused
    store.search_episodes("start line")             # overlap + recency
    memory = store.load_vector_memory()             # a VectorMemory
    episodes = store.load_episodes()                # an EpisodicMemory
```

One-shot helpers cover the common snapshot/restore case without
managing a store object; each replaces its half of the file and
leaves the other half intact:

```python
from agi_core.sqlite_memory import (
    save_vector_memory, load_vector_memory,
    save_episodic_memory, load_episodic_memory)

save_vector_memory(memory, "memory.db")     # documents := memory's
save_episodic_memory(episodes, "memory.db") # episodes := episodes'
memory = load_vector_memory("memory.db")
```

Run the demo (temporary database by default; pass a path to keep it):

```bash
PYTHONPATH=src python examples/persistence_demo.py
PYTHONPATH=src python examples/persistence_demo.py memory.db  # rerun: it remembers
```

## Schema

One file, three tables, `SCHEMA_VERSION = 1` recorded in `meta`.
Opening a database written by a newer schema version raises
`RuntimeError` instead of guessing.

```sql
meta      (key TEXT PRIMARY KEY, value TEXT)
documents (seq INTEGER PRIMARY KEY AUTOINCREMENT,  -- insertion order
           id TEXT UNIQUE, text TEXT,
           metadata_json TEXT,                     -- JSON object
           created_at REAL, updated_at REAL)
episodes  (seq INTEGER PRIMARY KEY AUTOINCREMENT,  -- recording order
           observation TEXT, action TEXT, outcome TEXT,
           reward REAL, timestamp REAL)
```

Design choices worth knowing:

- **Documents are keyed by `id`, episodes are append-only.**
  Re-adding a document id replaces it in place (original position and
  `created_at` kept, `updated_at` refreshed) -- the same semantics as
  `VectorMemory.add`. Episodes have no ids, so
  `save_episodes(..., replace=False)` appends (saving twice
  duplicates); use `replace=True` for "snapshot this memory" and
  `record_episode` for new experiences. `save_vector_memory` merges
  by id by default, or snapshots exactly with `replace=True`.
- **Metadata is a JSON column, validated on write.** Nested
  dicts/lists, numbers, booleans, `None` and unicode round-trip
  exactly. Non-serialisable metadata raises `TypeError` at insert
  time, not at some later load. Metadata filtering
  (`list_documents(filter=...)`, `search(filter=...)`) accepts the
  same exact-match dict or predicate as `VectorMemory.search` and is
  applied in Python, so it is exact for every JSON type -- but it is
  not index-accelerated.
- **No vectors or index tables are stored.** Search rebuilds a TF-IDF
  `VectorMemory` (`search`) or a BM25 + TF-IDF `HybridRetriever`
  (`hybrid_search`) from the rows, caches it, and invalidates the
  cache on every document write. The rows are the single source of
  truth, so the index can never disagree with the data, and IDF
  always reflects the current corpus. The cost is an O(N) rebuild
  after writes -- appropriate at this project's research scale, and
  the first thing to revisit (stored postings / an FTS5 table) if a
  corpus outgrows it.
- **Batch writes are transactional.** `add_documents` /
  `add_many` validate everything first, then insert in one
  transaction; a bad item leaves the previous contents untouched,
  including under `replace=True`.

## Safety

- **Parameterised queries everywhere.** Every value reaching SQL is a
  bound `?` parameter; table and column names are fixed literals in
  the source. Hostile text, ids or metadata such as
  `'); DROP TABLE documents; --` are stored and returned literally
  (covered by a test). The database path is opened as a plain path,
  never as a SQLite URI.
- **WAL mode for file databases** (`journal_mode = WAL`,
  `synchronous = NORMAL`): readers don't block the single writer and
  a crash loses at most the last un-checkpointed transactions, never
  corrupts the file. Expect `-wal` / `-shm` sidecar files while the
  store is open; copy the database with `store.backup_to(path)`
  (SQLite online backup) rather than copying the file under a live
  writer.
- **Threading:** one store object is safe to share between threads of
  a process (operations serialise on a lock). Between processes,
  SQLite arbitrates; concurrent writers get `database is locked`
  rather than silent corruption. This is a local memory file, not a
  multi-writer database service.
- **Not encryption.** Anyone who can read the file can read the
  memory. Protect it with filesystem permissions; encrypt at rest
  outside this module if the contents are sensitive. The same goes
  for backups.

## Honest limits

- Retrieval is lexical TF-IDF / BM25: "car" will not match
  "automobile". `load_vector_memory(embedder=...)` accepts a custom
  embedder (sparse dict or dense list, as in `vector_memory`) for
  semantic recall; the store itself never calls a network or a model.
- Search rebuilds its index from all rows after writes (see above);
  there is no incremental index, no full-text FTS5 table, and no
  vector column. Those are deliberate omissions for inspectability,
  not oversights to paper over.
- Only documents and episodes are persisted here. Whole-agent state
  (name, semantic facts, workspace) remains JSON via
  `persistence.save_agent` / `load_agent`; consolidating the two is
  future work, as is schema migration beyond the version check.
