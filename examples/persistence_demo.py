"""SQLite persistence demo: memory that survives a restart, offline.

Run from the repo root:
    PYTHONPATH=src python examples/persistence_demo.py

Shows (1) saving documents + metadata and episodes to one SQLite
file, (2) closing and reopening it -- the simulated restart -- and
searching with TF-IDF and with the hybrid BM25+TF-IDF retriever, and
(3) rebuilding a VectorMemory / EpisodicMemory from the file.  The
database lives in a temporary directory; pass a path as the first
argument to keep it (``python examples/persistence_demo.py mem.db``)
and rerun to see the same memory come back.
"""
import sys
import tempfile
import time
from pathlib import Path

from agi_core.memory import Episode, EpisodicMemory
from agi_core.sqlite_memory import SQLiteMemoryStore

DOCS = [
    ("training", "Interval training improves VO2 max and the pace a "
                 "runner can sustain over a half marathon."),
    ("swimming", "Freestyle efficiency comes from a long body line, an "
                 "early vertical forearm catch, and steady exhalation."),
    ("architecture", "The cognitive architecture combines working "
                     "memory, episodic memory, semantic memory, a "
                     "planner, and a safety layer."),
    ("nutrition", "Carbohydrate loading before a marathon tops up "
                  "glycogen stores for race day."),
]


def main() -> None:
    if len(sys.argv) > 1:
        db_path = Path(sys.argv[1])
        tmp = None
    else:
        tmp = tempfile.TemporaryDirectory()
        db_path = Path(tmp.name) / "memory.db"

    print("== 1. Save documents and episodes to SQLite ==")
    with SQLiteMemoryStore(db_path) as store:
        for source, text in DOCS:
            store.add_document(text, {"source": source}, doc_id=source)
        episodes = EpisodicMemory()
        episodes.record(Episode("saw the start line", "started running",
                                "found a rhythm", 0.5,
                                timestamp=time.time() - 7200))
        episodes.record(Episode("reached the finish", "sprinted",
                                "earned the medal", 1.0,
                                timestamp=time.time() - 3600))
        store.save_episodes(episodes, replace=True)
        print("stats:", store.stats())
    print(f"closed {db_path} -- simulating a process restart")

    print("\n== 2. Reopen and search the persisted memory ==")
    with SQLiteMemoryStore(db_path) as store:
        print("stats:", store.stats())
        print("TF-IDF search 'sustainable half marathon pace':")
        for hit in store.search("sustainable half marathon pace", k=2):
            print(f"  {hit.score:.3f}  [{hit.metadata['source']}] "
                  f"{hit.text[:60]}...")
        print("Hybrid (BM25 + TF-IDF) search 'freestyle catch':")
        for hit in store.hybrid_search("freestyle catch", k=2):
            print(f"  {hit['score']:.4f}  [{hit['metadata']['source']}] "
                  f"{hit['text'][:60]}...")
        print("Episode recall 'finish medal':")
        for episode in store.search_episodes("finish medal", k=1):
            print(f"  {episode.observation} -> {episode.action} "
                  f"-> {episode.outcome} (reward {episode.reward})")

        print("\n== 3. Rebuild in-memory stores from the file ==")
        memory = store.load_vector_memory()
        print("VectorMemory:", memory.stats())
        print("top hit for 'glycogen':",
              memory.search("glycogen", k=1)[0].metadata["source"])
        print("EpisodicMemory episodes:",
              len(store.load_episodes().episodes))

    if tmp is not None:
        tmp.cleanup()


if __name__ == "__main__":
    main()
