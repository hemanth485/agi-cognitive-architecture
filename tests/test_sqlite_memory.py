"""SQLite persistence tests (plain asserts, tempfile only -- no fixtures,
so they run under pytest or a bare function runner)."""
import tempfile
from pathlib import Path

from agi_core.memory import Episode, EpisodicMemory
from agi_core.sqlite_memory import (
    SCHEMA_VERSION,
    SQLiteMemoryStore,
    load_episodic_memory,
    load_vector_memory,
    save_episodic_memory,
    save_vector_memory,
)
from agi_core.vector_memory import VectorMemory


def _seeded(store):
    store.add_document(
        "the runner finished the half marathon in Bengaluru",
        {"source": "race", "kind": "sport"}, doc_id="race")
    store.add_document(
        "the swimmer trained freestyle intervals in the pool",
        {"source": "pool", "kind": "sport"}, doc_id="pool")
    store.add_document(
        "the agent planner searches over goals and actions",
        {"source": "notes", "kind": "research"}, doc_id="notes")
    return store


# -- documents: save / load ----------------------------------------------

def test_document_round_trip_preserves_metadata_and_created_at():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nested" / "memory.db"  # parent is created
        metadata = {"source": "race", "km": 21.1, "tags": ["hm", "pb"],
                    "verified": True, "note": None,
                    "nested": {"city": "Bengaluru — ಬೆಂಗಳೂರು"}}
        with SQLiteMemoryStore(path) as store:
            doc_id = store.add_document("half marathon finisher",
                                        metadata, doc_id="race-1",
                                        created_at=1_700_000_000.5)
        # Reopen: a fresh process would see exactly this.
        with SQLiteMemoryStore(path) as store:
            doc = store.get_document(doc_id)
            assert doc.text == "half marathon finisher"
            assert doc.metadata == metadata
            assert doc.created_at == 1_700_000_000.5
            assert len(store) == 1 and "race-1" in store
            assert store.stats()["schema_version"] == SCHEMA_VERSION


def test_replace_by_id_keeps_created_at_and_position():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    original = store.get_document("pool")
    store.add_document("the swimmer now trains open water",
                       {"source": "lake"}, doc_id="pool")
    assert len(store) == 3
    replaced = store.get_document("pool")
    assert replaced.text.endswith("open water")
    assert replaced.metadata == {"source": "lake"}
    assert replaced.created_at == original.created_at
    assert [d.id for d in store.list_documents()] == \
        ["race", "pool", "notes"]
    # The cached search index must not serve the replaced text.
    assert store.search("freestyle intervals") == []
    assert store.search("open water")[0].id == "pool"
    store.close()


def test_delete_clear_and_missing():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    assert store.get_document("nope") is None
    assert store.delete_document("notes") is True
    assert store.delete_document("notes") is False
    assert store.search("planner goals") == []
    assert store.clear_documents() == 2
    assert len(store) == 0 and store.search("runner") == []
    store.close()


def test_add_many_shapes_and_generated_ids():
    store = SQLiteMemoryStore(":memory:")
    ids = store.add_many([
        "alpha beta",
        ("gamma delta", {"source": "x"}),
        {"text": "epsilon zeta", "id": "custom",
         "metadata": {"source": "y"}},
    ])
    assert len(set(ids)) == 3 and ids[-1] == "custom"
    assert store.get_document(ids[1]).metadata == {"source": "x"}
    assert [d.text for d in store.list_documents(limit=2, offset=1)] == \
        ["gamma delta", "epsilon zeta"]
    store.close()


def test_list_documents_metadata_filter():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    hits = store.list_documents(filter={"kind": "sport"})
    assert [d.id for d in hits] == ["race", "pool"]
    hits = store.list_documents(
        filter=lambda d: d.metadata["source"] != "race", limit=1)
    assert [d.id for d in hits] == ["pool"]
    store.close()


def test_invalid_document_rejected_without_writing():
    store = SQLiteMemoryStore(":memory:")
    for bad_call in (
        lambda: store.add_document(""),
        lambda: store.add_document("   "),
        lambda: store.add_document("ok text", doc_id=""),
        lambda: store.add_document("ok text", {"bad": object()}),
        lambda: store.add_document("ok text", metadata=["not", "a", "map"]),
        # A bad item anywhere in a batch rejects the whole batch.
        lambda: store.add_many(["fine text", ""]),
    ):
        try:
            bad_call()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("invalid document should raise")
    assert len(store) == 0
    store.close()


# -- search ----------------------------------------------------------------

def test_tfidf_search_ranking_filter_and_threshold():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    hits = store.search("half marathon runner", k=2)
    assert hits[0].id == "race" and hits[0].score > 0
    assert hits[0].metadata["source"] == "race"
    assert store.search("quantum chromodynamics") == []
    assert store.search("   ") == []
    assert store.search("runner", min_score=0.99) == []
    hits = store.search("runner swimmer planner",
                        filter={"kind": "research"})
    assert [h.id for h in hits] == ["notes"]
    store.close()


def test_hybrid_search_returns_metadata():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    hits = store.hybrid_search("freestyle pool intervals", k=2)
    assert hits[0]["id"] == "pool"
    assert hits[0]["metadata"] == {"source": "pool", "kind": "sport"}
    assert "freestyle" in hits[0]["text"] and hits[0]["score"] > 0
    assert SQLiteMemoryStore(":memory:").hybrid_search("anything") == []
    store.close()


def test_search_k_must_be_positive():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    for bad_call in (lambda: store.search("runner", k=0),
                     lambda: store.hybrid_search("runner", k=-1),
                     lambda: store.search_episodes("runner", k=0)):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("k <= 0 should raise ValueError")
    store.close()


# -- vector memory bridge ----------------------------------------------------

def test_vector_memory_save_load_round_trip():
    mem = VectorMemory()
    mem.add("interval training improves VO2 max", {"source": "training"})
    mem.add("carbohydrate loading tops up glycogen", {"source": "food"})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.db"
        assert save_vector_memory(mem, path) == 2
        loaded = load_vector_memory(path)
    assert [d.id for d in loaded.documents] == \
        [d.id for d in mem.documents]
    assert loaded.search("VO2 max intervals")[0].metadata["source"] == \
        "training"
    # Auto-ids must not collide with loaded doc-N ids.
    assert loaded.add("a brand new memory") not in \
        {d.id for d in mem.documents}


def test_save_vector_memory_replace_vs_merge():
    store = _seeded(SQLiteMemoryStore(":memory:"))
    small = VectorMemory()
    small.add("only this document survives", doc_id="solo")
    store.save_vector_memory(small)  # merge: seeded docs are kept
    assert len(store) == 4
    store.save_vector_memory(small, replace=True)
    assert [d.id for d in store.list_documents()] == ["solo"]
    store.close()


# -- episodes ------------------------------------------------------------------

def _episodes():
    memory = EpisodicMemory()
    memory.record(Episode("saw the start line", "started running",
                          "found a rhythm", 0.5, timestamp=1000.0))
    memory.record(Episode("reached the finish", "sprinted",
                          "earned the medal", 1.0, timestamp=2000.0))
    return memory


def test_episode_round_trip_preserves_order_and_fields():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.db"
        assert save_episodic_memory(_episodes(), path) == 2
        loaded = load_episodic_memory(path)
    assert [(e.observation, e.action, e.outcome, e.reward, e.timestamp)
            for e in loaded.episodes] == [
        ("saw the start line", "started running", "found a rhythm",
         0.5, 1000.0),
        ("reached the finish", "sprinted", "earned the medal",
         1.0, 2000.0),
    ]


def test_episodes_append_vs_replace_and_recall():
    store = SQLiteMemoryStore(":memory:")
    store.save_episodes(_episodes(), replace=True)
    store.record_episode(Episode("swam freestyle intervals", "swam",
                                 "finished 1 km", 0.9, timestamp=3000.0))
    assert store.count_episodes() == 3
    # Saving again without replace appends (episodes have no ids)...
    store.save_episodes(_episodes())
    assert store.count_episodes() == 5
    # ...while replace snapshots exactly.
    store.save_episodes(_episodes(), replace=True)
    assert store.count_episodes() == 2
    assert store.search_episodes("finish medal sprinted")[0].outcome == \
        "earned the medal"
    assert [e.timestamp for e in store.list_episodes(limit=1, offset=1)] \
        == [2000.0]
    assert store.clear_episodes() == 2
    assert store.load_episodes().episodes == []
    store.close()


def test_documents_and_episodes_share_one_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.db"
        with SQLiteMemoryStore(path) as store:
            _seeded(store)
            store.save_episodes(_episodes(), replace=True)
            assert store.stats()["documents"] == 3
            assert store.stats()["episodes"] == 2
        # One-shot helpers keep the other half of the file intact.
        save_vector_memory(VectorMemory(), path)  # replaces documents
        assert len(load_episodic_memory(path).episodes) == 2
        save_episodic_memory(EpisodicMemory(), path)  # replaces episodes
        assert len(load_vector_memory(path)) == 0


# -- safety ----------------------------------------------------------------------

def test_sql_injection_is_stored_literally():
    hostile = "'); DROP TABLE documents; --"
    store = SQLiteMemoryStore(":memory:")
    store.add_document(f"a note about {hostile} injection",
                       {"source": hostile}, doc_id=hostile)
    store.record_episode(Episode(hostile, hostile, hostile, 0.0,
                                 timestamp=1.0))
    # Tables intact, values returned verbatim, lookups still work.
    assert store.get_document(hostile).metadata["source"] == hostile
    assert store.search("injection note")[0].id == hostile
    assert store.list_documents(filter={"source": hostile})[0].id == hostile
    assert store.list_documents(
        filter={"source": "' OR '1'='1"}) == []
    assert store.load_episodes().episodes[0].observation == hostile
    assert store.delete_document(hostile) is True
    assert len(store) == 0 and store.count_episodes() == 1
    store.close()


def test_backup_to_creates_openable_copy():
    with tempfile.TemporaryDirectory() as tmp:
        store = _seeded(SQLiteMemoryStore(Path(tmp) / "memory.db"))
        backup = store.backup_to(Path(tmp) / "backup.db")
        store.close()
        with SQLiteMemoryStore(backup) as restored:
            assert len(restored) == 3
            assert restored.search("half marathon")[0].id == "race"


def test_closed_store_rejects_use():
    store = SQLiteMemoryStore(":memory:")
    store.close()
    store.close()  # closing twice is fine
    try:
        store.add_document("too late")
    except ValueError:
        pass
    else:
        raise AssertionError("closed store should raise ValueError")
