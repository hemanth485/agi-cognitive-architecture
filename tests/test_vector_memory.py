"""Vector memory + RAG tests (plain asserts, tempfile only -- no fixtures,
so they run under pytest or a bare function runner)."""
import math
import tempfile
from pathlib import Path

from agi_core.embeddings import BowEmbedder
from agi_core.llm import MockBackend
from agi_core.memory import Episode, EpisodicMemory, Fact, SemanticMemory
from agi_core.memory_stream import MemoryStream
from agi_core.rag import RagPipeline, chunk_text
from agi_core.vector_memory import TfidfEmbedder, VectorMemory, sparse_cosine


# -- TF-IDF embedder ---------------------------------------------------

def test_tfidf_rare_term_outweighs_common_term():
    emb = TfidfEmbedder().fit([
        "the agent runs", "the agent sleeps", "the agent eats",
        "the agent swims",
    ])
    assert emb.idf("swims") > emb.idf("agent")
    assert "the" not in emb.vocabulary  # stopwords are not indexed
    vec = emb.embed("agent swims")
    assert vec["swims"] > vec["agent"]
    assert math.isclose(math.sqrt(sum(v * v for v in vec.values())), 1.0)


def test_sparse_cosine_basics():
    assert sparse_cosine({"a": 1.0}, {"a": 2.0}) == 1.0
    assert sparse_cosine({"a": 1.0}, {"b": 1.0}) == 0.0
    assert sparse_cosine({}, {"a": 1.0}) == 0.0


# -- VectorMemory -------------------------------------------------------

def _seeded():
    mem = VectorMemory()
    mem.add("the runner finished the half marathon in Bengaluru",
            {"source": "race", "kind": "sport"})
    mem.add("the swimmer trained freestyle intervals in the pool",
            {"source": "pool", "kind": "sport"})
    mem.add("the agent planner searches over goals and actions",
            {"source": "notes", "kind": "research"})
    return mem


def test_search_ranks_relevant_document_first():
    results = _seeded().search("half marathon runner", k=2)
    assert results[0].metadata["source"] == "race"
    assert results[0].score > 0
    assert all(r.score > 0 for r in results)  # zero-overlap dropped


def test_search_no_overlap_and_empty_store():
    assert _seeded().search("quantum chromodynamics lattice") == []
    assert VectorMemory().search("anything") == []
    assert _seeded().search("   ") == []


def test_metadata_filter_dict_and_callable():
    mem = _seeded()
    hits = mem.search("runner swimmer planner", k=5,
                      filter={"kind": "research"})
    assert [h.metadata["source"] for h in hits] == ["notes"]
    hits = mem.search("runner swimmer planner", k=5,
                      filter=lambda d: d.metadata["source"] != "race")
    assert "race" not in [h.metadata["source"] for h in hits]


def test_replace_by_id_and_delete():
    mem = VectorMemory()
    mem.add("old fact about cats", doc_id="fact-1")
    mem.add("new fact about dogs", doc_id="fact-1")
    assert len(mem) == 1
    assert mem.search("cats") == []
    assert mem.search("dogs")[0].id == "fact-1"
    assert mem.delete("fact-1") is True
    assert mem.delete("fact-1") is False
    assert len(mem) == 0 and mem.search("dogs") == []


def test_add_many_and_stats():
    mem = VectorMemory()
    ids = mem.add_many(["alpha beta", ("gamma delta", {"source": "x"}),
                        {"text": "epsilon zeta", "id": "custom"}])
    assert ids[-1] == "custom" and len(mem) == 3
    stats = mem.stats()
    assert stats["documents"] == 3 and stats["vocabulary"] == 6
    assert stats["embedder"] == "TfidfEmbedder"


def test_empty_text_rejected():
    mem = VectorMemory()
    for bad in ("", "   "):
        try:
            mem.add(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("empty text should raise ValueError")


def test_min_score_threshold():
    mem = _seeded()
    assert mem.search("runner", min_score=0.99) == []
    assert mem.search("runner", min_score=0.0)


def test_persistence_round_trip():
    mem = _seeded()
    with tempfile.TemporaryDirectory() as tmp:
        path = mem.save(Path(tmp) / "memory.json")
        loaded = VectorMemory.load(path)
    assert len(loaded) == len(mem)
    assert loaded.search("freestyle pool")[0].metadata["source"] == "pool"
    # Auto-ids must not collide with loaded doc-N ids.
    new_id = loaded.add("a brand new memory")
    assert new_id not in {d.id for d in mem.documents}


def test_custom_embedder_dense_and_sparse():
    # Existing BowEmbedder only knows fitted vocab; fit it first.
    bow = BowEmbedder().fit(["cats chase mice", "dogs chase balls"])
    mem = VectorMemory(embedder=bow)
    mem.add("cats chase mice")
    mem.add("dogs chase balls")
    assert "cats" in mem.search("cats mice", k=1)[0].text

    class SparseEmbedder:
        def embed(self, text):
            return {w: 1.0 for w in text.lower().split()}

    mem = VectorMemory(embedder=SparseEmbedder())
    mem.add("red fox")
    mem.add("blue whale")
    assert mem.search("fox", k=1)[0].text == "red fox"
    assert mem.stats()["vocabulary"] is None


# -- Chunking -----------------------------------------------------------

def test_chunk_text_short_and_empty():
    assert chunk_text("hello world") == ["hello world"]
    assert chunk_text("   ") == []


def test_chunk_text_respects_size_and_overlaps():
    text = " ".join(f"sentence number {i} about running." for i in range(60))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)
    # Overlap: the tail of one chunk reappears at the next chunk's start.
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_chunk_text_validation():
    for kwargs in ({"chunk_size": 0}, {"chunk_size": 10, "overlap": 10},
                   {"chunk_size": 10, "overlap": -1}):
        try:
            chunk_text("some text here", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kwargs} should raise ValueError")


# -- RAG pipeline --------------------------------------------------------

_DOCS = [
    ("training", "Interval training improves VO2 max. Short fast repeats "
                 "raise the pace a runner can sustain."),
    ("nutrition", "Carbohydrate loading before a marathon tops up glycogen "
                  "stores for race day."),
    ("architecture", "The cognitive architecture combines episodic memory, "
                     "a planner, and a safety layer."),
]


def _pipeline(**kwargs):
    rag = RagPipeline(**kwargs)
    rag.ingest_many(_DOCS)
    return rag


def test_rag_extractive_answer_has_citations():
    ans = _pipeline().answer("How does interval training improve VO2 max?")
    assert ans.grounded
    assert ans.citations and ans.citations[0].source == "training"
    assert "[1]" in ans.answer and "VO2" in ans.answer
    assert ans.context.startswith("[1] (training)")


def test_rag_abstains_without_relevant_memory():
    backend = MockBackend(default="should not be called")
    ans = _pipeline(backend=backend).answer(
        "What is the capital of the moon colony?")
    assert not ans.grounded
    assert ans.citations == []
    assert "don't have enough" in ans.answer
    assert backend.calls == []  # no generation on empty retrieval


def test_rag_with_mock_backend_gets_cited_prompt():
    backend = MockBackend(responses={"vo2": "Intervals raise VO2 max [1]."})
    ans = _pipeline(backend=backend).answer("interval training VO2 max")
    assert ans.grounded and ans.answer == "Intervals raise VO2 max [1]."
    assert "[1] (training)" in ans.prompt
    assert backend.calls and "only the numbered context" in backend.calls[0][0]


def test_rag_ingest_chunks_long_document():
    rag = RagPipeline(chunk_size=200, overlap=40)
    ids = rag.ingest(" ".join(f"fact {i} about swimming technique."
                               for i in range(60)), source="swim-guide")
    assert len(ids) > 3
    hit = rag.retrieve("swimming technique", k=1)[0]
    assert hit.metadata["source"] == "swim-guide"
    assert hit.metadata["chunk_count"] == len(ids)


def test_rag_ingests_existing_memory_types():
    stream = MemoryStream()
    stream.add("ran 16 km around five lakes at sunrise", importance=8)
    episodic = EpisodicMemory()
    episodic.record(Episode("saw a medal", "picked it up", "celebrated", 1.0))
    semantic = SemanticMemory()
    semantic.add(Fact("Bengaluru", "is in", "Karnataka"))

    rag = RagPipeline()
    rag.ingest_memory_stream(stream)
    rag.ingest_episodes(episodic)
    rag.ingest_facts(semantic)
    assert len(rag.memory) == 3
    assert rag.answer("five lakes sunrise run").citations[0].source == \
        "memory_stream"
    assert rag.answer("Bengaluru Karnataka").citations[0].source == \
        "semantic_memory"
    assert rag.answer("medal celebrated").citations[0].source == \
        "episodic_memory"


def test_rag_empty_question_rejected():
    try:
        _pipeline().answer("  ")
    except ValueError:
        pass
    else:
        raise AssertionError("empty question should raise ValueError")
