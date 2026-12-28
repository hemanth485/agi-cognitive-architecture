"""Vector memory + RAG demo: offline, no API key, pure Python.

Run from the repo root:
    PYTHONPATH=src python examples/rag_demo.py

Shows (1) TF-IDF vector-memory search with metadata, (2) cited
extractive RAG answers, (3) abstention when memory has nothing
relevant, (4) generation through the existing MockBackend interface,
and (5) ingesting the agent's own MemoryStream records.
"""
from agi_core.llm import MockBackend
from agi_core.memory_stream import MemoryStream
from agi_core.rag import RagPipeline
from agi_core.vector_memory import VectorMemory

DOCS = [
    ("training",
     "Interval training improves VO2 max. Short fast repeats with "
     "recovery raise the pace a runner can sustain. Zone 2 easy runs "
     "build the aerobic base underneath the speed work."),
    ("swimming",
     "Freestyle efficiency comes from a long body line, early vertical "
     "forearm catch, and steady exhalation underwater. Drills with "
     "intervals every 25 metres build toward continuous swimming."),
    ("architecture",
     "The cognitive architecture combines working memory, episodic "
     "memory, semantic memory, a planner, a world model, and a safety "
     "layer. A configurator allocates compute across modules."),
    ("nutrition",
     "Carbohydrate loading before a marathon tops up glycogen stores. "
     "Protein after training supports muscle repair."),
]


def main() -> None:
    print("== 1. Vector memory (TF-IDF + cosine) ==")
    mem = VectorMemory()
    for source, text in DOCS:
        mem.add(text, {"source": source})
    print("stats:", mem.stats())
    for hit in mem.search("how to swim freestyle efficiently", k=2):
        print(f"  {hit.score:.3f}  [{hit.metadata['source']}] {hit.text[:70]}...")

    print("\n== 2. RAG, extractive answers with citations (no LLM) ==")
    rag = RagPipeline()
    rag.ingest_many(DOCS)
    for question in ("How does interval training improve VO2 max?",
                     "What does the architecture combine?"):
        ans = rag.answer(question)
        print(f"Q: {question}\nA: {ans.answer}")
        for c in ans.citations:
            print(f"   {c.marker} {c.source} (score {c.score:.3f})")

    print("\n== 3. Abstention when memory has nothing relevant ==")
    ans = rag.answer("What is the stock price of the moon colony?")
    print(f"grounded={ans.grounded}  A: {ans.answer}")

    print("\n== 4. RAG with an LLM backend (MockBackend, offline) ==")
    backend = MockBackend(responses={
        "vo2": "Interval repeats raise VO2 max and sustainable pace [1].",
    })
    rag_llm = RagPipeline(backend=backend)
    rag_llm.ingest_many(DOCS)
    ans = rag_llm.answer("interval training VO2 max")
    print(f"A: {ans.answer}")
    print("prompt sent to backend:\n" + "\n".join(
        "   " + line for line in ans.prompt.splitlines()))

    print("\n== 5. Ingesting the agent's own memory stream ==")
    stream = MemoryStream()
    stream.add("ran 16 km around five lakes at sunrise", importance=8)
    stream.add("completed 1 km freestyle swim with intervals", importance=9)
    stream.add("tidied the desk", importance=2)
    rag.ingest_memory_stream(stream)
    ans = rag.answer("five lakes sunrise run")
    print(f"A: {ans.answer}  (source: {ans.citations[0].source})")

    print("\nDashboard: open dashboard/index.html in a browser "
          "(see docs/DASHBOARD.md).")


if __name__ == "__main__":
    main()
