# Dashboard, Vector Memory & RAG

Three additions, all offline and dependency-free (pure Python / vanilla
JS, no API keys, no CDN):

| Piece | File(s) |
|---|---|
| TF-IDF vector memory | `src/agi_core/vector_memory.py` |
| Retrieval-augmented generation | `src/agi_core/rag.py` |
| Web dashboard | `dashboard/index.html`, `styles.css`, `app.js`, `data.js` |
| Demo | `examples/rag_demo.py` |
| Tests | `tests/test_vector_memory.py` |

## Run the dashboard

Either open the file directly in a browser:

```
dashboard/index.html
```

or serve the folder (nicer for editing `data.js` and refreshing):

```bash
python -m http.server --directory dashboard 8000
# then visit http://localhost:8000
```

It is static HTML/CSS/JS only — no backend, no network calls, no
tracking. Panels:

- **Summary cards + cognitive-cycle flow** — module/area/memory counts.
- **Vector-memory retrieval playground** — type a query; memories are
  ranked with the same TF-IDF + cosine approach as
  `vector_memory.py`, reimplemented in `app.js`. The answer line is
  extractive with a `[1]` citation, and the UI **abstains** when
  nothing scores above the 0.05 floor (try “stock market”).
- **Benchmarks** — canvas bar chart + table of narrow capabilities
  with sample sizes. **Placeholder data** (see below); deliberately no
  aggregate “AGI score”, per the project's evaluation philosophy.
- **Modules** — searchable/filterable grid mirroring `src/agi_core/`.
- Light/dark theme toggle; responsive; keyboard-focus visible.

## Placeholder data — replacing it with real results

`dashboard/data.js` sets `window.AGI_DASHBOARD_DATA` with `modules`,
`memories`, and `benchmarks`. The benchmark values and memories are
**illustrative placeholders, not measurements** — the page says so in
three places. To publish real numbers, regenerate `data.js` from the
evaluation suite, e.g.:

```python
import json
from agi_core.evaluation import default_suite
from agi_core.agent import Agent

results = default_suite(Agent).run()   # list of EvalResult(task, metric, score, n)
benchmarks = [
    {"name": r.task, "metric": r.metric, "value": r.score, "n": r.n}
    for r in results
]
# Merge into the existing data.js structure and rewrite the file.
print(json.dumps(benchmarks, indent=2))
```
Values must be normalised to 0–1, higher-is-better for the chart
(e.g. report `1 - mean_regret`, `1 - ECE`); keep the raw metric name
honest in the `metric` field and always include `n`.

Memories can likewise be exported from a `VectorMemory`
(`memory.documents`) or a `MemoryStream` (`stream.records`) into the
`{text, kind, importance, source}` shape.

## Vector memory API

```python
from agi_core.vector_memory import VectorMemory

mem = VectorMemory()
mem.add("the runner finished the half marathon", {"source": "race"})
mem.add_many(["freestyle swim intervals", ("planner searches goals", {"source": "notes"})])

for hit in mem.search("half marathon runner", k=3):
    print(hit.score, hit.id, hit.text, hit.metadata)

mem.search("runner", filter={"source": "race"})          # exact-match metadata
mem.search("runner", filter=lambda d: d.metadata.get("source") != "notes")
mem.add("updated text", doc_id="doc-1")                   # replace in place
mem.delete("doc-1")
mem.save("memory.json"); mem = VectorMemory.load("memory.json")
mem.stats()  # {'documents': ..., 'vocabulary': ..., 'embedder': 'TfidfEmbedder'}
```

How it works: sublinear TF × smoothed IDF (`log((1+N)/(1+df)) + 1`),
L2-normalised sparse vectors, cosine similarity, stopwords removed,
and an inverted index so search only scores documents sharing a term
with the query. Vectors are derived from stored term counts at query
time, so IDF always reflects the current corpus as documents are
added/replaced/deleted. It builds on `embeddings.tokenise` and leaves
the bag-of-words baseline untouched.

**Honest limit:** TF-IDF is lexical, not semantic — “car” won't match
“automobile”. For semantic retrieval pass any embedder with
`embed(text) -> dict | list[float]` (e.g. a local neural model you
install yourself; nothing here needs a key):

```python
mem = VectorMemory(embedder=my_embedder)   # storage/filter/persistence unchanged
```

## RAG API

```python
from agi_core.rag import RagPipeline

rag = RagPipeline()                       # no backend -> extractive answers
rag.ingest(long_text, source="guide")     # chunked (500 chars, 50 overlap)
rag.ingest_many([("training", "..."), ("nutrition", "...")])

ans = rag.answer("How does interval training improve VO2 max?")
ans.answer      # cited text, e.g. "Interval training improves VO2 max. [1]"
ans.citations   # [Citation(marker='[1]', source='training', score=..., ...)]
ans.grounded    # False when memory had nothing relevant -> abstention
```

With a language-model backend — anything implementing the
`agi_core.llm` interface `complete(prompt, system=...)` — the pipeline
builds a numbered, cited context block and instructs the model to
answer only from it. The backend is **not called at all** when
retrieval finds nothing relevant:

```python
from agi_core.llm import MockBackend      # offline; swap in a real backend
rag = RagPipeline(backend=MockBackend())
```

The agent's own history can be indexed through the same interface:

```python
rag.ingest_memory_stream(memory_stream)   # memory_stream.MemoryStream
rag.ingest_episodes(episodic_memory)      # memory.EpisodicMemory
rag.ingest_facts(semantic_memory)         # memory.SemanticMemory
```

Key parameters: `chunk_size`/`overlap` (chunking), `top_k`,
`min_score` (abstention floor, default 0.05 — TF-IDF cosine is
corpus-dependent, so tune it on your data rather than trusting it as
calibrated). `chunk_text()` is also exported standalone; it prefers
paragraph/sentence/word boundaries.

## Demo & tests

```bash
PYTHONPATH=src python examples/rag_demo.py
PYTHONPATH=src python -m pytest tests/test_vector_memory.py
```

The demo walks through vector search, cited extractive answers,
abstention, `MockBackend` generation with the exact prompt shown, and
memory-stream ingestion.

## Limitations

- Lexical retrieval only (see above); no stemming, so “run” ≠ “running”.
- In-memory store; JSON persistence saves documents and rebuilds the
  index on load. Fine for thousands of chunks, not a database.
- Extractive answers quote retrieved sentences — grounded, but not
  synthesised. Synthesis quality depends entirely on the backend you
  supply, and citations should still be checked.
- Dashboard data is a static snapshot; nothing updates live.
