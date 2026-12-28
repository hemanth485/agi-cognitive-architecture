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

## Regenerating dashboard data (`dashboard/generate_data.py`)

`dashboard/data.js` no longer needs hand-editing. The generator
(stdlib only, no imports of `agi_core`, so it cannot execute project
code) rebuilds it from three sources:

| Field | Source |
|---|---|
| `benchmarks`, `benchmarkMeta` | `benchmarks/results.json` (from `benchmarks/run_benchmarks.py`) |
| `modules` (`name`/`area`/`blurb`) | `src/agi_core/*.py`; blurbs from module docstrings, areas from a curated map in the generator (unknown modules land in `Other`, never dropped) |
| `testCount`, `stats` | `tests/test_*.py`, counted with `ast` (module-level `test_*` functions and `Test*` methods; parametrised cases count once) |
| `version` | `__version__` in `src/agi_core/__init__.py` |
| `memories` | Illustrative samples for the retrieval playground, labelled as such — there is no measured source for them |

```bash
python benchmarks/run_benchmarks.py   # refresh benchmarks/results.json
python dashboard/generate_data.py     # rewrite dashboard/data.js
python dashboard/generate_data.py --format json   # or dashboard/data.json
python dashboard/generate_data.py --stdout        # preview, write nothing
PYTHONPATH=src python -m pytest tests/test_dashboard_data.py
```

Details worth knowing:

- The output keeps the shape `app.js` already consumes
  (`window.AGI_DASHBOARD_DATA` with `version`/`modules`/`memories`/
  `benchmarks`) and adds `testCount`, `stats` and `benchmarkMeta`
  (source, timestamp, Python/platform, repeats, caveat) for future
  panels. Writes are atomic (temp file + rename).
- `results.json` records only mean/stdev/min/max/repeats per task, so
  metric labels come from a map in the generator mirroring
  `agi_core.evaluation`/`agi_core.benchmarks`, and each row's `n` is
  the number of repeated runs aggregated — not an invented per-run
  sample size. Raw `rawMean`/`stdev`/`min`/`max` are kept alongside
  the chart value.
- The chart needs 0–1, higher-is-better values: `bandit` (mean regret,
  lower is better) is published as `1 - mean_regret`, while
  `calibration` already reports `1 - error`. A task whose mean does
  not map into 0–1 makes the generator fail loudly rather than clamp
  silently — add an explicit mapping in `generate_data.py` first. No
  aggregate “AGI score” is computed.
- Serialisation is `json.dumps` plus unicode-escaping of `<`, `>`,
  `&`, U+2028 and U+2029, so a docstring or caveat containing
  `</script>` cannot break out if the data is ever inlined into HTML;
  the escapes round-trip losslessly in both JS and JSON output.
- Until `dashboard/index.html`/`app.js` copy is updated, the page
  still says “placeholder data” in its static text even after
  regenerating with real benchmark output; the generated file's
  header and `generatedNote` state the true provenance.
