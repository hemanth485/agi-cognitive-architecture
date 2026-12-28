# Performance: retrieval and memory scaling

*Research scaffold, not achieved AGI. Everything here is stdlib-only
and works offline; no API key or network is involved.*

How do the retrieval/memory components scale as the corpus grows?
`benchmarks/perf_retrieval.py` answers with synthetic corpora of
100 / 1,000 / 5,000 / 10,000 documents and latency percentiles per
query type. Short version: the TF-IDF inverted index is fine until a
query term matches a large slice of the corpus; the full-scan
memories (`MemoryStream`, `EpisodicMemory`) cost ~70–95 ms per query
at 10k records regardless of what you ask; and two components have
quadratic *builds* (`SemanticMemory.add`, legacy `VectorStore.add`)
that cap them at toy sizes. Nothing here is a production search
engine, and the numbers below say roughly where each piece stops
being comfortable.

## How to run

```bash
python benchmarks/perf_retrieval.py --quick      # smoke run, seconds
python benchmarks/perf_retrieval.py              # full default run
python benchmarks/perf_retrieval.py --sizes 100,1000,5000 \
    --queries 10 --repeats 3 \
    --out benchmarks/perf_results.json \
    --markdown benchmarks/perf_results.md
python -m pytest tests/test_perf_retrieval.py -q # structural tests, ~3s
```

The full default run took 107 s on the machine below (the 10k
common-term queries and the capped quadratic builds dominate).
Useful flags: `--components vector_memory,hybrid` for a subset,
`--no-memory` to skip the `tracemalloc` rebuild pass,
`--semantic-max` / `--legacy-max` to raise the caps on the quadratic
components, `--doc-tokens` for longer documents.

## Methodology

- **Corpus** (deterministic, seed 7): ~40 tokens/document — the
  shared term `agent` in *every* document, ~13 terms from one of 24
  topic clusters, Zipf-skewed general vocabulary, and one unique
  token `uniq<i>` per document. Vocabulary grows 2,297 (n=100) →
  13,961 (n=10,000); a topical term's document frequency grows
  1.2 → 117 over the same range.
- **Query types** probe candidate-set size: `rare` (unique token,
  1 match), `topical` (3 topic terms, a slice of the corpus),
  `common` (`agent`, every document matches — the inverted-index
  worst case), `no_match` (absent token), and `subject` (exact
  semantic-memory lookup). k=5, 10 queries/type × 3 repeats = 30
  samples per cell, one untimed warmup pass, GC collected beforehand
  but left enabled during timing.
- **Build** is one run per size (median of 3 for cheap components at
  n≤1,000). **Memory** is `tracemalloc` peak for a rebuild including
  corpus generation (Python allocations only; null for SQLite and
  the legacy store, see caveats).
- **Correctness spot-check**: a unique-token query must rank its
  document first (`rare_top1_rate`). It was 1.0 for every component
  at every measured size. This is a sanity check, not a quality
  evaluation — use `retrieval_metrics` for that.
- **Machine**: Python 3.12.3, Linux x86_64, AMD EPYC 9D25 shared VM,
  single-threaded, measured 2026-12-28. A quiet desktop will be
  faster; a busier shared box slower. Read shapes and orders of
  magnitude, not absolutes.

Not measured: `WorkingMemory` (capacity-bounded, default 7 items —
nothing to scale), `RagPipeline.retrieve` (delegates to
`VectorMemory`; ingest chunking is a separate cost),
`TieredMemory.search_recall` (a full scan of the recall list, same
shape as `EpisodicMemory`), disk-backed SQLite (see caveats), and
any neural embedder behind the custom-embedder interface (that path
scores every document per query — expect full-scan shape plus
embedding cost).

## Results

### Build time and memory

| Docs | Component | Build ms | Build ms/doc | Peak KB/doc |
|---:|---|---:|---:|---:|
| 100 | vector_memory | 5.4 | 0.054 | 9.24 |
| 100 | hybrid | 8.9 | 0.089 | 12.38 |
| 100 | memory_stream | 0.06 | 0.0006 | 0.39 |
| 100 | episodic | 0.06 | 0.0006 | 0.39 |
| 100 | semantic | 0.68 | 0.0068 | 0.52 |
| 100 | sqlite (`:memory:`, batch) | 1.9 | 0.019 | n/a |
| 100 | legacy_bow | 945.6 | 9.46 | n/a |
| 1,000 | vector_memory | 41.3 | 0.041 | 6.28 |
| 1,000 | hybrid | 147.0 | 0.147 | 8.97 |
| 1,000 | memory_stream | 0.54 | 0.0005 | 0.38 |
| 1,000 | episodic | 0.49 | 0.0005 | 0.38 |
| 1,000 | semantic | 85.7 | 0.086 | 0.52 |
| 1,000 | sqlite | 14.3 | 0.014 | n/a |
| 5,000 | vector_memory | 190.4 | 0.038 | 5.50 |
| 5,000 | hybrid | 455.2 | 0.091 | 8.11 |
| 5,000 | memory_stream | 2.70 | 0.0005 | 0.38 |
| 5,000 | episodic | 2.40 | 0.0005 | 0.38 |
| 5,000 | semantic | 1,562.0 | 0.312 | 0.52 |
| 5,000 | sqlite | 72.4 | 0.014 | n/a |
| 10,000 | vector_memory | 463.6 | 0.046 | 5.56 |
| 10,000 | hybrid | 972.4 | 0.097 | 8.17 |
| 10,000 | memory_stream | 6.05 | 0.0006 | 0.38 |
| 10,000 | episodic | 5.27 | 0.0005 | 0.38 |
| 10,000 | sqlite | 143.8 | 0.014 | n/a |

Beyond the default caps, measured separately with the same script:
`semantic` at 10,000 facts builds in 6,219 ms (0.62 ms/fact);
`legacy_bow` at 200 documents builds in 5,405 ms (27 ms/doc) and
answers queries at ~38 ms p50.

SQLite cold costs (single sample each — an index rebuild, not a
distribution): first search after the batch write took 4.2 / 61 /
231 / 638 ms at n=100 / 1k / 5k / 10k, and a search after a single
additional write took 4.1 / 40 / 277 / 481 ms. Warm search matches
`vector_memory` below, because that is literally the code path.

### Query latency, p50 (p95) in ms

| Query | Component | n=100 | n=1,000 | n=5,000 | n=10,000 |
|---|---|---:|---:|---:|---:|
| rare | vector_memory | 0.037 (0.063) | 0.119 (0.165) | 0.485 (0.606) | 1.007 (1.248) |
| rare | hybrid | 0.111 (0.138) | 0.852 (0.904) | 4.566 (4.925) | 11.306 (12.246) |
| rare | memory_stream | 0.776 (0.860) | 8.834 (35.5) | 44.271 (45.5) | 91.045 (97.4) |
| rare | episodic | 0.682 (0.866) | 6.837 (32.5) | 34.057 (35.0) | 71.458 (78.4) |
| rare | sqlite (warm) | 0.038 (0.051) | 0.108 (0.128) | 0.494 (0.762) | 1.092 (1.881) |
| rare | legacy_bow | 14.225 (18.6) | — | — | — |
| topical | vector_memory | 0.091 (0.126) | 0.822 (1.061) | 4.038 (4.260) | 8.869 (12.495) |
| topical | hybrid | 0.198 (0.240) | 1.925 (2.079) | 11.156 (11.914) | 24.741 (26.428) |
| topical | memory_stream | 0.806 (0.879) | 9.198 (36.9) | 45.547 (46.8) | 94.096 (99.8) |
| topical | episodic | 0.548 (0.663) | 6.899 (33.5) | 35.083 (35.5) | 71.162 (72.7) |
| topical | sqlite (warm) | 0.091 (0.124) | 0.853 (1.075) | 5.152 (6.992) | 8.675 (9.673) |
| topical | legacy_bow | 14.224 (16.4) | — | — | — |
| common | vector_memory | 2.415 (2.928) | 26.877 (53.9) | 139.093 (150.5) | 289.023 (341.3) |
| common | hybrid | 2.744 (3.696) | 29.063 (58.0) | 156.220 (193.7) | 325.435 (387.4) |
| no_match | vector_memory | 0.011 (0.015) | 0.080 (0.096) | 0.448 (0.505) | 0.979 (1.291) |
| no_match | hybrid | 0.067 (0.093) | 0.629 (0.664) | 3.471 (3.634) | 7.487 (9.278) |
| subject | semantic | 0.004 (0.004) | 0.033 (0.041) | 0.168 (0.189) | 0.334 (0.363) |

The p95 spikes for `memory_stream`/`episodic` at n=1,000 (35 ms vs
9 ms p50) and `common` at n=1,000 are shared-machine contention /
GC noise, not a scaling feature — p50 is the column to compare.
p99 over 30 samples is close to the max and is in the JSON output,
but it is not a production tail-latency estimate.

## What the shapes mean

**`VectorMemory` pays per candidate, plus an O(n) floor.**
Topical p50 grows 0.09 → 8.9 ms as the candidate slice grows with
the corpus. Each candidate's TF-IDF vector is rebuilt from term
counts on every query, so IDF is always current — freshness bought
with per-query work. A common-term query makes every document a
candidate: 289 ms p50 at 10k (~29 µs per candidate scored, ~3.4
queries/second), and the topical numbers are consistent with the
same per-candidate cost. Real corpora rarely have a non-stopword term in 100%
of documents, but a term in 10% of 10k docs still costs ~30 ms by
the same arithmetic. Less obvious: even `rare` and `no_match`
queries grow linearly (0.037 → 1.0 ms; 0.011 → 0.98 ms) because
`search` rebuilds an insertion-order dict over all documents on
every call. At 10k that floor is ~1 ms before any scoring happens.
Memory is ~5.6 KB/doc at 10k (~56 MB peak for the corpus + index).

**`HybridRetriever` is ~3× `VectorMemory` on topical queries, and
its floor is much higher.** BM25 here has no inverted index: each
query recomputes average document length over all documents and
scans every document's term counts per query term. So `rare` costs
11.3 ms and even `no_match` 7.5 ms at 10k, vs ~1.0 ms for
`VectorMemory`. Build is ~2× and memory ~8.2 KB/doc (both indexes
plus stored texts). The fusion quality may be worth it; the
constant factor is the price, and it is mostly BM25 bookkeeping,
not fusion.

**`MemoryStream` and `EpisodicMemory` are full scans with a sort.**
~94 ms and ~71 ms p50 at 10k, essentially identical for `rare` and
`topical` — cost does not depend on whether anything matches, and
both always return k records (no relevance threshold; an unmatched
query still gets its "best" records). Token sets are rebuilt from
raw text on every query. In exchange, builds are near-free
(append-only, 0.0005 ms/doc) and memory is 0.38 KB/doc. Comfortable
to ~1k records (~7–9 ms); at 10k they are a per-turn budget item,
not a background detail. One ranking caveat found while measuring:
`MemoryStream.retrieve` mutates `last_accessed`, and min-max
recency normalisation amplifies that tiny difference to a full
score point — without the benchmark's per-query reset, previously
returned records outranked a unique-token match on subsequent
queries (rare top-1 fell to 1/4 at n=60). Spread-out timestamps do
the same thing. That is a ranking property to know about, separate
from cost.

**`SemanticMemory` queries fine and builds quadratically.**
Subject lookup is a linear scan but a cheap one (0.33 ms p50 at
10k facts). The problem is `add`: the duplicate check scans every
existing fact, so build ms/fact grows 0.0068 → 0.62 from n=100 to
10k and total build reaches 6.2 s at 10k. Fine for hundreds of
facts; a dict keyed by the (subject, predicate, object) triple
would make it linear.

**SQLite: cheap batch writes, warm search = `VectorMemory`,
expensive interleaving.** Batch insert is the fastest indexed build
(0.014 ms/doc, flat). But any write invalidates the cached
in-memory index, so the next search rebuilds it from rows:
~0.48–0.64 s at 10k, even after a one-document write. Batch writes
then many searches is the good pattern; write-search-write-search
at 10k documents pays half a second per search. (Measured with
`:memory:` and batch inserts — a file database adds WAL/fsync, and
per-document `add_document` transactions, neither measured here.)

**Legacy `VectorStore` (`embeddings.py`) is a toy baseline; treat
it as one.** Every `add` re-embeds the whole store into dense
vocabulary-length vectors: 0.95 s to build 100 documents, 5.4 s for
200, ~14 ms per query at n=100 and ~38 ms at n=200, with memory
growing as n × vocabulary floats. It exists as a transparent
baseline to compare against — `VectorMemory` replaces it for
anything real.

## If you need it faster (not done here)

In rough order of payoff per unit of change:

1. `VectorMemory.search`: maintain insertion order incrementally
   instead of rebuilding the order dict per query (removes the
   ~1 ms floor at 10k for rare/no-match queries).
2. `BM25Index`: add postings lists and cache average document
   length / document lengths (removes hybrid's full-scan floor).
3. `SemanticMemory.add`: index facts by triple in a dict.
4. `MemoryStream`/`EpisodicMemory`: cache token sets at add time;
   `heapq.nlargest` instead of a full sort; consider a relevance
   threshold so no-match queries can return empty.
5. `VectorMemory`: cache normalised document vectors behind an IDF
   version counter (accepting stale IDF between rebuilds), and
   `heapq.nlargest` over candidates — together these attack the
   common-term worst case, at the cost of the always-current IDF
   property.
6. `SQLiteMemoryStore`: update the cached index incrementally on
   write instead of invalidating it wholesale.

## Caveats

- Synthetic text is not your text. Term distribution, document
  length, and metadata filtering (unmeasured — a filter is checked
  per candidate) all move the numbers. `--doc-tokens` and
  `--sizes` let you probe your own shape, but only a real corpus
  settles it.
- Single-threaded, single process, no concurrency, no network, no
  neural embedding model. Custom-embedder `VectorMemory` scores
  every document per query by design.
- Build times are single runs (median-of-3 at small n); memory is
  `tracemalloc` Python allocation excluding the interpreter,
  fragmentation, SQLite's C-side storage, and the legacy store
  (tracing its transient floats costs ~10× its build, so its
  footprint is estimated analytically above, not measured).
- `MemoryStream`/`EpisodicMemory` records share one timestamp and
  importance, and `last_accessed` is reset untimed per query, to
  isolate scan cost. Real timestamp spread changes their ranking
  (see above), not their cost.
- Speed only. Retrieval quality, calibration, and whether hybrid
  fusion earns its 3× are separate questions
  (`retrieval_metrics`, `examples/hybrid_retrieval_demo.py`).
