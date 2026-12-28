"""Performance / scaling checks for retrieval and memory components.

Measures, over deterministic synthetic corpora of increasing size, how
build (indexing) time, query latency percentiles, and Python memory
footprint scale for the retrieval/memory pieces of ``agi_core``:

* ``vector_memory``   -- TF-IDF + inverted index (``VectorMemory``)
* ``hybrid``          -- BM25 + TF-IDF fused with RRF (``HybridRetriever``)
* ``memory_stream``   -- recency/importance/relevance scan (``MemoryStream``)
* ``episodic``        -- word-overlap + recency scan (``EpisodicMemory``)
* ``semantic``        -- fact list, duplicate-checked add (``SemanticMemory``)
* ``sqlite``          -- ``SQLiteMemoryStore`` (``:memory:``), warm search
  plus the cold index-rebuild cost after writes
* ``legacy_bow``      -- bag-of-words ``VectorStore`` from
  ``agi_core.embeddings``; capped at small sizes because every ``add``
  re-embeds the whole store

Synthetic corpus: each document has ~``doc_tokens`` tokens -- the shared
term ``agent`` (in every document, the worst case for an inverted
index), terms from one of 24 topic clusters, Zipf-skewed general
vocabulary, and one unique token ``uniq<i>``.  Query types probe the
candidate-set size each design actually pays for:

* ``rare``     -- a unique token (1 matching document)
* ``topical``  -- 3 terms from one topic cluster (a slice of the corpus)
* ``common``   -- ``agent`` (every document matches)
* ``no_match`` -- a token absent from the corpus
* ``subject``  -- semantic-memory lookup by exact subject (1 fact)

Honest caveats (also emitted in every report):

* Synthetic text is not your text.  Real corpora have different term
  distributions, document lengths, and metadata; treat these numbers as
  scaling shapes and orders of magnitude, not capacity planning.
* Latencies are wall-clock on whatever machine ran this, Python-level
  and single-threaded, GC left enabled.  p99 over tens of samples is
  close to the max; it is not a production tail-latency estimate.
* Build times are a single run per size (median of 3 for cheap
  components at n <= 1000), so small-n build numbers are noisy.
* Memory is ``tracemalloc`` peak for a rebuild including corpus
  generation: Python allocations only.  It excludes the interpreter
  and fragmentation, and is reported as null for SQLite (C-side
  storage) and ``legacy_bow`` (tracing its millions of transient
  float allocations makes the pass itself unrepresentatively slow;
  its footprint is ~n_docs x vocabulary dense floats).
* ``semantic`` is capped at 5000 facts and ``legacy_bow`` at 200
  documents by default: their build costs grow quadratically, and the
  point is to show the shape without making this script take minutes.
  Raise ``--semantic-max`` / ``--legacy-max`` to measure further.
* SQLite is measured with ``:memory:`` and batch inserts, so disk,
  WAL/fsync, and per-document transaction costs are *not* included.
  Its warm search delegates to ``VectorMemory``; what is SQLite-specific
  is the cold rebuild of the in-memory index after any write.
* ``MemoryStream``/``EpisodicMemory`` records all share one timestamp
  and importance, and ``MemoryStream``'s ``last_accessed`` mutation is
  reset (untimed) before each query, isolating scan cost.  Without
  that isolation, min-max recency normalisation amplifies the tiny
  last-accessed difference of previously returned records to a full
  score point, and they can outrank a unique-token match on the next
  query; spread-out timestamps have the same ranking effect.  Neither
  changes cost.
* This measures speed, not retrieval quality.  The only correctness
  check is a spot-check that a unique-token query ranks its document
  first (``rare_top1_rate``); use ``retrieval_metrics`` for quality.

Usage:
    python benchmarks/perf_retrieval.py                 # full default run
    python benchmarks/perf_retrieval.py --quick         # smoke run
    python benchmarks/perf_retrieval.py --sizes 100,1000,5000 \
        --queries 10 --repeats 3 --out benchmarks/perf_results.json \
        --markdown benchmarks/perf_results.md

The default run takes on the order of a minute or two on a small
shared VM (the 10k common-term queries and the capped quadratic
builds dominate); ``--quick`` finishes in seconds.  See
``docs/PERFORMANCE.md`` for interpretation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agi_core.embeddings import VectorStore  # noqa: E402
from agi_core.hybrid_retrieval import HybridRetriever  # noqa: E402
from agi_core.memory import Episode, EpisodicMemory, Fact, SemanticMemory  # noqa: E402
from agi_core.memory_stream import MemoryStream  # noqa: E402
from agi_core.sqlite_memory import SQLiteMemoryStore  # noqa: E402
from agi_core.vector_memory import VectorMemory  # noqa: E402

TOPICS = 24
TOPIC_WORDS = 40
GENERAL_VOCAB = 3000
SHARED_TERM = "agent"
BASE_TIME = 1_700_000_000.0

DEFAULT_SIZES = (100, 1000, 5000, 10000)
DEFAULT_SEMANTIC_MAX = 5000
DEFAULT_LEGACY_MAX = 200

CAVEATS = [
    "Synthetic corpus (shared term in every doc, 24 topic clusters, "
    "Zipf-skewed general vocab, one unique token per doc); real text "
    "will differ. Read shapes/orders of magnitude, not absolutes.",
    "Wall-clock, single-threaded, GC enabled, on the reporting machine. "
    "p99 over tens of samples is near the max, not a production tail.",
    "Build time is one run per size (median of 3 for cheap components "
    "at n<=1000); small-n build numbers are noisy.",
    "Memory is tracemalloc peak Python allocation for a rebuild "
    "including corpus generation; excludes interpreter/fragmentation; "
    "null for sqlite (C-side) and legacy_bow (tracemalloc overhead on "
    "its transient floats is unrepresentative).",
    "semantic capped at 5000 and legacy_bow at 200 by default because "
    "their builds are quadratic; raise the caps to measure further.",
    "SQLite uses :memory: + batch inserts: no disk/WAL/fsync or "
    "per-document transaction cost. Warm search delegates to "
    "VectorMemory; cold fields show the index rebuild after writes.",
    "MemoryStream/Episodic records share one timestamp/importance and "
    "MemoryStream last_accessed is reset untimed per query to isolate "
    "scan cost; without that, min-max recency normalisation lets "
    "previously returned records outrank exact matches (ranking, not "
    "cost).",
    "Speed only, not retrieval quality; rare_top1_rate is a spot-check "
    "that a unique-token query ranks its document first.",
]


# ---------------------------------------------------------------- corpus

def generate_corpus(n: int, seed: int = 7, doc_tokens: int = 40) -> list:
    """Deterministic synthetic documents (see module docstring)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if doc_tokens < 8:
        raise ValueError("doc_tokens must be at least 8")
    rng = random.Random(seed)
    topic_tokens = max(2, doc_tokens // 3)
    general_tokens = doc_tokens - topic_tokens - 2  # shared + unique
    docs = []
    for i in range(n):
        topic = i % TOPICS
        tokens = [SHARED_TERM]
        tokens += [f"t{topic}w{rng.randrange(TOPIC_WORDS)}"
                   for _ in range(topic_tokens)]
        # random()**2 skews toward low indices: a few general terms are
        # common, most are rare, roughly Zipf-shaped.
        tokens += [f"w{int(GENERAL_VOCAB * rng.random() ** 2)}"
                   for _ in range(general_tokens)]
        tokens.append(f"uniq{i}")
        rng.shuffle(tokens)
        docs.append(" ".join(tokens))
    return docs


def generate_queries(n_docs: int, n_queries: int, seed: int = 7) -> dict:
    """Deterministic queries per type for a corpus of ``n_docs`` docs."""
    if n_docs <= 0 or n_queries <= 0:
        raise ValueError("n_docs and n_queries must be positive")
    rng = random.Random(seed + 1)
    rare_idx = [rng.randrange(n_docs) for _ in range(n_queries)]
    topical = []
    for _ in range(n_queries):
        topic = rng.randrange(TOPICS)
        terms = rng.sample(range(TOPIC_WORDS), 3)
        topical.append(" ".join(f"t{topic}w{t}" for t in terms))
    return {
        "rare": [f"uniq{i}" for i in rare_idx],
        "topical": topical,
        "common": [SHARED_TERM] * n_queries,
        "no_match": ["zzqqxxyy"] * n_queries,
        "subject": [f"entity{i}" for i in rare_idx],
    }


def corpus_stats(docs: list, queries: dict) -> dict:
    """Vocabulary / document-frequency context for interpreting latency."""
    df: Counter = Counter()
    total_tokens = 0
    for doc in docs:
        tokens = doc.split()
        total_tokens += len(tokens)
        df.update(set(tokens))
    topical_terms = [t for q in queries["topical"] for t in q.split()]
    return {
        "documents": len(docs),
        "vocabulary": len(df),
        "mean_doc_tokens": round(total_tokens / len(docs), 2),
        "df_shared_term": df[SHARED_TERM],
        "df_topical_mean": round(
            statistics.mean(df[t] for t in topical_terms), 2),
        "df_rare": 1,
    }


# ---------------------------------------------------------------- timing

def percentile(values: list, q: float) -> float:
    """``q``-th percentile (0-100), linear interpolation between ranks
    (the NumPy default method)."""
    if not values:
        raise ValueError("percentile of empty sample")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[int(rank)])
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarise(samples_ms: list) -> dict:
    """Latency summary in milliseconds; ``qps`` is 1000/mean."""
    if not samples_ms:
        raise ValueError("cannot summarise empty sample")
    mean = statistics.mean(samples_ms)
    return {
        "samples": len(samples_ms),
        "mean_ms": round(mean, 4),
        "p50_ms": round(percentile(samples_ms, 50), 4),
        "p95_ms": round(percentile(samples_ms, 95), 4),
        "p99_ms": round(percentile(samples_ms, 99), 4),
        "max_ms": round(max(samples_ms), 4),
        "qps": round(1000.0 / mean, 2) if mean > 0 else None,
    }


def time_queries(search: Callable, queries: list, repeats: int,
                 reset: Optional[Callable] = None) -> tuple:
    """Time ``search(query)`` over ``queries`` x ``repeats``.

    One untimed warmup pass first (caches, lazy structures), GC
    collected beforehand but left enabled during timing.  ``reset``,
    if given, runs untimed before every query to undo state mutation
    from the previous one (``MemoryStream.retrieve`` touches
    ``last_accessed``), so probes stay independent.  Returns
    ``(samples_ms, first_repeat_results)`` so callers can spot-check
    correctness on results they already paid for.
    """
    for query in queries:
        if reset is not None:
            reset()
        search(query)
    gc.collect()
    samples = []
    first_results = []
    for rep in range(repeats):
        for query in queries:
            if reset is not None:
                reset()
            start = time.perf_counter_ns()
            result = search(query)
            samples.append((time.perf_counter_ns() - start) / 1e6)
            if rep == 0:
                first_results.append(result)
    return samples, first_results


def _rare_top1_rate(queries: list, results: list,
                    top_text: Callable) -> Optional[float]:
    """Fraction of unique-token queries whose top hit contains the token."""
    if not queries:
        return None
    hits = 0
    for query, result in zip(queries, results):
        if result and query in top_text(result[0]).split():
            hits += 1
    return round(hits / len(queries), 4)


# ------------------------------------------------------------- components
# Each builder takes the corpus and returns (object, search_fn, top_text)
# where search_fn(query) -> list of hits and top_text(hit) -> str.
# ``query_types`` limits measurement to types that add information for
# that design (e.g. a full scan costs the same whether anything matches).

def _build_vector_memory(docs: list, k: int):
    mem = VectorMemory()
    mem.add_many(docs)
    return mem, (lambda q: mem.search(q, k=k)), (lambda r: r.text)


def _build_hybrid(docs: list, k: int):
    retriever = HybridRetriever()
    for doc in docs:
        retriever.add(doc)
    return retriever, (lambda q: retriever.search(q, k=k)), \
        (lambda r: r["text"])


def _build_memory_stream(docs: list, k: int):
    stream = MemoryStream()
    for doc in docs:
        stream.add(doc, importance=5.0, when=BASE_TIME)
    search = lambda q: stream.retrieve(q, k=k, now=BASE_TIME + 3600)  # noqa: E731
    return stream, search, (lambda r: r.text)


def _build_episodic(docs: list, k: int):
    mem = EpisodicMemory()
    for doc in docs:
        mem.record(Episode(doc, "act", "outcome", 0.0, timestamp=BASE_TIME))
    return mem, (lambda q: mem.retrieve(q, k=k)), (lambda r: r.observation)


def _build_semantic(docs: list, k: int):
    # Facts are derived from the index, not the text: subject entity<i>
    # is unique, predicate rel<i%10> is shared.  ``docs`` only sets n.
    mem = SemanticMemory()
    for i in range(len(docs)):
        mem.add(Fact(f"entity{i}", f"rel{i % 10}", f"value{i}"))
    search = lambda q: mem.query(subject=q)  # noqa: E731
    return mem, search, (lambda r: r.subject)


def _build_sqlite(docs: list, k: int):
    store = SQLiteMemoryStore(":memory:")
    store.add_documents(docs)
    return store, (lambda q: store.search(q, k=k)), (lambda r: r.text)


def _build_legacy_bow(docs: list, k: int):
    store = VectorStore()
    for doc in docs:
        store.add(doc)
    return store, (lambda q: store.search(q, k=k)), (lambda r: r[0])


COMPONENTS = {
    "vector_memory": {
        "build": _build_vector_memory,
        "query_types": ("rare", "topical", "common", "no_match"),
        "repeat_build": True, "measure_memory": True, "max_size": None,
    },
    "hybrid": {
        "build": _build_hybrid,
        "query_types": ("rare", "topical", "common", "no_match"),
        "repeat_build": True, "measure_memory": True, "max_size": None,
    },
    "memory_stream": {
        "build": _build_memory_stream,
        "query_types": ("rare", "topical"),
        "reset": lambda stream: [setattr(r, "last_accessed", BASE_TIME)
                                 for r in stream.records],
        "repeat_build": True, "measure_memory": True, "max_size": None,
    },
    "episodic": {
        "build": _build_episodic,
        "query_types": ("rare", "topical"),
        "repeat_build": True, "measure_memory": True, "max_size": None,
    },
    "semantic": {
        "build": _build_semantic,
        "query_types": ("subject",),
        "repeat_build": True, "measure_memory": True,
        "max_size": DEFAULT_SEMANTIC_MAX,
    },
    "sqlite": {
        "build": _build_sqlite,
        # Warm search is VectorMemory.search; rare/topical suffice to
        # confirm that, cold/after-write fields carry the SQLite cost.
        "query_types": ("rare", "topical"),
        "repeat_build": True, "measure_memory": False, "max_size": None,
    },
    "legacy_bow": {
        "build": _build_legacy_bow,
        "query_types": ("rare", "topical"),
        # No tracemalloc pass: tracing the re-embed loop's transient
        # floats costs ~10x the build itself.  Footprint is roughly
        # n_docs x vocabulary dense floats (see docs/PERFORMANCE.md).
        "repeat_build": False, "measure_memory": False,
        "max_size": DEFAULT_LEGACY_MAX,
    },
}


def _measure_memory_peak(build: Callable, n: int, seed: int,
                         doc_tokens: int, k: int) -> int:
    """tracemalloc peak bytes for corpus generation + build."""
    tracemalloc.start()
    try:
        docs = generate_corpus(n, seed=seed, doc_tokens=doc_tokens)
        obj, _, _ = build(docs, k)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del obj, docs
    gc.collect()
    return peak


def benchmark_component(name: str, docs: list, queries: dict, *,
                        k: int = 5, repeats: int = 3, seed: int = 7,
                        doc_tokens: int = 40,
                        measure_memory: bool = True) -> dict:
    """Build one component over ``docs`` and time its query types."""
    spec = COMPONENTS[name]
    n = len(docs)
    build_repeats = 3 if (spec["repeat_build"] and n <= 1000) else 1
    build_ms = []
    obj = search = top_text = None
    for _ in range(build_repeats):
        gc.collect()
        start = time.perf_counter_ns()
        obj, search, top_text = spec["build"](docs, k)
        build_ms.append((time.perf_counter_ns() - start) / 1e6)
        if _ < build_repeats - 1:
            _close(obj)
    result = {
        "documents": n,
        "build_ms": round(statistics.median(build_ms), 4),
        "build_runs": build_repeats,
        "build_ms_per_doc": round(statistics.median(build_ms) / n, 6),
        "queries": {},
    }

    if name == "sqlite":
        # First search after the batch write rebuilds the in-memory
        # TF-IDF index from rows; that is the cold cost.  (Single
        # sample -- it is a rebuild, not a latency distribution.)
        start = time.perf_counter_ns()
        search(queries["topical"][0])
        result["cold_search_ms"] = round(
            (time.perf_counter_ns() - start) / 1e6, 4)

    reset = (lambda: spec["reset"](obj)) if "reset" in spec else None
    for qtype in spec["query_types"]:
        samples, first_results = time_queries(
            search, queries[qtype], repeats, reset=reset)
        result["queries"][qtype] = summarise(samples)
        if qtype == "rare":
            result["rare_top1_rate"] = _rare_top1_rate(
                queries[qtype], first_results, top_text)
        if qtype == "no_match":
            result["no_match_empty"] = all(
                len(r) == 0 for r in first_results)

    if name == "sqlite":
        # Any write invalidates the cached index, so the next search
        # pays a full rebuild even for a one-document change.
        obj.add_document(f"{SHARED_TERM} brandnewtoken afterwrite")
        start = time.perf_counter_ns()
        search(queries["topical"][0])
        result["search_after_write_ms"] = round(
            (time.perf_counter_ns() - start) / 1e6, 4)

    if measure_memory and spec["measure_memory"]:
        peak = _measure_memory_peak(spec["build"], n, seed, doc_tokens, k)
        result["memory_peak_bytes"] = peak
        result["memory_peak_bytes_per_doc"] = round(peak / n, 2)
    else:
        result["memory_peak_bytes"] = None
        result["memory_peak_bytes_per_doc"] = None

    _close(obj)
    return result


def _close(obj) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        close()


# ------------------------------------------------------------------- run

def run_benchmark(sizes=DEFAULT_SIZES, *, n_queries: int = 10,
                  repeats: int = 3, seed: int = 7, k: int = 5,
                  doc_tokens: int = 40, components: Optional[list] = None,
                  semantic_max: int = DEFAULT_SEMANTIC_MAX,
                  legacy_max: int = DEFAULT_LEGACY_MAX,
                  measure_memory: bool = True) -> dict:
    """Run all (or selected) components over each corpus size."""
    sizes = list(sizes)
    if not sizes or any(not isinstance(s, int) or s <= 0 for s in sizes):
        raise ValueError("sizes must be positive integers")
    if n_queries <= 0 or repeats <= 0 or k <= 0:
        raise ValueError("n_queries, repeats and k must be positive")
    names = list(components) if components else list(COMPONENTS)
    unknown = [name for name in names if name not in COMPONENTS]
    if unknown:
        raise ValueError(f"unknown components: {unknown}")
    caps = {"semantic": semantic_max, "legacy_bow": legacy_max}

    rows = []
    for n in sizes:
        docs = generate_corpus(n, seed=seed, doc_tokens=doc_tokens)
        queries = generate_queries(n, n_queries, seed=seed)
        row = {"documents": n,
               "corpus": corpus_stats(docs, queries),
               "components": {}}
        for name in names:
            cap = caps.get(name, COMPONENTS[name]["max_size"])
            if cap is not None and n > cap:
                row["components"][name] = {
                    "documents": n, "skipped": True,
                    "skip_reason": f"n={n} exceeds cap {cap} "
                                   f"(quadratic build; raise the cap "
                                   f"to measure)",
                }
                continue
            row["components"][name] = benchmark_component(
                name, docs, queries, k=k, repeats=repeats, seed=seed,
                doc_tokens=doc_tokens, measure_memory=measure_memory)
        rows.append(row)

    return {
        "generated_at_unix": time.time(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "seed": seed, "k": k, "doc_tokens": doc_tokens,
        "queries_per_type": n_queries, "repeats": repeats,
        "samples_per_query_type": n_queries * repeats,
        "sizes": sizes,
        "caps": caps,
        "caveats": CAVEATS,
        "results": rows,
    }


def to_markdown(data: dict) -> str:
    """Render a run as Markdown tables (build/memory, then per query type)."""
    lines = [
        "# Retrieval / memory performance",
        "",
        f"Python {data['python']} on {data['platform']}; "
        f"seed={data['seed']}, k={data['k']}, "
        f"~{data['doc_tokens']} tokens/doc, "
        f"{data['queries_per_type']} queries/type x {data['repeats']} "
        f"repeats = {data['samples_per_query_type']} samples per cell.",
        "",
        "Caveats:",
        *[f"- {c}" for c in data["caveats"]],
        "",
        "## Build and memory",
        "",
        "| Docs | Component | Build ms | Build ms/doc | Peak KB/doc | "
        "Rare top-1 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in data["results"]:
        for name, comp in row["components"].items():
            if comp.get("skipped"):
                lines.append(f"| {row['documents']} | {name} | skipped "
                             f"(cap) | | | |")
                continue
            peak = comp["memory_peak_bytes_per_doc"]
            peak_str = f"{peak / 1024:.2f}" if peak is not None else "n/a"
            top1 = comp.get("rare_top1_rate")
            lines.append(
                f"| {row['documents']} | {name} | {comp['build_ms']:.2f} "
                f"| {comp['build_ms_per_doc']:.4f} | {peak_str} "
                f"| {top1 if top1 is not None else 'n/a'} |")
            if "cold_search_ms" in comp:
                lines.append(
                    f"| {row['documents']} | {name} cold search / "
                    f"after 1 write | {comp['cold_search_ms']:.2f} / "
                    f"{comp['search_after_write_ms']:.2f} ms | | | |")

    query_types = []
    for row in data["results"]:
        for comp in row["components"].values():
            for qtype in comp.get("queries", {}):
                if qtype not in query_types:
                    query_types.append(qtype)
    for qtype in query_types:
        lines += ["", f"## Query latency: {qtype} (ms)", "",
                  "| Docs | Component | p50 | p95 | p99 | max | mean | qps |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for row in data["results"]:
            for name, comp in row["components"].items():
                stats = comp.get("queries", {}).get(qtype)
                if stats is None:
                    continue
                lines.append(
                    f"| {row['documents']} | {name} | {stats['p50_ms']:.3f} "
                    f"| {stats['p95_ms']:.3f} | {stats['p99_ms']:.3f} "
                    f"| {stats['max_ms']:.3f} | {stats['mean_ms']:.3f} "
                    f"| {stats['qps']} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrieval/memory performance and scaling checks.")
    parser.add_argument("--sizes", default=",".join(map(str, DEFAULT_SIZES)),
                        help="comma-separated corpus sizes")
    parser.add_argument("--queries", type=int, default=10,
                        help="queries per type")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--doc-tokens", type=int, default=40)
    parser.add_argument("--components", default=None,
                        help="comma-separated subset of: "
                             + ",".join(COMPONENTS))
    parser.add_argument("--semantic-max", type=int,
                        default=DEFAULT_SEMANTIC_MAX)
    parser.add_argument("--legacy-max", type=int, default=DEFAULT_LEGACY_MAX)
    parser.add_argument("--no-memory", action="store_true",
                        help="skip the tracemalloc rebuild pass")
    parser.add_argument("--quick", action="store_true",
                        help="smoke run: sizes 100,1000, fewer queries, "
                             "no memory pass")
    parser.add_argument("--out", default=None, help="write JSON results here")
    parser.add_argument("--markdown", default=None,
                        help="write Markdown report here")
    args = parser.parse_args(argv)

    if args.quick:
        sizes, n_queries, repeats = [100, 1000], 5, 2
        measure_memory = False
    else:
        sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
        n_queries, repeats = args.queries, args.repeats
        measure_memory = not args.no_memory
    components = ([c.strip() for c in args.components.split(",") if c.strip()]
                  if args.components else None)

    data = run_benchmark(
        sizes, n_queries=n_queries, repeats=repeats, seed=args.seed,
        k=args.k, doc_tokens=args.doc_tokens, components=components,
        semantic_max=args.semantic_max, legacy_max=args.legacy_max,
        measure_memory=measure_memory)
    report = to_markdown(data)
    print(report)
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=2),
                                  encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
