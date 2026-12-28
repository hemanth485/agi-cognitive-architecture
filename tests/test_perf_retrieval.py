"""Tests for benchmarks/perf_retrieval.py.

Deliberately tiny sizes/queries/repeats: the whole file should run in
a couple of seconds (hard requirement: well under 30s).  Timing
assertions are structural only (percentile ordering, non-negative,
sample counts) -- asserting absolute latencies or scaling ratios would
flake on shared CI hardware.  The scaling numbers themselves come from
running the benchmark script; see docs/PERFORMANCE.md.
"""
import importlib.util
import json
import time
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "perf_retrieval",
    Path(__file__).resolve().parents[1] / "benchmarks" / "perf_retrieval.py")
perf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(perf)

SMALL_SIZES = [25, 60]


def _small_run(**overrides):
    kwargs = dict(n_queries=4, repeats=2, measure_memory=True)
    kwargs.update(overrides)
    return perf.run_benchmark(SMALL_SIZES, **kwargs)


# -- corpus / queries ---------------------------------------------------

def test_corpus_is_deterministic_and_shaped_as_documented():
    docs = perf.generate_corpus(50, seed=7)
    assert docs == perf.generate_corpus(50, seed=7)
    assert docs != perf.generate_corpus(50, seed=8)
    assert len(docs) == 50
    for i, doc in enumerate(docs):
        tokens = doc.split()
        assert len(tokens) == 40
        assert perf.SHARED_TERM in tokens          # common-term worst case
        assert f"uniq{i}" in tokens                # exactly one rare token
        assert sum(t.startswith("uniq") for t in tokens) == 1


def test_corpus_rejects_bad_arguments():
    with pytest.raises(ValueError):
        perf.generate_corpus(0)
    with pytest.raises(ValueError):
        perf.generate_corpus(10, doc_tokens=4)
    with pytest.raises(ValueError):
        perf.generate_queries(0, 5)
    with pytest.raises(ValueError):
        perf.generate_queries(10, 0)


def test_queries_cover_each_type():
    queries = perf.generate_queries(100, 6, seed=7)
    assert set(queries) == {"rare", "topical", "common", "no_match",
                            "subject"}
    assert all(len(v) == 6 for v in queries.values())
    assert all(q.startswith("uniq") for q in queries["rare"])
    assert queries["common"] == [perf.SHARED_TERM] * 6
    assert all(len(q.split()) == 3 for q in queries["topical"])
    # Rare/subject queries address the same sampled documents.
    assert [q[4:] for q in queries["rare"]] == \
        [q[len("entity"):] for q in queries["subject"]]


def test_corpus_stats_reports_document_frequencies():
    docs = perf.generate_corpus(120, seed=7)
    stats = perf.corpus_stats(docs, perf.generate_queries(120, 4, seed=7))
    assert stats["documents"] == 120
    assert stats["df_shared_term"] == 120
    assert stats["df_rare"] == 1
    assert 1 < stats["df_topical_mean"] < 120
    assert stats["vocabulary"] > 120  # unique tokens alone exceed n


# -- percentile / summary maths ------------------------------------------

def test_percentile_linear_interpolation():
    values = [1.0, 2.0, 3.0, 4.0]
    assert perf.percentile(values, 0) == 1.0
    assert perf.percentile(values, 50) == 2.5
    assert perf.percentile(values, 100) == 4.0
    assert perf.percentile([5.0], 95) == 5.0
    assert perf.percentile([3.0, 1.0, 2.0], 50) == 2.0  # unsorted input
    with pytest.raises(ValueError):
        perf.percentile([], 50)
    with pytest.raises(ValueError):
        perf.percentile(values, 101)


def test_summarise_orders_percentiles_and_derives_qps():
    summary = perf.summarise([float(i) for i in range(1, 101)])
    assert summary["samples"] == 100
    assert summary["p50_ms"] <= summary["p95_ms"] <= summary["p99_ms"] \
        <= summary["max_ms"]
    assert summary["mean_ms"] == pytest.approx(50.5)
    assert summary["qps"] == pytest.approx(1000.0 / 50.5, rel=1e-3)
    with pytest.raises(ValueError):
        perf.summarise([])


# -- end-to-end small run -------------------------------------------------

def test_small_run_structure_and_correctness_spot_checks():
    start = time.perf_counter()
    data = _small_run()
    elapsed = time.perf_counter() - start
    # Budget guard, not a latency assertion: this run is sized to take
    # ~1s; 25s leaves huge headroom while still catching a blow-up
    # (e.g. someone raising the small sizes into quadratic territory).
    assert elapsed < 25.0

    assert data["sizes"] == SMALL_SIZES
    assert data["samples_per_query_type"] == 8
    assert data["caveats"]  # honest caveats travel with the numbers
    json.dumps(data)  # report must stay JSON-serialisable

    for row in data["results"]:
        assert row["corpus"]["documents"] == row["documents"]
        assert set(row["components"]) == set(perf.COMPONENTS)
        for name, comp in row["components"].items():
            assert not comp.get("skipped"), name
            assert comp["build_ms"] >= 0
            assert comp["build_ms_per_doc"] >= 0
            for qtype, stats in comp["queries"].items():
                assert stats["samples"] == 8, (name, qtype)
                assert 0 <= stats["p50_ms"] <= stats["p95_ms"] \
                    <= stats["p99_ms"] <= stats["max_ms"]
                assert stats["mean_ms"] >= 0
            if "rare" in comp["queries"]:
                # Unique-token query must rank its document first.
                assert comp["rare_top1_rate"] == 1.0, name
            if name == "sqlite":
                assert comp["cold_search_ms"] >= 0
                assert comp["search_after_write_ms"] >= 0
            if name in ("sqlite", "legacy_bow"):
                # C-side storage / tracemalloc-unfriendly; see docs.
                assert comp["memory_peak_bytes"] is None
            else:
                assert comp["memory_peak_bytes"] > 0
                assert comp["memory_peak_bytes_per_doc"] > 0
        # Inverted-index designs return nothing for an absent term.
        for name in ("vector_memory", "hybrid"):
            assert row["components"][name]["queries"]["no_match"][
                "samples"] == 8
            assert row["components"][name]["no_match_empty"] is True
        # Full-scan memories have no relevance threshold: they always
        # return k records, matched or not.  (Documented behaviour,
        # asserted here so a change is a conscious one.)
        assert set(row["components"]["memory_stream"]["queries"]) == \
            {"rare", "topical"}


def test_caps_skip_quadratic_components_above_limit():
    data = perf.run_benchmark(
        [60], n_queries=2, repeats=1, measure_memory=False,
        semantic_max=50, legacy_max=50)
    comps = data["results"][0]["components"]
    assert comps["semantic"]["skipped"] is True
    assert comps["legacy_bow"]["skipped"] is True
    assert "cap" in comps["semantic"]["skip_reason"]
    assert not comps["vector_memory"].get("skipped")
    assert comps["vector_memory"]["memory_peak_bytes"] is None


def test_component_subset_and_validation():
    data = perf.run_benchmark([40], n_queries=2, repeats=1,
                              components=["vector_memory"],
                              measure_memory=False)
    assert set(data["results"][0]["components"]) == {"vector_memory"}
    with pytest.raises(ValueError):
        perf.run_benchmark([40], components=["nope"])
    with pytest.raises(ValueError):
        perf.run_benchmark([])
    with pytest.raises(ValueError):
        perf.run_benchmark([0])
    with pytest.raises(ValueError):
        perf.run_benchmark([40], repeats=0)


def test_markdown_report_contains_tables_and_caveats():
    report = perf.to_markdown(perf.run_benchmark(
        [25], n_queries=2, repeats=1, measure_memory=False))
    assert "# Retrieval / memory performance" in report
    assert "## Build and memory" in report
    assert "## Query latency: common (ms)" in report
    assert "Synthetic corpus" in report
    for name in perf.COMPONENTS:
        assert name in report


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    # Explicit tiny sizes rather than --quick (100,1000): same code
    # path, a fraction of the runtime on shared hardware.
    out = tmp_path / "perf.json"
    md = tmp_path / "perf.md"
    rc = perf.main(["--sizes", "25,60", "--queries", "2", "--repeats", "1",
                    "--no-memory", "--out", str(out),
                    "--markdown", str(md)])
    assert rc == 0
    assert "Retrieval / memory performance" in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["sizes"] == [25, 60]
    assert md.read_text(encoding="utf-8").startswith(
        "# Retrieval / memory performance")
