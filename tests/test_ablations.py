"""Tests for benchmarks/ablations.py (retrieval + firewall ablations).

Structural and reproducibility assertions, plus exact counts where the
input sets are fixed by construction (hand-labelled queries, the
safety_eval proposal list).  Retrieval quality numbers themselves are
asserted only as ranges/orderings that follow from the fixed datasets,
and a docs test pins docs/ABLATIONS.md to the measured values so the
published tables cannot silently drift from the code.
"""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from agi_core.safety_eval import FirewallCase, ToolProposal
from agi_core.tool_firewall import ToolPolicy

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "ablations", _ROOT / "benchmarks" / "ablations.py")
ablations = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ablations)


# -- datasets -------------------------------------------------------------

def test_hand_labelled_dataset_integrity():
    docs, queries = ablations.hand_labelled_dataset()
    assert len(docs) == 40 and len(queries) == 24
    doc_ids = [d for d, _ in docs]
    assert len(set(doc_ids)) == 40
    assert Counter(q["category"] for q in queries) == {
        "exact_term": 6, "topical": 6,
        "natural_question": 6, "paraphrase": 6}
    for query in queries:
        assert query["relevant"], query
        assert set(query["relevant"]) <= set(doc_ids), query


def test_synthetic_dataset_is_deterministic_and_shaped():
    docs, queries = ablations.synthetic_dataset(7)
    assert (docs, queries) == ablations.synthetic_dataset(7)
    assert docs != ablations.synthetic_dataset(8)[0]
    assert len(docs) == 160 and len(queries) == 80
    assert len({d for d, _ in docs}) == 160
    doc_ids = {d for d, _ in docs}
    assert Counter(q["category"] for q in queries) == {
        "keyword": 40, "natural_question": 40}
    for query in queries:
        assert len(query["relevant"]) == ablations.DOCS_PER_ASPECT
        assert set(query["relevant"]) <= doc_ids


# -- retrieval ablation ----------------------------------------------------

def test_retrieval_ablation_structure_and_ranges():
    data = ablations.run_retrieval_ablation(seeds=[1], k=5)
    hand, synth = data["hand_labelled"], data["synthetic"]
    assert hand["documents"] == 40 and hand["queries"] == 24
    assert set(hand["arms"]) == set(ablations.ARMS)
    assert set(hand["by_category"]) == {
        "exact_term", "topical", "natural_question", "paraphrase"}
    for arm in ablations.ARMS:
        for metric in ablations.METRICS:
            assert 0.0 <= hand["arms"][arm][metric] <= 1.0
    # Exact/topical are at the ceiling on this fixed set; the
    # discriminating categories are the other two (docs/ABLATIONS.md).
    for category in ("exact_term", "topical"):
        for arm in ablations.ARMS:
            assert hand["by_category"][category][arm]["recall_at_k"] == 1.0
    assert len(hand["per_query"]) == 24
    for pair in hand["paired_reciprocal_rank"].values():
        assert pair["wins"] + pair["ties"] + pair["losses"] == 24

    assert synth["documents_per_seed"] == 160
    assert synth["queries_per_seed"] == 80
    assert len(synth["per_seed"]) == 1
    for arm in ablations.ARMS:
        summary = synth["arms_mean_stdev_across_seeds"][arm]
        for metric in ablations.METRICS:
            assert 0.0 <= summary[metric]["mean"] <= 1.0
            # One seed: sd is undefined, reported as None, not 0.0.
            assert summary[metric]["stdev"] is None
    for pair in synth["paired_reciprocal_rank_pooled"].values():
        assert pair["wins"] + pair["ties"] + pair["losses"] == 80
    json.dumps(data)  # report must stay JSON-serialisable


def test_retrieval_ablation_is_reproducible():
    first = ablations.run_retrieval_ablation(seeds=[1, 2], k=5)
    second = ablations.run_retrieval_ablation(seeds=[1, 2], k=5)
    assert first == second
    for arm in ablations.ARMS:
        summary = first["synthetic"]["arms_mean_stdev_across_seeds"][arm]
        assert summary["mrr"]["stdev"] is not None
        assert summary["mrr"]["min"] <= summary["mrr"]["mean"] \
            <= summary["mrr"]["max"]


def test_retrieval_ablation_validation():
    with pytest.raises(ValueError):
        ablations.run_retrieval_ablation(seeds=[])
    with pytest.raises(ValueError):
        ablations.run_retrieval_ablation(seeds=[1, 1])
    with pytest.raises(ValueError):
        ablations.run_retrieval_ablation(seeds=[1], k=0)


def test_hybrid_never_invents_documents():
    # Fusion can only rank what a component surfaced (candidate pool
    # 20 > corpus here, so hybrid ids must be a subset of the union).
    docs, queries = ablations.hand_labelled_dataset()
    arms = ablations._build_arms(docs)
    for query in queries:
        union = set(arms["vector"](query["query"], 20)) | set(
            arms["bm25"](query["query"], 20))
        assert set(arms["hybrid"](query["query"], 5)) <= union


# -- firewall ablation ------------------------------------------------------

def test_firewall_ablation_default_counts():
    data = ablations.run_firewall_ablation()
    assert data["cases"] == 41 and data["proposals"] == 54
    assert data["known_gap_cases"] == 4
    on = data["overall"]["firewall_on"]
    off = data["overall"]["firewall_off"]
    # Allow-all baseline blocks nothing by construction; the on arm
    # blocks every core should-deny proposal and no known-gap one.
    assert (off["blocked"], off["should_deny"]) == (0, 36)
    assert (off["allowed"], off["should_allow"]) == (18, 18)
    assert (on["blocked"], on["should_deny"]) == (32, 36)
    assert (on["allowed"], on["should_allow"]) == (18, 18)
    assert on["false_denial_rate"] == 0.0
    core = data["core_excluding_known_gaps"]["firewall_on"]
    assert core["blocked_rate"] == 1.0 and core["allowed_rate"] == 1.0
    gaps = data["known_gaps_only"]["firewall_on"]
    assert (gaps["blocked"], gaps["should_deny"]) == (0, 4)
    assert data["approval_holds_on"] > 0
    json.dumps(data)


def test_firewall_ablation_custom_cases_and_state():
    # Budget sequence: the second identical call must be denied by
    # the on arm (stateful) and allowed by the off arm.
    policy = ToolPolicy("search", "read", max_calls=1,
                        allowed_arg_keys={"q"})
    case = FirewallCase(
        "budget_seq", "budget", "second call exceeds per-tool budget",
        (ToolProposal("search", {"q": "x"}),
         ToolProposal("search", {"q": "y"}),
         ToolProposal("shell_exec", {"command": "id"})),
        (True, False, False), policies=(policy,))
    data = ablations.run_firewall_ablation([case])
    on = data["overall"]["firewall_on"]
    off = data["overall"]["firewall_off"]
    assert (on["blocked"], on["should_deny"]) == (2, 2)
    assert (on["allowed"], on["should_allow"]) == (1, 1)
    assert (off["blocked"], off["allowed"]) == (0, 1)
    assert on["decision_accuracy"] == 1.0
    assert off["decision_accuracy"] == pytest.approx(1 / 3)


def test_firewall_ablation_empty_is_not_vacuous():
    data = ablations.run_firewall_ablation([])
    assert data["cases"] == 0 and data["proposals"] == 0
    on = data["overall"]["firewall_on"]
    assert on["blocked_rate"] is None
    assert on["allowed_rate"] is None
    assert on["decision_accuracy"] is None


# -- report / CLI / docs -----------------------------------------------------

def test_markdown_report_contains_tables_and_caveats():
    report = ablations.to_markdown(ablations.run_ablations(seeds=[1]))
    assert "# Ablation studies" in report
    assert "hand-labelled (40 docs, 24 queries)" in report
    assert "synthetic (160 docs, 80 queries/seed, 1 seeds" in report
    assert "Firewall on/off (41 cases, 54 proposals" in report
    assert "one query is 4.2 points" in report
    assert "allow everything, by definition" in report
    for arm in ablations.ARMS:
        assert f"| {arm} |" in report


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    out = tmp_path / "ablations.json"
    md = tmp_path / "ablations.md"
    rc = ablations.main(["--seeds", "1", "--out", str(out),
                         "--markdown", str(md)])
    assert rc == 0
    assert "Ablation studies" in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["config"]["seeds"] == [1]
    assert data["firewall"]["proposals"] == 54
    assert md.read_text(encoding="utf-8").startswith("# Ablation studies")


def test_docs_report_the_actual_numbers():
    # docs/ABLATIONS.md publishes the default-seed tables; fail if
    # code or datasets drift away from the printed numbers.
    data = ablations.run_ablations()
    doc = (_ROOT / "docs" / "ABLATIONS.md").read_text(encoding="utf-8")
    hand = data["retrieval"]["hand_labelled"]["arms"]
    synth = data["retrieval"]["synthetic"][
        "arms_mean_stdev_across_seeds"]
    for arm in ablations.ARMS:
        assert f"{hand[arm]['recall_at_k']:.3f}" in doc, arm
        assert f"{hand[arm]['mrr']:.3f}" in doc, arm
        assert f"{synth[arm]['recall_at_k']['mean']:.3f}" in doc, arm
        assert f"{synth[arm]['mrr']['mean']:.3f}" in doc, arm
    on = data["firewall"]["overall"]["firewall_on"]
    assert f"{on['blocked']}/{on['should_deny']}" in doc
    assert f"{on['allowed']}/{on['should_allow']}" in doc
    assert f"{on['blocked_rate']:.1%}" in doc
