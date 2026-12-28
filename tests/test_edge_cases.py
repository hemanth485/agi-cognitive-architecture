"""Property / fuzz-style edge-case tests (plain asserts, stdlib only -- no
fixtures or hypothesis dependency, so they run under pytest or a bare
function runner, like the rest of this suite).

Random cases use fixed seeds: a failure here reproduces exactly.  The
properties asserted are the invariants each module promises:

* hybrid_retrieval -- scores finite/positive/descending, replace-by-id is
  equivalent to a fresh index, RRF ignores duplicate ranks, a supplied
  VectorMemory is used as-is (even when empty or pre-populated).
* retrieval_metrics -- every metric stays in [0, 1] for any ranked list
  (duplicates included) and is monotone in k where it should be.
* tracing -- secrets never survive redaction, however deeply nested or
  whichever audit field they land in; the hash chain detects tampering.
* tool_firewall -- budgets are hard caps, denials never consume budget,
  and nothing above the risk ceiling / without approval is ever allowed.
"""
import math
import random
from contextlib import contextmanager

from agi_core.hybrid_retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion
from agi_core.retrieval_metrics import (
    evaluate_retriever, ndcg_at_k, recall_at_k, reciprocal_rank,
)
from agi_core.tool_firewall import RISK_ORDER, ToolFirewall, ToolPolicy
from agi_core.tracing import Span, Tracer, redact
from agi_core.vector_memory import VectorMemory


@contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


WORDS = ["cat", "dog", "zebra", "vo2", "interval", "marathon", "quantum",
         "toast", "runner", "pace", "swim", "bike", "zone2", "tempo"]


def _rand_text(rng, lo=0, hi=12):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


# -- hybrid_retrieval: BM25 ------------------------------------------------

def test_bm25_fuzz_scores_well_formed():
    rng = random.Random(20261228)
    for _ in range(60):
        idx = BM25Index(k1=rng.choice([0.5, 1.2, 1.5, 2.0]),
                        b=rng.choice([0.0, 0.5, 0.75, 1.0]))
        ids = [f"d{i}" for i in range(rng.randint(0, 15))]
        for doc_id in ids:
            idx.add(doc_id, _rand_text(rng))
        for _ in range(10):
            k = rng.randint(1, 20)
            hits = idx.search(_rand_text(rng, 1, 4) or "cat", k=k)
            assert len(hits) <= k
            assert len({d for d, _ in hits}) == len(hits)          # no dup ids
            assert all(d in ids for d, _ in hits)
            scores = [s for _, s in hits]
            assert all(math.isfinite(s) and s > 0 for s in scores)
            assert scores == sorted(scores, reverse=True)           # descending


def test_bm25_search_is_deterministic():
    rng = random.Random(7)
    idx = BM25Index()
    for i in range(30):
        idx.add(f"d{i}", _rand_text(rng, 1, 10))
    for query in ["cat", "vo2 interval", "zebra toast pace", "absent"]:
        assert idx.search(query, k=10) == idx.search(query, k=10)


def test_bm25_replace_equivalent_to_fresh_index():
    """Random add/replace sequences must not drift document frequencies:
    searching the mutated index equals searching a fresh index built from
    the final documents (same order)."""
    rng = random.Random(99)
    for _ in range(40):
        idx, final = BM25Index(), {}
        for _ in range(rng.randint(1, 40)):
            doc_id = f"d{rng.randint(0, 6)}"
            text = _rand_text(rng)
            idx.add(doc_id, text)
            final[doc_id] = text
        fresh = BM25Index()
        for doc_id, text in final.items():
            fresh.add(doc_id, text)
        for query in ["cat", "vo2 pace", "zebra", "cat dog swim"]:
            got, want = idx.search(query, k=10), fresh.search(query, k=10)
            assert [d for d, _ in got] == [d for d, _ in want], query
            for (_, s_got), (_, s_want) in zip(got, want):
                assert math.isclose(s_got, s_want, rel_tol=1e-9)


def test_bm25_rejects_bad_params_and_k():
    for kwargs in [{"k1": -1.0}, {"k1": float("nan")}, {"k1": float("inf")},
                   {"b": -0.1}, {"b": 1.1}, {"b": float("nan")}]:
        with raises(ValueError):
            BM25Index(**kwargs)
    idx = BM25Index()
    idx.add("a", "cat dog")
    for bad_k in [0, -1, -100]:
        with raises(ValueError):
            idx.search("cat", k=bad_k)
    with raises(TypeError):
        idx.add("b", None)
    with raises(TypeError):
        idx.search(None)


def test_bm25_empty_and_tokenless():
    idx = BM25Index()
    assert idx.search("cat") == []
    idx.add("empty", "")
    idx.add("punct", "!!! --- ...")
    assert idx.search("cat") == []
    assert idx.search("") == []
    assert idx.search("!!!") == []


def test_bm25_unicode_and_accents():
    idx = BM25Index()
    idx.add("cjk", "机器学习 入门指南")
    idx.add("accent", "café résumé naïve")
    idx.add("plain", "cooking pasta tonight")
    assert idx.search("机器学习")[0][0] == "cjk"
    assert idx.search("café")[0][0] == "accent"
    assert idx.search("cafe")[0][0] == "accent"      # accent-folded
    assert idx.search("resume")[0][0] == "accent"


# -- hybrid_retrieval: RRF ---------------------------------------------------

def test_rrf_fuzz_properties():
    rng = random.Random(4242)
    pool = [f"d{i}" for i in range(12)]
    for _ in range(200):
        rankings = [rng.sample(pool, rng.randint(0, len(pool)))
                    for _ in range(rng.randint(0, 4))]
        k = rng.choice([0, 1, 10, 60])
        fused = reciprocal_rank_fusion(rankings, k=k)
        scores = dict(fused)
        assert set(scores) == {d for r in rankings for d in r}
        assert [s for _, s in fused] == sorted(scores.values(), reverse=True)
        for doc, score in fused:
            want = sum(1.0 / (k + r.index(doc) + 1)
                       for r in rankings if doc in r)
            assert math.isclose(score, want)
            assert 0 < score <= len(rankings) / (k + 1)
        # Order of the input rankings must not change any score.
        shuffled = rankings[:]
        rng.shuffle(shuffled)
        permuted = dict(reciprocal_rank_fusion(shuffled, k=k))
        assert permuted.keys() == scores.keys()
        assert all(math.isclose(permuted[d], s) for d, s in scores.items())
        # An extra empty ranking is a no-op.
        assert dict(reciprocal_rank_fusion(rankings + [[]], k=k)) == scores


def test_rrf_duplicates_and_bad_k():
    # A doc repeated inside one ranking counts once, at its best rank.
    fused = dict(reciprocal_rank_fusion([["a", "a", "a"], ["b"]]))
    assert math.isclose(fused["a"], 1.0 / 61)
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    for bad_k in [-1, -0.5, float("nan")]:
        with raises(ValueError):
            reciprocal_rank_fusion([["a"]], k=bad_k)


# -- hybrid_retrieval: HybridRetriever ---------------------------------------

def test_hybrid_uses_supplied_memory_even_when_empty():
    memory = VectorMemory()                       # empty => falsy via __len__
    assert not memory
    retriever = HybridRetriever(memory=memory)
    assert retriever.memory is memory             # not a disjoint store
    retriever.add("interval training vo2", doc_id="train")
    assert "train" in memory                     # visible to the caller


def test_hybrid_indexes_prepopulated_memory():
    memory = VectorMemory()
    memory.add("zebra quantum flux capacitor", doc_id="z")
    memory.add("plain toast and jam", doc_id="t")
    retriever = HybridRetriever(memory=memory)
    hits = retriever.search("zebra quantum", k=2)
    assert hits and hits[0]["id"] == "z"
    assert hits[0]["text"] == "zebra quantum flux capacitor"   # not ""


def test_hybrid_fuzz_and_k_validation():
    rng = random.Random(31337)
    retriever = HybridRetriever()
    for i in range(25):
        retriever.add(_rand_text(rng, 1, 10), doc_id=f"d{i}")
    for _ in range(50):
        k = rng.randint(1, 30)
        hits = retriever.search(_rand_text(rng, 1, 3), k=k,
                                candidates=rng.randint(1, 30))
        assert len(hits) <= k
        assert len({h["id"] for h in hits}) == len(hits)
        assert all(h["text"] for h in hits)
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert all(math.isfinite(s) and s > 0 for s in scores)
    # candidates smaller than k must not cap the result count below k
    # when that many documents match.
    assert len(retriever.search("cat dog zebra vo2 interval marathon",
                                k=10, candidates=1)) > 1
    for kwargs in [{"k": 0}, {"k": -1}, {"candidates": 0}, {"candidates": -3}]:
        with raises(ValueError):
            retriever.search("cat", **kwargs)
    assert HybridRetriever().search("anything") == []
    assert retriever.search("") == []


def test_hybrid_replace_updates_both_indexes():
    retriever = HybridRetriever()
    retriever.add("cat dog bird", doc_id="a")
    retriever.add("zebra only now", doc_id="a")
    assert retriever.search("dog") == []
    hits = retriever.search("zebra")
    assert hits[0]["id"] == "a" and hits[0]["text"] == "zebra only now"


# -- retrieval_metrics --------------------------------------------------------

def test_metrics_fuzz_bounded_in_unit_interval():
    rng = random.Random(2026)
    pool = [f"d{i}" for i in range(10)]
    for _ in range(500):
        # Duplicates in the ranked list are allowed (a buggy retriever).
        ranked = [rng.choice(pool) for _ in range(rng.randint(0, 15))]
        relevant = set(rng.sample(pool, rng.randint(0, len(pool))))
        relevance = {d: rng.choice([0.0, 0.5, 1.0, 2.0, 3.0]) for d in pool}
        k = rng.randint(1, 15)
        for value in [recall_at_k(ranked, relevant, k),
                      reciprocal_rank(ranked, relevant),
                      ndcg_at_k(ranked, relevance, k)]:
            assert math.isfinite(value) and 0.0 <= value <= 1.0


def test_metrics_monotone_and_perfect():
    rng = random.Random(11)
    pool = [f"d{i}" for i in range(8)]
    for _ in range(200):
        ranked = rng.sample(pool, len(pool))
        relevant = set(rng.sample(pool, rng.randint(1, len(pool))))
        recalls = [recall_at_k(ranked, relevant, k) for k in range(1, 12)]
        assert recalls == sorted(recalls)                    # monotone in k
        relevance = {d: float(rng.randint(0, 3)) for d in pool}
        ideal = sorted(pool, key=lambda d: -relevance[d])
        if any(relevance.values()):
            assert math.isclose(ndcg_at_k(ideal, relevance, len(pool)), 1.0)
    assert recall_at_k(["a", "b"], {"a", "b"}, 2) == 1.0
    assert reciprocal_rank(["a"], {"a"}) == 1.0
    assert reciprocal_rank([], {"a"}) == 0.0
    assert recall_at_k(["a"], set(), 1) == 0.0
    assert ndcg_at_k(["a"], {}, 1) == 0.0
    assert ndcg_at_k([], {"a": 1.0}, 5) == 0.0


def test_metrics_reject_bad_inputs():
    for bad_k in [0, -1, -10]:
        with raises(ValueError):
            recall_at_k(["a"], {"a"}, bad_k)
        with raises(ValueError):
            ndcg_at_k(["a"], {"a": 1.0}, bad_k)
        with raises(ValueError):
            evaluate_retriever(lambda q, k: [], [{"query": "q",
                                                  "relevant": ["a"]}], k=bad_k)
    for bad_rel in [{"a": -1.0}, {"a": float("nan")}, {"a": float("inf")}]:
        with raises(ValueError):
            ndcg_at_k(["a"], bad_rel, 1)
    # A bare string is a sequence of characters, not a ranked list.
    with raises(TypeError):
        recall_at_k("abc", {"a"}, 2)
    with raises(TypeError):
        evaluate_retriever(lambda q, k: [{"id": "a"}],
                           [{"query": "q", "relevant": "ab"}], k=1)


def test_evaluate_retriever_fuzz_and_duplicates():
    rng = random.Random(555)
    pool = [f"d{i}" for i in range(6)]

    def flaky(query, k):  # duplicate-heavy retriever must not break bounds
        return [{"id": rng.choice(pool)} for _ in range(k)]

    cases = [{"query": f"q{i}",
              "relevant": rng.sample(pool, rng.randint(1, 3))}
             for i in range(30)]
    result = evaluate_retriever(flaky, cases, k=5)
    assert result["n"] == 30 and result["k"] == 5
    for key in ["recall_at_k", "mrr", "ndcg_at_k"]:
        assert 0.0 <= result[key] <= 1.0
    dup = evaluate_retriever(lambda q, k: [{"id": "a"}] * k,
                             [{"query": "q", "relevant": ["a", "b"]}], k=3)
    assert dup["ndcg_at_k"] <= 1.0 and dup["recall_at_k"] == 0.5
    assert evaluate_retriever(flaky, [], k=5) == {"n": 0}


# -- tracing -------------------------------------------------------------------

# Fake secrets, assembled so no credential-shaped literal sits in the repo.
FAKE_SECRETS = [
    "sk-" + "a" * 24,
    "sk-ant-" + "b" * 24,
    "ghp_" + "c" * 30,
    "AKIA" + "D" * 16,
    "xoxb-" + "1" * 12,
]


def test_redact_known_secret_shapes():
    for secret in FAKE_SECRETS:
        assert secret not in redact(f"using {secret} now")
    for text, leaked in [
        ("api_key=" + "e" * 16, "e" * 16),
        ("api-key: " + "f" * 16, "f" * 16),
        ("API_KEY = " + "g" * 16, "g" * 16),
        ("password=" + "h" * 12, "h" * 12),
        ('password="correct horse battery"', "correct horse"),
        ("token: " + "i" * 16, "i" * 16),
        ("secret=" + "j" * 16, "j" * 16),
        ("Authorization: Bearer " + "k" * 20, "k" * 20),
        ("bearer " + "l" * 20, "l" * 20),
    ]:
        assert leaked not in redact(text), text
    # Ordinary prose is untouched.
    assert redact("the token count is high") == "the token count is high"
    assert redact("passwords are hashed") == "passwords are hashed"
    assert redact("") == ""


def test_redact_fuzz_embedded_secrets():
    rng = random.Random(8080)
    filler = ["run", "pace", "goal", "note", "the", "agent", "said"]
    for _ in range(200):
        secret = rng.choice(FAKE_SECRETS)
        text = " ".join(rng.choice(filler) for _ in range(rng.randint(0, 5)))
        text = f"{text} {secret} {rng.choice(filler)}".strip()
        assert secret not in redact(text)


def test_span_attributes_redacted_recursively():
    secret = FAKE_SECRETS[0]
    tracer = Tracer()
    span = tracer.span(
        "tool.search", goal=f"key {secret}",
        nested={"auth": {"value": secret}, "items": [secret, ("Bearer " + "m" * 16,)]},
        count=3, ratio=0.5, flag=True, nothing=None)
    assert secret not in repr(span.attributes)
    assert "m" * 16 not in repr(span.attributes)
    assert span.attributes["count"] == 3
    assert span.attributes["flag"] is True
    assert span.attributes["nothing"] is None


def test_audit_event_redacts_every_field():
    secret = FAKE_SECRETS[0]
    tracer = Tracer()
    event = tracer.audit_event(f"agent {secret}", f"call {secret}",
                               f"res {secret}", f"ok {secret}",
                               trace_id=secret)
    assert secret not in repr(event)
    assert tracer.verify_audit_chain()


def test_audit_chain_fuzz_and_tamper_detection():
    rng = random.Random(20261228)
    for _ in range(30):
        tracer = Tracer()
        for i in range(rng.randint(0, 12)):
            tracer.audit_event(rng.choice(["agent", "user", "system"]),
                               rng.choice(["tool.call", "memory.write"]),
                               f"resource-{i}", rng.choice(["ok", "denied"]),
                               trace_id=f"t{i}")
        assert tracer.verify_audit_chain()
        if tracer.audit:
            victim = rng.randrange(len(tracer.audit))
            field = rng.choice(["actor", "action", "resource", "result",
                                "trace_id", "prev", "hash"])
            tracer.audit[victim][field] = "tampered"
            assert not tracer.verify_audit_chain()
    # Malformed entries fail verification instead of raising.
    tracer = Tracer()
    tracer.audit_event("a", "b", "c", "ok")
    tracer.audit.append({"actor": "x"})                 # missing keys
    assert not tracer.verify_audit_chain()
    tracer.audit[-1] = "not-a-dict"
    assert not tracer.verify_audit_chain()


def test_span_finish_idempotent_and_summary():
    tracer = Tracer()
    span = tracer.span("tool.calculator")
    assert span.duration_ms is None
    tracer.finish(span)
    end, status = span.end, span.status
    tracer.finish(span, status="error")                # second finish: no-op
    assert span.end == end and span.status == status
    assert span.duration_ms is not None and span.duration_ms >= 0
    tracer.span("model.call")
    bad = tracer.span("tool.broken")
    tracer.finish(bad, status="error")
    summary = tracer.summary()
    assert summary["spans"] == 3 and summary["tool_calls"] == 2
    assert summary["errors"] == 1 and summary["audit_events"] == 0
    assert summary["audit_chain_valid"] is True
    # Clock skew / hand-built spans never report negative durations.
    skewed = Span("x", "t", start=100.0, end=50.0)
    assert skewed.duration_ms == 0.0
    # Non-string names are coerced, not a summary() crash later.
    tracer.span(123)
    assert tracer.summary()["spans"] == 4


# -- tool_firewall ---------------------------------------------------------------

def test_firewall_config_validation():
    with raises(ValueError):
        ToolFirewall([ToolPolicy("s")], max_risk="bogus")
    with raises(ValueError):
        ToolPolicy("s", risk="bogus")
    with raises(ValueError):
        ToolPolicy("")
    with raises(ValueError):
        ToolPolicy("s", max_calls=-1)
    with raises(ValueError):
        ToolPolicy("s", max_arg_chars=-1)
    with raises(ValueError):
        ToolFirewall([ToolPolicy("s")], total_budget=-1)
    # Duplicate names: last-wins could silently downgrade a destructive
    # policy to read -- refuse the ambiguous config instead.
    with raises(ValueError):
        ToolFirewall([ToolPolicy("s", "destructive"), ToolPolicy("s", "read")])
    # Zero budgets are legitimate (tool / workflow disabled), not errors.
    assert not ToolFirewall([ToolPolicy("s", max_calls=0)]).check("s").allowed
    assert not ToolFirewall([ToolPolicy("s")], total_budget=0).check("s").allowed


def test_firewall_fails_closed_on_bad_arguments():
    firewall = ToolFirewall([ToolPolicy("search", allowed_arg_keys={"q"})])
    for bad_args in [["q"], "q=x", 42, {"evil": 1}]:
        decision = firewall.check("search", bad_args)
        assert not decision.allowed
    assert firewall.total == 0                          # denials consume nothing
    assert firewall.check("search", {"q": "x"}).allowed
    # Argument-size cap counts keys as well as values.
    small = ToolFirewall([ToolPolicy("search", max_arg_chars=10)])
    assert not small.check("search", {"k" * 100: "v"}).allowed
    assert not small.check("search", {"q": {"nested": "x" * 100}}).allowed
    assert small.check("search", {"q": "short"}).allowed


def test_firewall_approval_must_be_exactly_true():
    firewall = ToolFirewall(
        [ToolPolicy("send", "external", requires_approval=True)],
        max_risk="external")
    for not_approval in [False, None, "yes", "true", 1, [True]]:
        decision = firewall.check("send", {}, approved=not_approval)
        assert not decision.allowed and decision.requires_approval
    assert firewall.total == 0
    assert firewall.check("send", {}, approved=True).allowed


def test_firewall_fuzz_invariants():
    rng = random.Random(60606)
    risks = list(RISK_ORDER)
    for _ in range(60):
        names = [f"tool{i}" for i in range(rng.randint(1, 5))]
        policies = [ToolPolicy(
            name, risk=rng.choice(risks),
            max_calls=rng.randint(0, 4),
            requires_approval=rng.random() < 0.4,
            allowed_arg_keys=rng.choice([None, {"q"}, {"q", "n"}]),
            max_arg_chars=rng.choice([0, 5, 50, 4000]),
        ) for name in names]
        max_risk = rng.choice(risks)
        budget = rng.randint(0, 12)
        firewall = ToolFirewall(policies, max_risk=max_risk,
                                total_budget=budget)
        by_name = {p.name: p for p in policies}
        allowed = 0
        for _ in range(60):
            tool = rng.choice(names + ["unknown", ""])
            args = rng.choice([None, {}, {"q": "x"}, {"q": "x" * 60},
                               {"evil": 1}, {"q": 1, "n": 2}])
            approved = rng.choice([True, False])
            before_total, before_calls = firewall.total, dict(firewall.calls)
            decision = firewall.check(tool, args, approved=approved)
            if decision.allowed:
                allowed += 1
                policy = by_name[tool]                  # allowlisted
                assert RISK_ORDER[policy.risk] <= RISK_ORDER[max_risk]
                if policy.requires_approval:
                    assert approved is True
                assert firewall.total == before_total + 1
                assert firewall.calls[tool] == before_calls.get(tool, 0) + 1
            else:
                # A denial -- for any reason -- consumes no budget.
                assert firewall.total == before_total
                assert firewall.calls == before_calls
            assert firewall.total <= budget
            for name, count in firewall.calls.items():
                assert count <= by_name[name].max_calls
        assert firewall.total == allowed == sum(firewall.calls.values())
        assert len(firewall.log) == 60
        assert sum(1 for e in firewall.log if e["allowed"]) == allowed
