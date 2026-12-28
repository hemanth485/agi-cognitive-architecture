from agi_core.hybrid_retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion
from agi_core.retrieval_metrics import evaluate_retriever, recall_at_k, reciprocal_rank, ndcg_at_k
from agi_core.tracing import Tracer, redact

def test_bm25_exact_token():
    idx = BM25Index(); idx.add("a", "VO2 max interval training"); idx.add("b", "easy zone two running")
    assert idx.search("VO2")[0][0] == "a"

def test_rrf():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert fused[0][0] == "b"

def test_hybrid_and_metrics():
    h = HybridRetriever()
    h.add("Interval training improves VO2 max", doc_id="train")
    h.add("Carbohydrate loading for marathons", doc_id="food")
    hits = h.search("VO2 max intervals", k=2)
    assert hits and hits[0]["id"] == "train"
    m = evaluate_retriever(lambda q, k: h.search(q, k=k),
                           [{"query": "VO2 max", "relevant": ["train"]}], k=2)
    assert m["n"] == 1 and m["recall_at_k"] == 1.0 and m["mrr"] == 1.0

def test_metric_primitives():
    assert recall_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert 0 < ndcg_at_k(["b", "a"], {"a": 1.0}, 2) < 1.0

def test_tracing_audit_redaction():
    t = Tracer(); s = t.span("tool.calculator", goal="sk-1234567890abcdef")
    t.finish(s); t.audit_event("agent", "tool.call", "calculator", "ok", s.trace_id)
    assert "sk-" not in str(s.attributes)
    assert redact("Bearer abc123") == "[REDACTED]"
    assert t.verify_audit_chain() and t.summary()["tool_calls"] == 1
