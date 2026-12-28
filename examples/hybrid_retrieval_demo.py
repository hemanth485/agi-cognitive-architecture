from agi_core.hybrid_retrieval import HybridRetriever
from agi_core.retrieval_metrics import evaluate_retriever

h = HybridRetriever()
h.add("Interval training improves VO2 max and sustainable pace", doc_id="train")
h.add("Zone 2 easy running builds aerobic base", doc_id="zone2")
h.add("Carbohydrate loading tops up glycogen before a marathon", doc_id="food")
h.add("Working memory, episodic memory and a planner form the architecture", doc_id="arch")
for q in ["VO2 max intervals", "aerobic base easy runs", "glycogen marathon"]:
    print(q, "->", [(x["id"], round(x["score"], 4)) for x in h.search(q, k=2)])
print(evaluate_retriever(lambda q, k: h.search(q, k=k), [
    {"query": "VO2 max", "relevant": ["train"]},
    {"query": "glycogen", "relevant": ["food"]},
    {"query": "planner memory", "relevant": ["arch"]}], k=2))
