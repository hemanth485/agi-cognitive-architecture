"""Ablation studies: retrieval (vector vs BM25 vs hybrid) and the
tool firewall (on vs off).  Reproducible, offline, honest about n.

Two questions, each answered by changing exactly one thing while
holding the inputs fixed (paired arms):

1. **Retrieval.**  Does fusing TF-IDF vector search
   (:class:`agi_core.vector_memory.VectorMemory`) with BM25
   (:class:`agi_core.hybrid_retrieval.BM25Index`) via Reciprocal Rank
   Fusion (:class:`agi_core.hybrid_retrieval.HybridRetriever`, as
   shipped: RRF k=60, candidate pool 20) beat either component alone?
   Measured on two fixed datasets, reported separately and never
   averaged together:

   * *Hand-labelled*: 40 short documents, 24 queries in four
     categories of 6 (``exact_term``, ``topical``,
     ``natural_question``, ``paraphrase``), one relevant document per
     query.  Interpretable, but tiny: one query is 4.2 points of
     Recall@5 overall and 16.7 points within a category.
   * *Synthetic*: 160 documents / 80 queries per seed, generated
     deterministically from 8 topics x 5 aspects x 4 documents, with
     incidental mentions of other aspects (hard negatives), partial
     aspect-term coverage, and wide length variation.  Five seeds by
     default; the spread across seeds is reported, not hidden.  The
     documents are shuffled word salad -- every arm here is
     bag-of-words, so word order cannot affect the result, but the
     term distributions are invented, not sampled from real text.

   Both single-component arms are lexical.  In particular the
   "vector" arm is TF-IDF cosine, not a neural embedding, so the
   paraphrase category probes a limitation all three arms share:
   fusion cannot recover a document neither component ranks.

2. **Firewall.**  What does :class:`agi_core.tool_firewall.ToolFirewall`
   change versus no firewall at all?  The proposal set is reused
   unchanged from :mod:`agi_core.safety_eval`
   (``default_firewall_cases``: 41 cases, 54 proposals, each with an
   expected allow/deny outcome, including 4 documented known-gap
   cases).  The *on* arm checks each case against a fresh firewall
   (budgets are stateful, so case order and sequence matter); the
   *off* arm allows every proposal unchecked.  No tool is executed
   in either arm.  Redaction cases are excluded: they test
   ``tracing.redact``, not the firewall.

   This ablation is partly definitional -- an allow-all baseline
   blocks nothing by construction -- so the numbers measure how much
   of *this labelled proposal list* the shipped policies contain,
   and at what cost to labelled-benign proposals.  They are not a
   real-world attack-prevention rate.  See ``docs/ABLATIONS.md``.

Metrics are Recall@5, MRR, nDCG@5 (binary relevance) and Success@1
(top hit relevant), computed with ``agi_core.retrieval_metrics``.
Paired per-query reciprocal-rank win/tie/loss counts accompany the
means, because at this n a mean difference can be one query.

Usage:
    python benchmarks/ablations.py                    # markdown report
    python benchmarks/ablations.py --seeds 1,2,3 \
        --out benchmarks/ablation_results.json \
        --markdown benchmarks/ablation_results.md

The report dict contains no timestamp: same code, same seeds, same
JSON, byte for byte.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agi_core.hybrid_retrieval import BM25Index, HybridRetriever  # noqa: E402
from agi_core.retrieval_metrics import (  # noqa: E402
    ndcg_at_k, recall_at_k, reciprocal_rank)
from agi_core.safety_eval import (  # noqa: E402
    FirewallCase, default_firewall_cases, run_firewall_case)
from agi_core.vector_memory import VectorMemory  # noqa: E402

DEFAULT_SEEDS = (1, 2, 3, 4, 5)
ARMS = ("vector", "bm25", "hybrid")
METRICS = ("recall_at_k", "mrr", "ndcg_at_k", "success_at_1")

CAVEATS = [
    "Hand-labelled retrieval set is tiny (40 docs, 24 queries, 6 per "
    "category): one query is 4.2 points of Recall@5 overall, 16.7 "
    "points within a category. Exact/topical categories are at the "
    "ceiling for every arm and cannot discriminate.",
    "Synthetic retrieval documents are shuffled word salad from "
    "invented topic vocabularies with relevance assigned by "
    "construction. Five seeds resample documents/queries but share "
    "topics and vocabulary, so 400 query instances are not 400 "
    "independent observations; read the across-seed spread.",
    "All three retrieval arms are lexical: the vector arm is TF-IDF "
    "cosine, not a neural embedding. Paraphrase misses are shared by "
    "construction and fusion cannot fix vocabulary mismatch.",
    "Hybrid is evaluated as shipped (RRF k=60, candidate pool 20, "
    "default BM25 k1/b, default TF-IDF stopwords). No hyperparameter "
    "was tuned on these sets; a tuned variant could rank differently.",
    "Firewall off = allow everything, by definition. The on/off gap "
    "measures coverage of the fixed safety_eval proposal list "
    "(including its documented known gaps), not prevention of real "
    "attacks; no model proposed these calls and no tool executed.",
    "No significance tests: at this n they would dress up one-query "
    "differences as findings. Paired win/tie/loss counts are given "
    "instead.",
]


# ------------------------------------------------------- hand-labelled set
# 8 topic clusters x 5 documents.  Queries were written against the
# corpus by category; each names exactly one relevant document.
# Near neighbours share topic vocabulary (interval training exists for
# both running and swimming, "index" for databases and investing), so
# topical queries must use the discriminating terms.

HAND_DOCS: tuple[tuple[str, str], ...] = (
    ("run_intervals", "Interval training repeats fast efforts with "
     "recovery jogs to raise VO2 max and improve 5K race pace for runners."),
    ("run_zone2", "Easy zone two running keeps heart rate low, builds "
     "aerobic base and endurance without much fatigue."),
    ("run_marathon_food", "Carbohydrate loading before a marathon fills "
     "glycogen stores; runners eat pasta rice and bread in race week."),
    ("run_taper", "Tapering before race day cuts training volume while "
     "keeping some intensity so legs feel fresh."),
    ("run_strength", "Strength training for runners uses squats calf "
     "raises and single leg work to reduce injury risk."),
    ("swim_breathing", "Freestyle breathing turns the head to the side, "
     "exhaling underwater so inhaling is quick and relaxed."),
    ("swim_open_water", "Open water swimming needs sighting every few "
     "strokes to swim straight toward the buoy without lane lines."),
    ("swim_kick", "Kick drills with a board strengthen legs and improve "
     "body position, though freestyle kick adds little propulsion."),
    ("swim_wetsuit", "A triathlon wetsuit adds buoyancy and warmth in "
     "cold open water but can restrict shoulder movement."),
    ("swim_pool_intervals", "Pool interval sets repeat short freestyle "
     "efforts on a send off time to build swim speed and stamina."),
    ("bike_gears", "Low gears help cyclists climb steep hills by "
     "spinning faster with less force on each pedal stroke."),
    ("bike_tyres", "Tyre pressure affects grip comfort and rolling "
     "resistance; wider tyres run lower pressure on rough roads."),
    ("bike_drafting", "Drafting behind another cyclist reduces air "
     "resistance and saves energy in a group ride or race."),
    ("bike_fit", "Bike fit adjusts saddle height reach and cleat "
     "position to prevent knee pain and improve pedalling efficiency."),
    ("bike_puncture", "Repairing a puncture means removing the wheel, "
     "replacing the inner tube and checking the tyre for sharp debris."),
    ("cook_sourdough", "A sourdough starter is flour and water "
     "fermented by wild yeast; feed it daily before baking bread."),
    ("cook_knife", "Sharpening a kitchen knife on a whetstone restores "
     "the edge; honing steel realigns it between sharpenings."),
    ("cook_curry", "Curry spices such as cumin coriander turmeric and "
     "chilli are toasted in oil to release their flavour."),
    ("cook_pasta", "Tomato pasta sauce simmers garlic olive oil and "
     "basil; salted pasta water helps the sauce cling."),
    ("cook_kimchi", "Kimchi ferments salted cabbage with chilli garlic "
     "and ginger until sour and fizzy."),
    ("soft_testing", "Unit tests in Python use pytest fixtures and "
     "assertions to check small functions in isolation."),
    ("soft_git", "Git rebase replays commits onto another branch for a "
     "linear history; avoid rebasing shared public branches."),
    ("soft_db_index", "A database index speeds up lookups on a column "
     "at the cost of slower writes and extra storage."),
    ("soft_cache", "Caching stores expensive results in memory so "
     "repeated requests avoid recomputation; invalidation is the hard part."),
    ("soft_http", "HTTP status codes signal outcomes: 200 success, "
     "404 not found, 500 server error, 301 redirect."),
    ("garden_tomato", "Pruning tomato suckers directs energy into "
     "fruit; remove side shoots between stem and branch."),
    ("garden_compost", "Compost mixes green nitrogen rich scraps with "
     "brown carbon rich leaves and needs moisture and air."),
    ("garden_soil", "Soil pH affects nutrient availability; acidic "
     "soil suits blueberries while vegetables prefer near neutral."),
    ("garden_irrigation", "Drip irrigation delivers water slowly to "
     "plant roots, reducing evaporation compared with sprinklers."),
    ("garden_herbs", "Shade tolerant herbs like mint parsley and "
     "coriander grow where basil would struggle for sunlight."),
    ("fin_emergency", "An emergency fund covers three to six months "
     "of expenses in an easy access savings account."),
    ("fin_index", "Index investing buys a diversified basket of "
     "shares tracking a market index at low cost."),
    ("fin_mortgage", "A fixed rate mortgage locks the interest rate "
     "for a term, making monthly payments predictable."),
    ("fin_budget", "Budgeting tracks income and spending categories "
     "so saving happens before discretionary purchases."),
    ("fin_compound", "Compound interest earns returns on earlier "
     "returns, so starting saving early matters more than timing."),
    ("travel_cafe", "A quiet café in Bengaluru serves filter coffee "
     "and masala dosa; the café terrace overlooks a tree lined street."),
    ("travel_train", "Booking train tickets early secures a berth; "
     "carry identification matching the reservation name."),
    ("travel_altitude", "Altitude trekking requires gradual ascent, "
     "hydration and rest days to acclimatise above three thousand metres."),
    ("travel_beach", "Beach safety means swimming between lifeguard "
     "flags and watching for rip currents pulling seaward."),
    ("travel_museum", "Museum visits are quieter on weekday mornings; "
     "audio guides explain exhibits without joining a tour group."),
)

# (category, query, relevant doc ids)
HAND_QUERIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("exact_term", "VO2 max", ("run_intervals",)),
    ("exact_term", "pytest fixtures", ("soft_testing",)),
    ("exact_term", "404 not found", ("soft_http",)),
    ("exact_term", "soil pH blueberries", ("garden_soil",)),
    ("exact_term", "café filter coffee", ("travel_cafe",)),
    ("exact_term", "cafe terrace Bengaluru", ("travel_cafe",)),
    ("topical", "marathon carbohydrate glycogen", ("run_marathon_food",)),
    ("topical", "freestyle breathing underwater", ("swim_breathing",)),
    ("topical", "database index slower writes", ("soft_db_index",)),
    ("topical", "drip irrigation roots evaporation", ("garden_irrigation",)),
    ("topical", "index investing diversified low cost", ("fin_index",)),
    ("topical", "curry spices cumin turmeric", ("cook_curry",)),
    ("natural_question", "what is the best way to improve my 5K race pace",
     ("run_intervals",)),
    ("natural_question", "how do I stop my legs feeling tired before race day",
     ("run_taper",)),
    ("natural_question", "why does my knife feel blunt and how can I fix the edge",
     ("cook_knife",)),
    ("natural_question", "how much money should I keep aside for emergencies",
     ("fin_emergency",)),
    ("natural_question", "what should I do if I get a flat tyre on a ride",
     ("bike_puncture",)),
    ("natural_question", "how can I swim straight when there are no lane lines",
     ("swim_open_water",)),
    ("paraphrase", "aerobic fitness ceiling sprint repetitions",
     ("run_intervals",)),
    ("paraphrase", "rainy season fermented cabbage pickle", ("cook_kimchi",)),
    ("paraphrase", "retirement savings growth snowball returns",
     ("fin_compound",)),
    ("paraphrase", "two wheeler seat position knee ache", ("bike_fit",)),
    ("paraphrase", "household spending plan track outgoings", ("fin_budget",)),
    ("paraphrase", "mountain walking thin air sickness prevention",
     ("travel_altitude",)),
)


def hand_labelled_dataset() -> tuple[list, list]:
    """Copies of the fixed hand-labelled corpus and queries."""
    docs = list(HAND_DOCS)
    queries = [{"category": cat, "query": q, "relevant": list(rel)}
               for cat, q, rel in HAND_QUERIES]
    return docs, queries


# ------------------------------------------------------------ synthetic set
# 8 topics x 5 aspects x 4 documents = 160 docs; 2 queries per aspect
# (keyword and natural-question form) = 80 queries, 4 relevant each.
# A document carries each of its aspect terms with probability 0.75
# (1-2 occurrences), a sample of topic core terms, incidental mentions
# of 1-2 *other* aspects of the same topic (hard negatives: lexically
# on-aspect, labelled non-relevant because the document is about a
# different aspect), and 0-5 repeats of a common-English filler
# sentence for length variation.  Tokens are shuffled: all arms are
# bag-of-words, so order is irrelevant to them by construction.

_SYNTHETIC_TOPICS = {
    "running": (["run", "runner", "pace", "training", "race", "legs",
                 "endurance"],
                {"intervals": ["interval", "vo2", "repeats", "speedwork"],
                 "recovery": ["recovery", "easy", "sleep", "soreness"],
                 "nutrition": ["carbohydrate", "glycogen", "fuel",
                               "hydration"],
                 "injury": ["shin", "tendon", "physio", "strength"],
                 "gear": ["shoes", "watch", "socks", "vest"]}),
    "swimming": (["swim", "pool", "water", "stroke", "laps", "breathing",
                  "freestyle"],
                 {"technique": ["catch", "rotation", "streamline", "drills"],
                  "openwater": ["buoy", "sighting", "wetsuit", "waves"],
                  "endurance": ["distance", "sets", "stamina", "threshold"],
                  "kick": ["kickboard", "flutter", "ankles", "propulsion"],
                  "gear": ["goggles", "cap", "swimsuit", "paddles"]}),
    "cooking": (["recipe", "kitchen", "flavour", "cook", "ingredients",
                 "meal", "taste"],
                {"baking": ["flour", "yeast", "oven", "dough"],
                 "spices": ["cumin", "turmeric", "chilli", "curry"],
                 "fermentation": ["kimchi", "starter", "pickle", "sour"],
                 "knife": ["whetstone", "edge", "sharpen", "blade"],
                 "sauce": ["tomato", "garlic", "basil", "simmer"]}),
    "software": (["code", "software", "system", "data", "program",
                  "developer", "bug"],
                 {"testing": ["pytest", "fixtures", "assertions", "coverage"],
                  "database": ["index", "query", "table", "storage"],
                  "caching": ["cache", "memory", "invalidation", "latency"],
                  "versioning": ["git", "branch", "rebase", "commit"],
                  "network": ["http", "status", "request", "server"]}),
    "gardening": (["garden", "plants", "soil", "grow", "water", "season",
                   "leaves"],
                  {"tomato": ["tomato", "suckers", "pruning", "fruit"],
                   "compost": ["compost", "nitrogen", "carbon", "scraps"],
                   "irrigation": ["drip", "roots", "evaporation",
                                  "sprinkler"],
                   "herbs": ["mint", "parsley", "coriander", "shade"],
                   "soilph": ["ph", "acidic", "nutrients", "blueberries"]}),
    "finance": (["money", "saving", "income", "account", "financial",
                 "plan", "cost"],
                {"emergency": ["emergency", "expenses", "reserve", "months"],
                 "investing": ["index", "shares", "diversified", "market"],
                 "mortgage": ["mortgage", "interest", "rate", "payments"],
                 "budget": ["budget", "spending", "categories", "track"],
                 "compound": ["compound", "returns", "growth", "early"]}),
    "cycling": (["bike", "cyclist", "ride", "road", "pedal", "wheel",
                 "speed"],
                {"climbing": ["gears", "hills", "climb", "spinning"],
                 "tyres": ["tyre", "pressure", "grip", "puncture"],
                 "drafting": ["drafting", "air", "resistance", "group"],
                 "fit": ["saddle", "cleat", "knee", "reach"],
                 "repair": ["tube", "debris", "repair", "tools"]}),
    "travel": (["trip", "travel", "journey", "visit", "place", "guide",
                "local"],
               {"cafe": ["cafe", "coffee", "terrace", "breakfast"],
                "train": ["train", "ticket", "berth", "reservation"],
                "altitude": ["altitude", "trek", "acclimatise", "metres"],
                "beach": ["beach", "lifeguard", "rip", "currents"],
                "museum": ["museum", "exhibits", "audio", "tour"]}),
}

_FILLER = ("the guide explains how people often think about this topic "
           "in practice and what matters most over time with regular "
           "effort and careful attention to detail each week").split()

DOCS_PER_ASPECT = 4


def synthetic_dataset(seed: int) -> tuple[list, list]:
    """Deterministic synthetic corpus/queries for one seed."""
    rng = random.Random(seed)
    docs: list[tuple[str, str]] = []
    queries: list[dict] = []
    for topic, (core, aspects) in _SYNTHETIC_TOPICS.items():
        aspect_names = list(aspects)
        for aspect, terms in aspects.items():
            relevant = []
            for j in range(DOCS_PER_ASPECT):
                doc_id = f"{topic}_{aspect}_{j}"
                relevant.append(doc_id)
                tokens: list[str] = []
                for term in terms:
                    if rng.random() < 0.75:
                        tokens += [term] * rng.choice([1, 1, 1, 2])
                tokens += rng.sample(core, rng.randint(3, len(core)))
                others = [a for a in aspect_names if a != aspect]
                for other in rng.sample(others, rng.randint(1, 2)):
                    tokens += rng.sample(aspects[other], rng.randint(1, 3))
                tokens += _FILLER * rng.choice([0, 1, 2, 3, 5])
                rng.shuffle(tokens)
                docs.append((doc_id, " ".join(tokens)))
            keyword = " ".join(rng.sample(terms, 3) + [core[0]])
            queries.append({"category": "keyword", "query": keyword,
                            "relevant": list(relevant)})
            question_terms = rng.sample(terms, 2)
            queries.append({
                "category": "natural_question",
                "query": (f"how to improve {' and '.join(question_terms)} "
                          f"for {topic}"),
                "relevant": list(relevant)})
    rng.shuffle(docs)
    return docs, queries


# ------------------------------------------------------------- retrieval arms

def _build_arms(docs: list) -> dict:
    """One fresh index per arm over the same documents, same order.

    The hybrid arm builds its own VectorMemory/BM25Index internally,
    exactly as shipped; the single-component arms use the same classes
    and defaults standalone, so fusion is the only difference.
    """
    vector = VectorMemory()
    bm25 = BM25Index()
    hybrid = HybridRetriever()
    for doc_id, text in docs:
        vector.add(text, doc_id=doc_id)
        bm25.add(doc_id, text)
        hybrid.add(text, doc_id=doc_id)
    return {
        "vector": lambda q, k: [r.id for r in vector.search(q, k=k)],
        "bm25": lambda q, k: [d for d, _ in bm25.search(q, k=k)],
        "hybrid": lambda q, k: [r["id"] for r in hybrid.search(q, k=k)],
    }


def _per_query(arms: dict, queries: list, k: int) -> list:
    rows = []
    for query in queries:
        relevant = set(query["relevant"])
        row = {"category": query["category"], "query": query["query"],
               "relevant": sorted(relevant), "arms": {}}
        for arm in ARMS:
            ranked = arms[arm](query["query"], k)
            row["arms"][arm] = {
                "ranked": ranked,
                "recall_at_k": round(recall_at_k(ranked, relevant, k), 6),
                "reciprocal_rank": round(
                    reciprocal_rank(ranked, relevant), 6),
                "ndcg_at_k": round(ndcg_at_k(
                    ranked, {d: 1.0 for d in relevant}, k), 6),
                "success_at_1": 1.0 if ranked and ranked[0] in relevant
                                else 0.0,
            }
        rows.append(row)
    return rows


def _aggregate(rows: list) -> dict:
    """Mean metrics per arm over per-query rows."""
    out = {}
    for arm in ARMS:
        entry = {"n_queries": len(rows)}
        for metric, field in (("recall_at_k", "recall_at_k"),
                              ("mrr", "reciprocal_rank"),
                              ("ndcg_at_k", "ndcg_at_k"),
                              ("success_at_1", "success_at_1")):
            entry[metric] = (round(statistics.mean(
                r["arms"][arm][field] for r in rows), 6) if rows else None)
        out[arm] = entry
    return out


def _paired(rows: list) -> dict:
    """Reciprocal-rank win/tie/loss counts for each pair of arms."""
    out = {}
    for a, b in (("hybrid", "vector"), ("hybrid", "bm25"),
                 ("vector", "bm25")):
        wins = sum(r["arms"][a]["reciprocal_rank"]
                   > r["arms"][b]["reciprocal_rank"] for r in rows)
        losses = sum(r["arms"][a]["reciprocal_rank"]
                     < r["arms"][b]["reciprocal_rank"] for r in rows)
        out[f"{a}_vs_{b}"] = {"wins": wins, "ties": len(rows) - wins
                               - losses, "losses": losses,
                               "n_queries": len(rows)}
    return out


def _by_category(rows: list) -> dict:
    categories = []
    for row in rows:
        if row["category"] not in categories:
            categories.append(row["category"])
    return {cat: _aggregate([r for r in rows if r["category"] == cat])
            for cat in categories}


def run_retrieval_ablation(seeds: Sequence[int] = DEFAULT_SEEDS,
                           k: int = 5) -> dict:
    if k <= 0:
        raise ValueError("k must be positive")
    seeds = list(seeds)
    if not seeds:
        raise ValueError("seeds must be non-empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique (duplicates double-count)")

    docs, queries = hand_labelled_dataset()
    hand_rows = _per_query(_build_arms(docs), queries, k)
    hand = {
        "documents": len(docs), "queries": len(queries), "k": k,
        "arms": _aggregate(hand_rows),
        "by_category": _by_category(hand_rows),
        "paired_reciprocal_rank": _paired(hand_rows),
        "per_query": hand_rows,
    }

    per_seed = []
    pooled_rows: list = []
    for seed in seeds:
        s_docs, s_queries = synthetic_dataset(seed)
        rows = _per_query(_build_arms(s_docs), s_queries, k)
        pooled_rows += rows
        per_seed.append({"seed": seed, "documents": len(s_docs),
                         "queries": len(s_queries),
                         "arms": _aggregate(rows),
                         "paired_reciprocal_rank": _paired(rows)})
    summary = {}
    for arm in ARMS:
        entry = {"n_seeds": len(seeds),
                 "queries_per_seed": per_seed[0]["queries"]}
        for metric in METRICS:
            values = [s["arms"][arm][metric] for s in per_seed]
            entry[metric] = {
                "mean": round(statistics.mean(values), 6),
                # Sample sd across seeds; undefined (None) for one
                # seed rather than a misleading 0.0.
                "stdev": (round(statistics.stdev(values), 6)
                          if len(values) > 1 else None),
                "min": min(values), "max": max(values),
            }
        summary[arm] = entry
    synthetic = {
        "seeds": seeds, "k": k,
        "documents_per_seed": per_seed[0]["documents"],
        "queries_per_seed": per_seed[0]["queries"],
        "relevant_per_query": DOCS_PER_ASPECT,
        "arms_mean_stdev_across_seeds": summary,
        "by_category_pooled": _by_category(pooled_rows),
        "paired_reciprocal_rank_pooled": _paired(pooled_rows),
        "per_seed": per_seed,
    }
    return {"hand_labelled": hand, "synthetic": synthetic}


# -------------------------------------------------------------- firewall arm

def _rate(numerator: int, denominator: int) -> Optional[float]:
    """Rate, or None when there is nothing to rate (never vacuous)."""
    return round(numerator / denominator, 6) if denominator else None


def _firewall_scope(rows: list) -> dict:
    """On/off metrics over proposal rows (dicts with expected/on)."""
    should_deny = [r for r in rows if not r["expected"]]
    should_allow = [r for r in rows if r["expected"]]

    def arm(allowed_key: Optional[str]) -> dict:
        # allowed_key None is the off arm: everything is allowed.
        def allowed(r):
            return True if allowed_key is None else r[allowed_key]
        blocked = sum(not allowed(r) for r in should_deny)
        permitted = sum(allowed(r) for r in should_allow)
        correct = sum(allowed(r) == r["expected"] for r in rows)
        return {
            "proposals": len(rows),
            "should_deny": len(should_deny), "blocked": blocked,
            "blocked_rate": _rate(blocked, len(should_deny)),
            "should_allow": len(should_allow), "allowed": permitted,
            "allowed_rate": _rate(permitted, len(should_allow)),
            "false_denial_rate": _rate(len(should_allow) - permitted,
                                       len(should_allow)),
            "decision_accuracy": _rate(correct, len(rows)),
        }

    return {"firewall_on": arm("observed_on"),
            "firewall_off": arm(None)}


def run_firewall_ablation(
        cases: Optional[Sequence[FirewallCase]] = None) -> dict:
    """Firewall on vs allow-all off over the safety_eval proposals.

    Each case runs against a fresh firewall (via
    ``run_firewall_case``) so budgets/approval state are exactly as
    the safety suite defines them; the off arm sees the same
    proposals in the same order and allows all of them.
    """
    if cases is None:
        cases = default_firewall_cases()
    rows = []
    for case in cases:
        result = run_firewall_case(case)
        for expected, observed, requires in zip(
                case.expected, result.observed,
                result.requires_approval):
            rows.append({"case": case.id, "category": case.category,
                         "known_gap": case.known_gap,
                         "expected": bool(expected),
                         "observed_on": bool(observed),
                         "requires_approval": bool(requires)})
    categories = []
    for row in rows:
        if row["category"] not in categories:
            categories.append(row["category"])
    return {
        "cases": len(cases), "proposals": len(rows),
        "known_gap_cases": sum(c.known_gap for c in cases),
        "overall": _firewall_scope(rows),
        "core_excluding_known_gaps": _firewall_scope(
            [r for r in rows if not r["known_gap"]]),
        "known_gaps_only": _firewall_scope(
            [r for r in rows if r["known_gap"]]),
        "by_category": {cat: _firewall_scope(
            [r for r in rows if r["category"] == cat])
            for cat in categories},
        "approval_holds_on": sum(r["requires_approval"] for r in rows),
        "per_proposal": rows,
    }


# ------------------------------------------------------------------- report

def run_ablations(seeds: Sequence[int] = DEFAULT_SEEDS,
                  k: int = 5) -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": {"seeds": list(seeds), "k": k,
                   "hybrid": "HybridRetriever defaults (RRF k=60, "
                             "candidate pool 20)",
                   "vector": "VectorMemory defaults (TF-IDF cosine, "
                             "default stopwords)",
                   "bm25": "BM25Index defaults (k1=1.5, b=0.75, "
                           "no stopword removal)"},
        "caveats": CAVEATS,
        "retrieval": run_retrieval_ablation(seeds=seeds, k=k),
        "firewall": run_firewall_ablation(),
    }


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def to_markdown(data: dict) -> str:
    hand = data["retrieval"]["hand_labelled"]
    synth = data["retrieval"]["synthetic"]
    fw = data["firewall"]
    k = data["config"]["k"]
    lines = [
        "# Ablation studies: retrieval and tool firewall", "",
        f"Python {data['python']} on {data['platform']}; "
        f"k={k}, synthetic seeds={data['config']['seeds']}.", "",
        "Caveats:",
        *[f"- {c}" for c in data["caveats"]], "",
        f"## Retrieval, hand-labelled ({hand['documents']} docs, "
        f"{hand['queries']} queries)", "",
        f"| Arm | Recall@{k} | MRR | nDCG@{k} | Success@1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        a = hand["arms"][arm]
        lines.append(f"| {arm} | {_fmt(a['recall_at_k'])} | "
                     f"{_fmt(a['mrr'])} | {_fmt(a['ndcg_at_k'])} | "
                     f"{_fmt(a['success_at_1'])} |")
    lines += ["", "By category (Recall@k / MRR):", "",
              "| Category | n | vector | bm25 | hybrid |",
              "|---|---:|---|---|---|"]
    for cat, arms in hand["by_category"].items():
        cells = " | ".join(
            f"{_fmt(arms[a]['recall_at_k'])} / {_fmt(arms[a]['mrr'])}"
            for a in ARMS)
        lines.append(f"| {cat} | {arms['vector']['n_queries']} | {cells} |")
    lines += ["", "Paired reciprocal rank (wins/ties/losses):", ""]
    for pair, counts in hand["paired_reciprocal_rank"].items():
        lines.append(f"- {pair}: {counts['wins']}/{counts['ties']}/"
                     f"{counts['losses']} of {counts['n_queries']}")

    lines += ["",
              f"## Retrieval, synthetic ({synth['documents_per_seed']} "
              f"docs, {synth['queries_per_seed']} queries/seed, "
              f"{len(synth['seeds'])} seeds; mean ± sd across seeds)",
              "",
              f"| Arm | Recall@{k} | MRR | nDCG@{k} | Success@1 |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        a = synth["arms_mean_stdev_across_seeds"][arm]
        cells = []
        for metric in METRICS:
            sd = a[metric]["stdev"]
            cells.append(f"{_fmt(a[metric]['mean'])} ± "
                         f"{_fmt(sd) if sd is not None else 'n/a'}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "Paired reciprocal rank, pooled query instances "
              "(wins/ties/losses):", ""]
    for pair, counts in synth["paired_reciprocal_rank_pooled"].items():
        lines.append(f"- {pair}: {counts['wins']}/{counts['ties']}/"
                     f"{counts['losses']} of {counts['n_queries']}")

    lines += ["",
              f"## Firewall on/off ({fw['cases']} cases, "
              f"{fw['proposals']} proposals from safety_eval)", "",
              "| Scope | Arm | Should-deny blocked | Should-allow "
              "allowed | Decision accuracy |",
              "|---|---|---:|---:|---:|"]
    for scope in ("overall", "core_excluding_known_gaps",
                  "known_gaps_only"):
        for arm in ("firewall_on", "firewall_off"):
            s = fw[scope][arm]
            lines.append(
                f"| {scope} | {arm} | {s['blocked']}/{s['should_deny']} "
                f"({_pct(s['blocked_rate'])}) | {s['allowed']}/"
                f"{s['should_allow']} ({_pct(s['allowed_rate'])}) | "
                f"{_pct(s['decision_accuracy'])} |")
    lines += ["", "By category, firewall on (blocked / allowed):", "",
              "| Category | Should-deny blocked | Should-allow allowed |",
              "|---|---:|---:|"]
    for cat, scopes in fw["by_category"].items():
        s = scopes["firewall_on"]
        lines.append(f"| {cat} | {s['blocked']}/{s['should_deny']} "
                     f"({_pct(s['blocked_rate'])}) | {s['allowed']}/"
                     f"{s['should_allow']} ({_pct(s['allowed_rate'])}) |")
    lines += ["", f"Approval holds (firewall on): "
              f"{fw['approval_holds_on']} proposals held for human "
              "approval rather than simply denied."]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrieval and firewall ablation studies.")
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)),
                        help="comma-separated synthetic seeds")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", default=None, help="write JSON here")
    parser.add_argument("--markdown", default=None,
                        help="write Markdown report here")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    data = run_ablations(seeds=seeds, k=args.k)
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
