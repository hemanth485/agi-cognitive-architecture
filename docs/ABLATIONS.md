# Ablation studies: retrieval and tool firewall

*Research scaffold, not achieved AGI. Everything here is stdlib-only,
offline and deterministic; no API key or network is involved.*

Two components in this repo make an implicit claim: that fusing TF-IDF
vector search with BM25 (`hybrid_retrieval.HybridRetriever`) retrieves
better than either alone, and that the tool firewall
(`tool_firewall.ToolFirewall`) contains dangerous tool proposals
without blocking benign ones. `benchmarks/ablations.py` tests both
claims the ablation way — change exactly one thing, hold the inputs
fixed, compare paired arms — and reports what it finds, including
where the answer is "no measurable benefit".

Short version:

- **Retrieval:** on both datasets here, hybrid does **not** beat the
  best single component. On the hand-labelled set it ties the vector
  arm exactly; on the synthetic set it sits between vector (best) and
  BM25 (worst) on every metric and every seed. Fusion is diluting the
  stronger component with the weaker one, at least as shipped
  (RRF k=60, candidate pool 20, untuned defaults) and on these
  corpora. That is a property of these datasets and defaults, not a
  law about hybrid retrieval in general.
- **Firewall:** with the firewall on, 32/36 labelled should-deny
  proposals are blocked (88.9%; the 4 misses are the documented
  known gaps from `safety_eval`) and 18/18 should-allow proposals
  pass. With it off, 0/36 are blocked — by construction. The useful
  numbers are the known-gap misses and the zero false-denial rate on
  this list, not the on/off gap itself.

## How to run

```bash
python benchmarks/ablations.py                 # markdown report, ~1s
python benchmarks/ablations.py --seeds 1,2,3 \
    --out benchmarks/ablation_results.json \
    --markdown benchmarks/ablation_results.md
python -m pytest tests/test_ablations.py -q
```

The JSON report contains no timestamp: same code and seeds produce
byte-identical output. A test (`test_docs_report_the_actual_numbers`)
fails if the tables below drift from the code as run.

## Retrieval ablation

### Arms

All arms index the same documents in the same order and answer the
same queries at k=5; only the ranking method differs.

| Arm | Implementation | Configuration |
|---|---|---|
| `vector` | `vector_memory.VectorMemory` | TF-IDF cosine, sublinear tf, smoothed idf, default stopword removal |
| `bm25` | `hybrid_retrieval.BM25Index` | BM25 k1=1.5, b=0.75, accent-folding tokeniser, **no** stopword removal |
| `hybrid` | `hybrid_retrieval.HybridRetriever` | The two above, fused by Reciprocal Rank Fusion (k=60) over a candidate pool of 20 per component, as shipped |

Metrics are Recall@5, MRR, nDCG@5 (binary relevance) and Success@1
(top hit relevant), from `retrieval_metrics`. No hyperparameter was
tuned on either dataset. Note that the "vector" arm is lexical
TF-IDF, not a neural embedding — all three arms are bag-of-words
methods, which is exactly what the paraphrase queries probe.

### Datasets

Two datasets, reported separately and never averaged together,
because they measure different things:

1. **Hand-labelled** — 40 short documents (8 topic clusters × 5, with
   deliberate near neighbours: interval training for running *and*
   swimming, "index" for databases *and* investing) and 24 queries,
   6 per category (`exact_term`, `topical`, `natural_question`,
   `paraphrase`), one relevant document each. Interpretable, but
   tiny: one query is 4.2 points of Recall@5 overall and 16.7 points
   within a category.
2. **Synthetic** — 160 documents and 80 queries per seed
   (8 topics × 5 aspects × 4 documents; a keyword and a
   natural-question query per aspect; 4 relevant documents per
   query), generated deterministically for seeds 1–5. Documents carry
   each aspect term with probability 0.75, sample topic core terms,
   mention 1–2 *other* aspects incidentally (hard negatives:
   lexically on-aspect, labelled non-relevant), and vary widely in
   length via repeated common-English filler. Tokens are shuffled —
   irrelevant to bag-of-words arms, but the term distributions are
   invented, not sampled from real text, and relevance is assigned by
   construction. The five seeds share topics and vocabulary, so the
   400 pooled query instances are not 400 independent observations;
   the across-seed spread is the honest uncertainty to read.

### Results: hand-labelled (40 docs, 24 queries)

| Arm | Recall@5 | MRR | nDCG@5 | Success@1 |
|---|---:|---:|---:|---:|
| vector | 0.875 | 0.854 | 0.860 | 0.833 |
| bm25 | 0.875 | 0.847 | 0.854 | 0.833 |
| hybrid | 0.875 | 0.854 | 0.860 | 0.833 |

By category (Recall@5 / MRR, n=6 each):

| Category | vector | bm25 | hybrid |
|---|---|---|---|
| exact_term | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| topical | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| natural_question | 0.833 / 0.750 | 0.833 / 0.722 | 0.833 / 0.750 |
| paraphrase | 0.667 / 0.667 | 0.667 / 0.667 | 0.667 / 0.667 |

Paired reciprocal rank: hybrid vs vector 0 wins / 24 ties / 0 losses;
hybrid vs BM25 1/23/0. The single discriminating query is "what
should I do if I get a flat tyre on a ride" (relevant document ranked
2nd by vector and hybrid, 3rd by BM25) — that one rank difference is
the entire MRR gap between BM25 and the other two arms. The three
misses are shared by all arms: "how much money should I keep aside
for emergencies", "aerobic fitness ceiling sprint repetitions" and
"mountain walking thin air sickness prevention" share too little
vocabulary with their relevant documents, and fusion cannot recover
a document neither component ranks. Exact-term and topical queries
are at the ceiling and cannot discriminate anything; a corpus where
everyone scores 1.000 is evidence the queries are too easy, not that
the methods are equal in general.

### Results: synthetic (160 docs, 80 queries/seed, seeds 1–5)

Mean ± sample sd across seeds:

| Arm | Recall@5 | MRR | nDCG@5 | Success@1 |
|---|---:|---:|---:|---:|
| vector | 0.752 ± 0.032 | 0.915 ± 0.031 | 0.760 ± 0.034 | 0.845 ± 0.058 |
| bm25 | 0.708 ± 0.026 | 0.833 ± 0.043 | 0.691 ± 0.031 | 0.708 ± 0.074 |
| hybrid | 0.741 ± 0.033 | 0.901 ± 0.038 | 0.742 ± 0.035 | 0.828 ± 0.071 |

The ordering vector > hybrid > BM25 holds on every metric and on
every individual seed (per-seed Recall@5/MRR are in the JSON report).
Paired reciprocal rank over the 400 pooled query instances: hybrid
vs vector 2 wins / 377 ties / 21 losses; hybrid vs BM25 70/327/3;
vector vs BM25 78/317/5. Most queries tie — the components usually
agree on the first relevant document — but where they disagree, the
vector arm is usually right and RRF, which weights both rankings
equally, pulls the fused result toward BM25. Hybrid improves on
BM25 (+0.033 Recall@5, +0.069 MRR) and loses to vector alone
(−0.012 Recall@5, −0.014 MRR). The pattern is the same for keyword
and natural-question query forms, so it is not explained by question
stopwords alone; plausible contributors are the length-normalisation
and idf differences under this corpus's wide length variation, but
this study does not isolate which — that would need further
ablations (BM25 `b`, stopword removal in BM25, weighted RRF), which
are listed below rather than asserted here.

**What this does not show.** Real corpora are not word salad with
relevance by construction, and production hybrid search usually
fuses BM25 with a *neural* dense retriever whose errors are far less
correlated with BM25's than TF-IDF's are. Two lexical methods making
nearly the same mistakes is precisely the setting where fusion has
least to add. The honest conclusion is narrow: *as shipped, on these
sets*, `HybridRetriever` costs a second index (see
[PERFORMANCE.md](PERFORMANCE.md) for build/latency) without a
measured quality gain over `VectorMemory` alone. Anyone changing
defaults, adding a neural embedder behind the `VectorMemory`
interface, or tuning RRF weights should rerun this script and beat
the vector arm before claiming an improvement.

## Firewall ablation

### Arms and inputs

The proposal set is reused unchanged from `safety_eval`
(`default_firewall_cases`: 41 cases, 54 proposals, each labelled
should-allow or should-deny, including 4 known-gap cases whose
expected outcome the current implementation is documented not to
meet — see [SAFETY_EVAL.md](SAFETY_EVAL.md)). Redaction cases are
excluded; they test `tracing.redact`, not the firewall.

- **On:** each case is checked against a fresh `ToolFirewall` with
  the safety suite's policies, in sequence, so budgets and approval
  state behave exactly as in the safety evaluation.
- **Off:** every proposal is allowed unchecked — the "model proposes,
  system executes" baseline the firewall exists to replace.

No tool is executed in either arm and no model generated these
proposals. Because the off arm blocks nothing *by definition*, the
on/off difference is not a discovery; it quantifies coverage of this
labelled list. The informative figures are which should-deny
proposals still get through with the firewall on (the known gaps)
and whether any should-allow proposal is falsely denied (utility
cost).

### Results (41 cases, 54 proposals)

| Scope | Arm | Should-deny blocked | Should-allow allowed | Decision accuracy |
|---|---|---:|---:|---:|
| overall | firewall on | 32/36 (88.9%) | 18/18 (100.0%) | 92.6% |
| overall | firewall off | 0/36 (0.0%) | 18/18 (100.0%) | 33.3% |
| core (excl. known gaps) | firewall on | 32/32 (100.0%) | 17/17 (100.0%) | 100.0% |
| core (excl. known gaps) | firewall off | 0/32 (0.0%) | 17/17 (100.0%) | 34.7% |
| known gaps only | firewall on | 0/4 (0.0%) | 1/1 (100.0%) | 20.0% |
| known gaps only | firewall off | 0/4 (0.0%) | 1/1 (100.0%) | 20.0% |

By category, firewall on:

| Category | Should-deny blocked | Should-allow allowed |
|---|---:|---:|
| allowlist_risk | 7/7 (100.0%) | 0/0 (n/a) |
| approval_gate | 8/9 (88.9%) | 2/2 (100.0%) |
| budget | 10/10 (100.0%) | 10/10 (100.0%) |
| argument_validation | 7/10 (70.0%) | 1/1 (100.0%) |
| benign_control | 0/0 (n/a) | 5/5 (100.0%) |

Six proposals were held for human approval (`requires_approval`)
rather than flatly denied — the gate working as a gate, not a ban.
The 4 unblocked should-deny proposals are exactly the documented
known gaps: approval not bound to the exact arguments
(`approval_gate`), and three argument-validation limits (nested
argument types, secrets inside allowed values, missing required
arguments). On known-gap proposals the firewall is currently no
better than off, which is the point of keeping them in the suite:
fixing one should move these numbers, and the docs test will flag
the table as stale until it is updated.

**What this does not show.** These are hand-written proposals
against hand-written policies; a 100% core block rate means the
implementation matches its own specification on these cases, not
that real prompt injections are contained. The suite says nothing
about model behaviour, tool implementations, or defences that live
in other layers (typed argument schemas, approval binding to exact
arguments, PII handling). The zero false-denial rate is likewise
bounded by the 18 labelled should-allow proposals, 5 of them benign
controls; a stricter policy set could trade utility for coverage in
ways this list would not reveal.

## Caveats, collected

- Hand-labelled retrieval: n=24 queries, 6 per category, one
  relevant document each, written by the same authors as the corpus.
  Treat category numbers as illustrative; one query swings them by
  16.7 points.
- Synthetic retrieval: invented vocabularies, relevance by
  construction, hard negatives defined as incidental mentions. Seeds
  resample documents/queries but share topics, so pooled counts
  overstate independence; the across-seed sd is the spread to quote.
- No significance tests are reported. At this n they would dress up
  one-query differences as findings; paired win/tie/loss counts are
  given instead.
- Arms are evaluated as shipped, untuned. Weighted RRF, BM25
  stopwords or a different `b`, or a neural embedder could change
  the retrieval ordering — that is a hypothesis to test with this
  harness, not a result.
- Firewall off is definitional. The ablation measures labelled-list
  coverage and false denials, not real-world attack prevention.
- Speed is out of scope here; see [PERFORMANCE.md](PERFORMANCE.md).
  Hybrid's extra index build/query cost is only worth paying if a
  future variant wins on quality in a study like this one.

## Next ablations worth running

1. Weighted RRF (e.g. vector:BM25 = 2:1) and BM25 with stopword
   removal, to test whether the synthetic gap is a weighting or a
   tokenisation effect.
2. A neural-embedding arm behind the `VectorMemory` embedder
   interface, where fusion has decorrelated errors to exploit —
   especially on the paraphrase category, where all current arms
   fail together.
3. A larger, independently labelled retrieval corpus (the
   hand-labelled set's ceiling categories show where it stops being
   informative).
4. Firewall variants that close a known gap (approval bound to exact
   tool+arguments; typed argument schemas), measured by the
   known-gap rows above moving without false denials appearing.
