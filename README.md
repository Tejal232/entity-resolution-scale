# Entity Resolution at Production Scale

## Title and one-line pitch

**Entity Resolution at Production Scale** — a blocking-to-matching-to-clustering deduplication pipeline for CRM and catalogue merges that cuts quadratic comparisons with LSH/canopy blocking, learns pairwise matches from ~500 actively selected labels, and keeps itself honest in unlabelled production with drift and cascade monitoring.

## Problem statement, target user, business impact

Every CRM consolidation, catalogue merge, and post-acquisition database integration ends in the same mess: `Jon Smith / John Smyth / J. Smith (Acme Inc.)` are one customer, and nobody knows which rows are which. Exact matching fails on typos, formatting, and field noise; pairwise similarity over all records is O(n²), which for 10 million records is 50 trillion comparisons — infeasible at any budget.

The target user is the data/platform engineer or RevOps analyst who owns a merge project and needs (a) a defensible deduplication, (b) a human review queue small enough that someone will actually work it, and (c) a way to notice the system rotting after launch, when labels stop coming. Business impact: duplicate customers inflate marketing spend and break attribution; duplicated catalogue SKUs fragment inventory and suppress conversion; a bad merge is worse than no merge, because it silently corrupts downstream analytics at cluster scale. Getting recall and review precision right at a fixed headcount — say, 500 labelled pairs — is the commercial constraint, not a toy metric.

## Why this is L4-level

Anyone can call a fuzzy-matching library. The engineering depth here is in the system choices:

- **Blocking is a quantified recall/compression trade**, not a black box: LSH band/row parameters set an S-curve `1-(1-s^r)^b`, and the pipeline reports blocking recall and comparison reduction on every run instead of assuming they are free.
- **Clustering is an error amplifier**: transitive closure turns one false-positive edge into a merged customer with `|A|·|B|` fabricated cross-pairs. The code measures cascade size per bad edge and exposes it to review, which is the kind of failure-mode accounting senior systems work is made of.
- **Labels are the scarce resource.** Active learning with uncertainty + diversity + a stratified floor decides where 500 human judgements buy the most F1.
- **Production has no ground truth.** Drift detection runs on PSI/KS of the score distribution, candidate volume, and transitivity-violation rate — label-free signals that the matcher has silently degraded.
- Everything is locally reproducible (Docker Compose, $0), with a measured, budget-capped path to one or two AWS services.

## Datasets

All verified live at time of writing.

1. **Clean-clean benchmark suite (Zenodo record 8164151, Papadakis, CC-BY-4.0)** — https://zenodo.org/records/8164151. 620 MB, per-dataset zips (`Dn1.zip`–`Dn8.zip`) covering Abt-Buy, DBLP-ACM, DBLP-Scholar, Amazon-Google, Walmart-Amazon, iTunes-Amazon, Fodors-Zagats and newer DeepBlocker-derived variants, in Magellan/DeepMatcher-compatible CSV format. Primary benchmark source.
2. **WDC Products (EDBT 2024 benchmark)** — https://webdatacommons.org/largescaleproductcorpus/wdc-products/, direct pair files e.g. https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/80pair.zip (21.5 MB). 11,715 offers / 2,162 products; JSON-lines with `label`, `is_hard_negative`, `cluster_id`. Used for the hard-negative and cluster-level evaluation, and its documented ~4% label noise motivates our double-label protocol.
3. **DeepMatcher dataset index** — https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md for schema conventions of the Magellan-era tables.
4. **Synthetic CRM generator** (`src/entity_resolution/data.py`) — deterministic dirty-name/dirty-address corpus so CI exercises end-to-end metrics without downloading anything.

## Labeling plan

- **Calibration set (300 pairs)**: stratified over score deciles of the rule-scorer baseline; double-labelled on 100 of them to estimate annotator agreement (target Cohen's kappa ≥ 0.8; investigate label rule where it falls short — WDC's own expert audit measured ~4% noise).
- **Active-learning budget (500 pairs per merge project)**: `select_batch()` spends it on (1) maximum-uncertainty pairs near the decision boundary, (2) a diversity guard that rejects feature-space clones, and (3) a 20% uniform floor so the model keeps seeing confidently-wrong regions, not just confused ones.
- **Review queue = same budget, rerouted**: post-training, the top-500 scored pairs form the human queue; merges the reviewer rejects are fed back as hard negatives. Every metric in `docs/evaluation-plan.md` is reported *at this fixed budget* (precision@500, coverage@500), so reviewers' time is the unit of account.
- Cascade-ranked triage: when false merges are suspected, the queue orders pairs by cascade blast radius, not just score, because splitting a 200-member mega-cluster is worth more than fixing two 2-member ones.

## System architecture

```mermaid
flowchart LR
    subgraph ingest [Ingest - local Docker]
        A[(CRM / catalogue\nexports CSV JSONL)] --> B[Normalize +\nshingle fields]
    end
    subgraph blocking [Blocking]
        B --> C[MinHash LSH\nbanding b x r]
        B --> D[Canopy\ncosine blocking]
        C --> E[Union candidate\npairs + stats]
        D --> E
    end
    subgraph matching [Learned matching]
        E --> F[Feature vectors\nstring + numeric signals]
        F --> G{Logistic\nmatcher\nNumPy}
        F -.stretch.-> H[Transformer\ndeep matcher PyTorch]
        G --> I[Scored pairs]
        H -.-> I
    end
    subgraph clustering [Clustering + review]
        I --> J[Threshold +\nunion-find closure]
        J --> K[Cascade report\n+ transitivity audit]
        K --> L[Human review queue\nbudget 500 pairs]
        L -->|rejects as hard negatives| F
    end
    subgraph ops [Ops]
        M[FastAPI + worker] --> I
        K --> N[Drift monitor\nPSI KS boundary mass]
        N -->|alert| L
    end
```

Stages communicate through the typed intermediates in `schema.py` (`Record`, `ScoredPair`, `Cluster`), so each stage can be swapped (e.g., NumPy matcher → PyTorch matcher) without touching orchestration.

## Tech stack

Python 3.11, NumPy, pandas, scikit-learn (canopy TF-IDF helpers), PyTorch (optional deep matcher), FastAPI + Uvicorn, Redis (cache/queue), Docker Compose, pytest/ruff/mypy in CI. AWS only as a budgeted option: S3 Standard for run artefacts (< $0.50/month at < 10 GB retained) and SQS for the labelling queue (< $5/month ceiling, inside the 1M-request free allowance). Everything runs with `ER_ENABLE_AWS=false`; local substitutes are the compose `redis` and file-backed queues.

## Models, baselines, and rationale for each

- **Rule scorer (baseline 0)** — weighted Jaro-Winkler + shingle/token Jaccard. Zero labels, ships day one, and its score histogram is the calibration reference for the drift monitor.
- **Exact normalized match (baseline 1)** — reports how much the rest of the system earns over `lower()+trim()` equality; a humility number reviewers understand.
- **Logistic pairwise matcher (primary)** — SGD logistic regression over 8 interpretable features (`matching.py`). Chosen deliberately: class imbalance is handled by reweighting, coefficients are auditable for error analysis, it trains in seconds on CPU, and it is genuinely reproducible — the constraint list says PyTorch, not deep-everything.
- **Canopy + LSH union (blocking model)** — union beats either blocker alone (tested); canopy rescues pairs with low char-shingle overlap but high token overlap.
- **Deep matcher (stretch)** — fine-tuned DistilBERT-style pair classifier behind `deep_matcher.py`; only justified if benchmark F1 gaps to the linear model exceed ~5 points on WDC hard-negative splits, otherwise it is latency and cost for nothing.

## Evaluation metrics, error analysis, success targets

Pairwise view (matcher): precision/recall/F1 on labelled pairs within the blocked universe. Cluster view (system): induced-pair F1 against gold clusters — what the CRM ingests — plus Pairwise Accuracy (PA) over the transitive closure, and blocking recall + comparison reduction as first-class reported numbers. All headline metrics are also reported **at the 500-pair review budget** (`metrics_at_budget`), with the random-selection precision baseline printed alongside so the ranking's value is visible.

Success targets (honest, checkable): blocking recall ≥ 0.98 at ≥ 100× comparison reduction on Abt-Buy and DBLP-ACM (scaled splits); pairwise F1 ≥ 0.90 and induced cluster F1 ≥ 0.90 on WDC Products 50%-corner-case split at the 500-label budget; active learning reaching the random-labeling asymptote with ≤ 40% of the labels; drift monitor detecting an injected 20% score-distribution shift within 2 windows at < 5% false-alarm rate. Error analysis protocol in `docs/evaluation-plan.md`: FPs/FNs bucketed by feature band, per-attribute patterns (unit/size suffixes, transliteration), cascade attribution of the worst merges, and kappa-triage of label noise itself.

## Deployment design (latency, cost, scaling, monitoring)

The `/resolve` endpoint is synchronous only below 20k records (blocking is linear-ish in n; scoring is vectorized — a 462-record demo batch runs in < 1 s on a laptop). Larger merges go to the compose `worker`: shard by blocking key prefix, one shard per process, then a final merge pass runs union-find over cross-shard cluster pairs only (never cross-shard raw pairs) — this bounds the merge step while keeping closure correct. Expected latency: 1M-record catalogue ≈ 2–4 CPU-hours single-node with NumPy blocking; the design deliberately avoids GPUs on the critical path. Cost: $0 locally; with AWS, S3 artefacts (< $0.50/mo) and SQS labelling queue (< $5/mo) are the only paid surfaces, each with the named ceiling in `.env.example`. Monitoring: the drift monitor consumes every run's score histogram — PSI alert at 0.25, KS at α=0.05, candidate-volume shift at ±50%, boundary-mass rise at +15 points — plus weekly transitivity-violation sampling; an alert reopens the review queue with cascade-ranked triage, which is the loop that replaces ground truth with process.

## Risks, failure modes, mitigations

1. **Cascade merges** (one FP edge collapses two customer families) — union-find makes it cheap but silent; mitigated by per-edge cascade reporting, mega-cluster review triage, and (optionally) requiring two independent edges for merges into clusters > K.
2. **Blocking recall cliff** — LSH misses low-similarity true pairs; mitigated by canopy union, quantified recall on every run, and the S-curve parameters being config, not code.
3. **Class imbalance / confirmation bias in labels** — uncertainty-only training loops starve the model of easy-negative structure; mitigated by stratified floor and calibrated reweighting.
4. **Label noise** (WDC's own audit: ~4%) — double-label subset + kappa gate before trusting metrics.
5. **Drift with no labels** — distribution-level monitors above; never retrain on drifted data without a calibration spot-check.
6. **Scope creep to deep models** — linear model ships; transformer stays behind a measured gap criterion.

## Week-by-week plan (1-5)

- **Week 1** — Schemas, synthetic + Zenodo/WDC loaders, normalization; MinHash LSH + canopy blockers with blocking recall/compression dashboard in tests. Done: the two failing-assertion tests we ship today.
- **Week 2** — Feature engineering, logistic matcher, union-find clustering + cascade report; pairwise + cluster metrics in CI. First full run on Abt-Buy/DBLP-ACM with target numbers recorded.
- **Week 3** — Active learning loop (`select_batch`, budget curves vs random), review-queue API (`/resolve`, `/drift/status`), Docker Compose end-to-end, Label Studio batch export.
- **Week 4** — Drift monitors (PSI/KS/boundary mass/transitivity), injected-shift test, WDC hard-negative split evaluation, error-analysis write-up in `docs/`, matcher threshold + band tuning sweep.
- **Week 5** — 1M-record synthetic scale test (sharding), optional SQS/S3 path behind the budget flags, README results tables, resume bullets verified against actual runs, stretch goals triage.

## Repository layout

```
entity-resolution-scale/
├── README.md
├── LICENSE  pyproject.toml  requirements.txt  requirements-ml.txt
├── .env.example  .gitignore  Dockerfile  docker-compose.yml  Makefile
├── .github/workflows/ci.yml
├── docs/
│   ├── architecture.md
│   └── evaluation-plan.md
├── src/entity_resolution/
│   ├── schema.py  config.py  preprocessing.py
│   ├── features.py  blocking.py  matching.py  clustering.py
│   ├── active_learning.py  evaluation.py  drift.py
│   ├── pipeline.py  data.py  api.py  batch.py  deep_matcher.py
└── tests/   (44 behavior-named tests, all local-runnable without torch)
```

## Resume bullets (targets)

- Built a local-first entity-resolution pipeline (MinHash-LSH + canopy blocking, actively learned logistic matcher, union-find transitive clustering) targeting ≥98% blocking recall at ≥100× comparison reduction and ≥0.90 pairwise/cluster F1 on Abt-Buy, DBLP-ACM, and WDC Products at a fixed 500-pair human labelling budget.
- Shipped drift detection for unlabelled production (PSI + KS score-distribution monitoring, cascade-ranked review triage, transitivity-violation auditing) in a FastAPI/Docker service designed for 1M-record batches on CPU, with a budget-capped AWS path of <$5/month.

## Stretch goals

1. PyTorch transformer pair-encoder as matcher with distillation to the linear model for serving (only if the measured gap justifies it).
2. Streaming/incremental resolution: LSH index persistence and cluster-id stability across nightly runs.
3. SQS-backed review queue with idempotent labelling receipts + DynamoDB cluster registry (< $5/mo combined ceiling).
4. Learned blocking (embedding ANN candidate generation) compared on blocking-recall curves vs the classic pair.
5. A public benchmark notebook reproducing published baselines (Ditto/Magellan numbers) on WDC Products splits.
