# Evaluation Plan

All functions live in `entity_resolution.evaluation` / `.blocking` / `.drift`
and are exercised by the pytest suite; this document is the protocol for the
benchmark runs on real datasets (Weeks 2-4).

## 1. Levels of evaluation

| Level | Object | Metrics | Source |
|---|---|---|---|
| Blocking | candidate pair set | blocking recall, comparison reduction, candidate precision | `blocking_stats()` |
| Matching | pairwise decisions | precision / recall / F1, PA | `pairwise_metrics()`, `pairwise_accuracy()` |
| Clustering | entity assignment | cluster F1 (induced pairs), largest cluster, cascade fabricated-pair count | `cluster_metrics()`, `cascade_report()` |
| Human budget | review queue | precision@budget, coverage@budget vs random baseline | `metrics_at_budget()`, `random_review_baseline()` |
| Operations | production run | PSI, KS, boundary mass, transitivity violations | `DriftMonitor.check()` |

PA is computed over the labelled universe (positives + sampled negatives) — the
exact set a human judged — so it is directly comparable across runs with the
same budget.

## 2. Protocols per dataset

- **Zenodo clean-clean suite (record 8164151)**: Abt-Buy, DBLP-ACM,
  DBLP-Scholar, Amazon-Google, Walmart-Amazon. Standard train/test splits from
  the bundle; train the matcher on the published training pairs only, report on
  test. Blocking metrics on the test-table union.
- **WDC Products (80pair / 50pair / 20pair)**: report pairwise P/R/F1 on the
  4,500-pair test splits, split by `is_hard_negative` — corner-case F1 is the
  headline, not the average. Use `cluster_id` for induced-pair cluster F1 on the
  multi-class files. Note the benchmark's documented ~4% label noise when
  interpreting sub-1.0 scores.
- **Synthetic CRM**: regression guard in CI (metrics must not drop > 2 points
  between releases) and the label-efficiency curve substrate.

## 3. Label-efficiency experiment (active learning)

Budgets: 100, 200, 300, 500, 800, 1200 pairs.
Arms: uncertainty+diversity (ours) vs uniform random vs score-top-k, identical
train/eval split, 5 seeds.
Report: `labels_used -> pairwise F1` curve; success target = random-curve
asymptote reached with ≤ 40% of labels. Also report `coverage@500` — what
fraction of all true merges the fixed review queue surfaces.

## 4. Error analysis procedure

1. Bucket FPs by feature band (high Jaro + low numeric? reorders? shared brand?)
   — `top_feature_importance()` names the dominant signals to attribute against.
2. Bucket FNs by blocking-miss vs matcher-miss (was the pair even a candidate?).
3. `cascade_report()` worst cascades: for each false edge, cluster size and
   fabricated pairs; the top edge list becomes the split-priority queue.
4. Cross-tab errors vs WDC hard-negative flag; re-run with clean negatives to
   isolate the corner-case penalty.
5. Label-noise check: disagreements on the double-labelled 100-pair subset
   (kappa < 0.8 => revisit the labelling guide before trusting deltas < 2 pts).

## 5. Drift detection without ground truth

Experiment: freeze a validated run as reference; simulate drift by (a) injecting
format changes (new phone scheme, address abbreviations) into a later window,
(b) degrading one field's matcher calibration. Measure: detection latency
(windows until alert), false-alarm rate on stationary windows, and whether the
transitivity-violation signal alone suffices. Threshold defaults: PSI 0.25,
KS α 0.05, volume ±50%, boundary mass +15 pts — tuned so alert precision on
simulations ≥ 0.9.

## 6. Success targets (checked in Week 5 against actual runs)

- Blocking recall ≥ 0.98 with ≥ 100× comparison reduction (Abt-Buy, DBLP-ACM).
- Pairwise F1 ≥ 0.90; cluster F1 ≥ 0.90; PA ≥ 0.95 at the 500-pair budget.
- AL arm ≥ +5 F1 points over random at 300 labels.
- Drift: injected shift detected ≤ 2 windows, false alarms < 5%.
- Sync `/resolve` p95 < 2 s at 5k records; 1M-record batch < 4 CPU-hours.

## 7. Reported artifacts

Every benchmark run writes `artifacts/<dataset>_<date>.json` with all tables
above (the `batch.py` report structure) so README numbers are traceable to a
commit and a config snapshot.
