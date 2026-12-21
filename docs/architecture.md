# Architecture

Companion to `README.md`; code lives in `src/entity_resolution/`.

## Stage contract

```
records -> [normalize] -> [block] -> [featurize] -> [match] -> [cluster] -> [audit/report]
```

Each stage is a pure function over the typed intermediates in `schema.py`
(`Record`, `PairKey`, `ScoredPair`, `LabeledPair`, `Cluster`). `pipeline.py`
orchestrates; `api.py`/`batch.py` are thin adapters. Swapping any stage keeps
the rest compiling — that is the whole point of the frozenset pair key: blockers,
matcher and evaluation all speak the same pair identity without coordinate
conventions.

## Blocking (`blocking.py`)

- **MinHash LSH**: character 3/4-gram shingles -> 64-bit blake2b -> multiply-shift
  permutations over uint64 (wrap = mod 2^64) -> min per permutation -> banding.
  The band/row split (b bands, r rows) sets the S-curve
  `P[kept | Jaccard = s] = 1 - (1 - s^r)^b`. `Settings.blocking.num_perm` and the
  `num_bands = num_perm // 2` default (r = 2) favour recall; a higher `r` trades
  recall for candidate precision and is the main tuning knob in Week 4.
- **Canopy**: greedy cosine canopy over hashed n-gram indicator vectors,
  threshold `canopy_cosine`. Catches pairs whose char overlap is broken by
  reordering but whose token overlap survives.
- **Union**: `union_candidate_pairs`; `blocking_stats()` returns comparison
  reduction, blocking recall and candidate precision against gold — logged on
  every run so the trade-off is measured, never assumed.
- **Mega-bucket guard**: buckets over 200 members are skipped (common prefix /
  missing-name pathology); they surface as blocking-recall loss in the stats
  rather than silently exploding the quadratic space.
- Scale: MinHash is O(n) work per record; bucket pairing is O(sum bucket²),
  controlled by the guard and band tuning.

## Matching (`matching.py`, `features.py`)

Eight interpretable features (Jaro-Winkler, shingle Jaccard, token Jaccard,
containment, length ratio, normalized-exact, numeric log-ratio, phone exact).
Logistic regression trained by full-batch SGD with L2, sigmoid clipping, and
class-rebalance weights (blocking output is a few percent positives). Feature
standardization is stored with the weights (`_scale`) so save/load and serving
stay consistent. Rule-scorer fallback keeps the system usable at zero labels.
`deep_matcher.py` (PyTorch MLP/transformer) is guarded at import so CI without
torch skips cleanly.

## Clustering (`clustering.py`)

Union-find (path compression + union by size) transitive closure over accepted
edges, singletons included via `all_ids` so every record lands in a cluster.
Two audit tools:

- `induced_pairs()` — the pairs the closure asserts, used for cluster-level F1.
- `cascade_report()` — false-merge edges, fabricated pair count, worst cascades
  ranked by cluster size. This is the error-propagation accounting: the report
  is the input to review triage, because splitting the top-cascade edge
  recovers the most correctness per reviewer minute.

## Active learning (`active_learning.py`)

`select_batch(scored, features, budget)`: 80% uncertainty sampling (peak at
p = 0.5) with a cosine diversity guard against feature clones, 20% stratified
uniform floor to prevent the uncertainty-only blind spot. `to_labeled()` wires
the simulator/oracle for benchmark curves; production wiring posts the batch to
Label Studio (compose profile `labeling`) or the SQS queue when the AWS flag is
on.

## Drift monitor (`drift.py`)

No labels required:

- PSI of the matcher score histogram vs a reference window from the last
  validated run (alert > 0.25).
- Two-sample KS with DKW critical value (label-free distribution test).
- Candidate-volume shift (±50%): upstream data or blocker problem.
- Boundary-mass rise: scores migrating toward 0.5 = the model getting nervous.
- `transitivity_violation_rate`: closure pairs whose own score is below
  threshold — the structural fingerprint of bad merges, watchable per run.

An alert triggers: freeze auto-apply for the affected shard, sample a review
batch from violation + boundary pairs, recalibrate threshold or relabel, then
re-arm the reference. This is the documented answer to "no ground truth".

## Serving

FastAPI (`api.py`) exposes `/health`, `/resolve` (sync, capped at 20k records),
`/drift/status`. `batch.py` is the offline path; docker-compose adds Redis for
cache/queue, an optional `worker` profile for sharded runs, and Label Studio for
the human queue. Shard by blocking-key prefix; merge pass operates on cluster
representatives only, so union-find closure never needs cross-shard raw pairs.
