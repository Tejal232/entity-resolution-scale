"""Pairwise and cluster-level evaluation, plus fixed-budget review reporting.

Two views of the same run:

* Pairwise: precision/recall/F1 over candidate pairs (what the matcher did).
* Cluster-level: induced-pair P/R/F1 and Pairwise Accuracy (PA) over what the
  transitive closure finally asserts (what the CRM ingests).

PA is computed on the labelled universe (positives + sampled negatives), which
is exactly the set a human reviewed, so every number here is reportable at the
fixed review budget defined in ``metrics_at_budget``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from entity_resolution.schema import LabeledPair, PairKey, ScoredPair


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": float(tp), "fp": float(fp), "fn": float(fn)}


def pairwise_metrics(predicted: set[PairKey], gold_positive: set[PairKey],
                     universe: set[PairKey] | None = None) -> dict[str, float]:
    """Pairwise view. If universe given (labelled set), negatives inside it count as FP/FN."""
    if universe is None:
        universe = predicted | gold_positive
    tp = len(predicted & gold_positive)
    fp = len((predicted & universe) - gold_positive)
    fn = len(gold_positive - predicted)
    tn = len(universe - (predicted | gold_positive))
    out = prf(tp, fp, fn)
    out["tn"] = float(tn)
    return out


def pairwise_accuracy(predicted_match: Sequence[bool], gold_match: Sequence[bool]) -> float:
    """PA: fraction of individually judged pairs (pos and neg) the system got right."""
    pred = np.asarray(list(predicted_match), dtype=bool)
    gold = np.asarray(list(gold_match), dtype=bool)
    if pred.size == 0:
        return 0.0
    return float((pred == gold).mean())


def cluster_metrics(
    predicted_clusters: dict[str, list[str]],
    gold_clusters: dict[str, list[str]],
) -> dict[str, float]:
    """Cluster-level F1 via induced pairs (standard ER evaluation)."""
    from entity_resolution.clustering import induced_pairs

    pred_pairs = induced_pairs(predicted_clusters)
    gold_pairs = induced_pairs(gold_clusters)
    m = pairwise_metrics(pred_pairs, gold_pairs)
    m["n_predicted_clusters"] = float(len(predicted_clusters))
    m["n_gold_clusters"] = float(len(gold_clusters))
    m["largest_predicted_cluster"] = float(max((len(v) for v in predicted_clusters.values()), default=0))
    return m


def metrics_at_budget(
    scored: Sequence[ScoredPair],
    gold_positive: set[PairKey],
    review_budget: int,
) -> dict[str, float]:
    """What a reviewer sees if they judge the top-``review_budget`` pairs by score.

    ``precision_at_budget`` is the hit rate inside the human queue (how much of
    the reviewers' time becomes true merges); ``coverage_at_budget`` is what
    fraction of all true pairs the queue surfaces.
    """
    ranked = sorted(scored, key=lambda s: -s.score)[:review_budget]
    if not ranked:
        return {"precision_at_budget": 0.0, "coverage_at_budget": 0.0, "budget_used": 0.0}
    hits = sum(1 for s in ranked if s.key in gold_positive)
    return {
        "precision_at_budget": hits / len(ranked),
        "coverage_at_budget": (hits / len(gold_positive)) if gold_positive else 0.0,
        "budget_used": float(len(ranked)),
    }


def random_review_baseline(scored: Sequence[ScoredPair], gold_positive: set[PairKey],
                           review_budget: int, trials: int = 25, seed: int = 5) -> float:
    """Expected precision@budget if the queue sampled pairs uniformly at random."""
    rng = np.random.default_rng(seed)
    keys = [s.key for s in scored]
    if not keys or review_budget <= 0:
        return 0.0
    k = min(review_budget, len(keys))
    hits = []
    for _ in range(trials):
        idx = rng.choice(len(keys), size=k, replace=False)
        hits.append(sum(1 for i in idx if keys[i] in gold_positive) / k)
    return float(np.mean(hits))
