"""Active learning: minimum human labels, maximum pairwise accuracy.

Strategy implemented (documented in docs/evaluation-plan.md):

1. Uncertainty sampling - pull pairs whose predicted probability sits near the
   decision boundary: ``u = 1 - 2*|p - 0.5|``.
2. Diversity guard - skip a candidate whose feature vector is nearly identical
   to one already chosen (cosine >= ``dup_cosine``), so the batch does not waste
   the budget on clones of the same pattern.
3. Stratified floor - reserve a slice of the budget for a uniform sample of the
   whole candidate pool, protecting against the uncertainty-only blind spot
   (confident-but-wrong regions the model never questions).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from entity_resolution.schema import LabeledPair, PairKey, ScoredPair


def uncertainty_scores(probs: np.ndarray) -> np.ndarray:
    """1.0 at p=0.5, 0.0 at p in {0,1}."""
    return 1.0 - 2.0 * np.abs(probs - 0.5)


def select_batch(
    scored: Sequence[ScoredPair],
    feature_matrix: np.ndarray,
    budget: int,
    already_labeled: set[PairKey] | None = None,
    stratified_share: float = 0.2,
    dup_cosine: float = 0.995,
    seed: int = 13,
) -> list[int]:
    """Return indices into ``scored`` to send to the human queue."""
    if budget <= 0 or not scored:
        return []
    already = already_labeled or set()
    probs = np.array([s.score for s in scored], dtype=np.float64)
    unc = uncertainty_scores(probs)
    pool = [i for i in range(len(scored)) if scored[i].key not in already]
    if not pool:
        return []

    rng = np.random.default_rng(seed)
    n_strat = int(round(budget * stratified_share))
    n_unc = budget - n_strat

    norms = np.linalg.norm(feature_matrix, axis=1)
    norms[norms == 0] = 1.0
    unit = feature_matrix / norms[:, None]

    chosen: list[int] = []
    chosen_set: set[int] = set()

    # 1) uncertainty with diversity guard
    order = sorted(pool, key=lambda i: -unc[i])
    for i in order:
        if len(chosen) >= n_unc:
            break
        if any(float(unit[i] @ unit[j]) >= dup_cosine for j in chosen_set):
            continue
        chosen.append(i)
        chosen_set.add(i)

    # 2) stratified uniform remainder
    remaining = [i for i in pool if i not in chosen_set]
    if remaining and n_strat > 0:
        take = min(n_strat, len(remaining))
        chosen.extend(int(i) for i in rng.choice(remaining, size=take, replace=False))
    return chosen[:budget]


def to_labeled(scored: Sequence[ScoredPair], indices: Sequence[int],
               gold_positive: set[PairKey]) -> list[LabeledPair]:
    """Simulated oracle: label selected pairs from the gold set (for benchmarks)."""
    return [
        LabeledPair(
            left_id=scored[i].left_id,
            right_id=scored[i].right_id,
            label=scored[i].key in gold_positive,
            by="oracle",
        )
        for i in indices
    ]


def label_efficiency_curve(
    train_once,
    eval_once,
    budgets: Sequence[int],
) -> list[tuple[int, float]]:
    """[(labels_used, metric)] - the curve the README plots for AL vs random."""
    out: list[tuple[int, float]] = []
    for b in budgets:
        out.append((b, float(eval_once(train_once(b)))))
    return out
