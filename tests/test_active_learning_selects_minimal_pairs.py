import numpy as np

from entity_resolution.active_learning import select_batch, to_labeled, uncertainty_scores
from entity_resolution.schema import ScoredPair


def _pool() -> tuple[list[ScoredPair], np.ndarray]:
    # 40 pairs: 4 borderline (0.45-0.55), rest confident; features: borderline
    # pairs spread over directions, confident duplicates collapsed together.
    scores = [0.5, 0.48, 0.52, 0.47] + [0.05] * 18 + [0.95] * 18
    feats = np.zeros((40, 3))
    for i in range(4):
        feats[i, i % 3] = 1.0
    for i in range(4, 22):
        feats[i, 0] = 1.0  # identical confident negatives
    for i in range(22, 40):
        feats[i, 1] = 1.0  # identical confident positives
    return [ScoredPair(f"l{i}", f"r{i}", s) for i, s in enumerate(scores)], feats


def test_uncertainty_is_maximal_at_decision_boundary() -> None:
    u = uncertainty_scores(np.array([0.5, 0.0, 1.0, 0.6]))
    assert u[0] == 1.0
    assert u[1] == 0.0 and u[2] == 0.0
    assert 0.0 < u[3] < 1.0


def test_select_batch_prefers_borderline_pairs() -> None:
    pool, feats = _pool()
    chosen = select_batch(pool, feats, budget=4, stratified_share=0.0, dup_cosine=1.01)
    assert set(chosen) == {0, 1, 2, 3}


def test_diversity_guard_skips_feature_clones() -> None:
    # Two borderline pairs with identical features -> only one should be taken.
    feats = np.ones((6, 3))
    feats[4] = [0, 1, 0]
    feats[5] = [0, 0, 1]
    pool = [ScoredPair(f"l{i}", f"r{i}", 0.5) for i in range(6)]
    chosen = select_batch(pool, feats, budget=3, stratified_share=0.0, dup_cosine=0.99)
    assert 0 in chosen
    assert not (0 in chosen and 1 in chosen and 2 in chosen and 3 in chosen)
    assert len({0, 1, 2, 3} & set(chosen)) == 1
    assert 4 in chosen and 5 in chosen


def test_budget_never_exceeded_and_no_relabels() -> None:
    pool, feats = _pool()
    labeled = {pool[i].key for i in range(4)}
    chosen = select_batch(pool, feats, budget=10, already_labeled=labeled)
    assert len(chosen) <= 10
    assert all(pool[i].key not in labeled for i in chosen)


def test_oracle_labels_round_trip() -> None:
    pool, _ = _pool()
    gold = {pool[0].key, pool[22].key}
    labels = to_labeled(pool, [0, 1, 22], gold)
    assert [lbl.label for lbl in labels] == [True, False, True]
