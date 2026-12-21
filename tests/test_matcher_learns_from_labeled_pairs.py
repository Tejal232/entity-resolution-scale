import numpy as np

from entity_resolution.data import make_synthetic_crm
from entity_resolution.features import FEATURE_NAMES, feature_matrix, jaro_winkler
from entity_resolution.matching import LogisticPairwiseMatcher
from entity_resolution.schema import LabeledPair


def _training_set(n_entities: int = 120, seed: int = 77):
    records, gold, _ = make_synthetic_crm(n_entities=n_entities, seed=seed)
    by_id = {r.record_id: r for r in records}
    rng = np.random.default_rng(seed)
    pos_pairs = list(gold)
    ids = [r.record_id for r in records]
    neg_pairs = []
    while len(neg_pairs) < 3 * len(pos_pairs):
        a, b = rng.choice(2 * len(ids), size=2, replace=False)
        ia, ib = a % len(ids), b % len(ids)
        key = frozenset((ids[ia], ids[ib]))
        if ia != ib and key not in gold:
            neg_pairs.append(key)
    rows = [feature_matrix([(by_id[sorted(k)[0]], by_id[sorted(k)[1]])])[0] for k in pos_pairs + neg_pairs]
    y = np.array([1.0] * len(pos_pairs) + [0.0] * len(neg_pairs))
    order = np.random.default_rng(seed).permutation(len(y))
    return np.vstack(rows)[order], y[order]


def test_jaro_winkler_orders_near_duplicates_above_unrelated() -> None:
    assert jaro_winkler("jhon smith", "john smith") > jaro_winkler("jhon smith", "wong bakery ltd")


def test_matcher_separates_positives_from_negatives() -> None:
    X, y = _training_set()
    cut = len(y) // 2
    m = LogisticPairwiseMatcher(epochs=300).fit(X[:cut], y[:cut])
    val_pred = m.predict(X[cut:])
    val_true = y[cut:]
    pos = val_true == 1
    recall = float(val_pred[pos].mean())
    fpr = float(val_pred[~pos].mean())
    assert recall >= 0.85
    assert fpr <= 0.10


def test_matcher_learns_positive_weight_on_string_similarity() -> None:
    X, y = _training_set(n_entities=60)
    m = LogisticPairwiseMatcher(epochs=200).fit(X, y)
    importance = dict(m.top_feature_importance(k=len(FEATURE_NAMES)))
    assert importance.get("jaro_winkler", 0.0) > 0.0
    assert importance.get("exact_normalized", 0.0) > 0.0


def test_matcher_refits_are_deterministic() -> None:
    X, y = _training_set(n_entities=40)
    a = LogisticPairwiseMatcher(epochs=50).fit(X, y)
    b = LogisticPairwiseMatcher(epochs=50).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))


def test_matcher_rejects_single_class_training_data() -> None:
    X = np.random.default_rng(0).random((10, len(FEATURE_NAMES)))
    try:
        LogisticPairwiseMatcher().fit(X, np.ones(10))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_labels_roundtrip_through_oracle_generator() -> None:
    _, gold, _ = make_synthetic_crm(n_entities=20, seed=5)
    labels = [LabeledPair(left_id=sorted(k)[0], right_id=sorted(k)[1], label=True) for k in gold]
    assert all(lbl.key in gold for lbl in labels)
