from entity_resolution.evaluation import (
    cluster_metrics,
    metrics_at_budget,
    pairwise_accuracy,
    pairwise_metrics,
    prf,
    random_review_baseline,
)
from entity_resolution.schema import ScoredPair


def test_pairwise_metrics_on_hand_computed_sets() -> None:
    gold = {frozenset(("a", "b")), frozenset(("c", "d")), frozenset(("e", "f"))}
    pred = {frozenset(("a", "b")), frozenset(("c", "d")), frozenset(("x", "y"))}
    m = pairwise_metrics(pred, gold, universe=pred | gold)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1
    assert m["precision"] == 2 / 3
    assert m["recall"] == 2 / 3
    assert m["f1"] == 2 / 3


def test_pairwise_accuracy_counts_negative_decisions() -> None:
    # 5 judged pairs, 4 correct.
    pa = pairwise_accuracy([True, True, False, False, True], [True, True, False, True, True])
    assert pa == 0.8


def test_cluster_metrics_use_induced_pairs() -> None:
    # Predict {a,b,c} as one; gold is {a,b} and {c}.
    pred = {"c1": ["a", "b", "c"]}
    gold = {"g1": ["a", "b"], "g2": ["c"]}
    m = cluster_metrics(pred, gold)
    # induced pred: ab,ac,bc; gold: ab -> P=1/3 R=1 F1=0.5
    assert m["precision"] == 1 / 3
    assert m["recall"] == 1.0
    assert m["f1"] == 0.5


def test_metrics_at_budget_only_counts_top_ranked() -> None:
    scored = [
        ScoredPair("a", "b", 0.99),
        ScoredPair("c", "d", 0.90),
        ScoredPair("e", "f", 0.51),  # wrong but high
        ScoredPair("g", "h", 0.40),
    ]
    gold = {frozenset(("a", "b")), frozenset(("c", "d")), frozenset(("g", "h"))}
    m = metrics_at_budget(scored, gold, review_budget=3)
    assert m["budget_used"] == 3
    assert m["precision_at_budget"] == 2 / 3
    assert m["coverage_at_budget"] == 2 / 3


def test_smart_queue_beats_random_review_at_same_budget() -> None:
    scored = [ScoredPair(f"x{i}", f"y{i}", 0.9 if i < 20 else 0.1) for i in range(100)]
    gold = {frozenset((f"x{i}", f"y{i}")) for i in range(20)}
    smart = metrics_at_budget(scored, gold, 20)["precision_at_budget"]
    rand = random_review_baseline(scored, gold, 20)
    assert smart == 1.0
    # Uniform sampling hits ~20% of the gold rate; ranking by score must not.
    assert rand < 0.35


def test_prf_handles_empty_predictions() -> None:
    m = prf(0, 0, 5)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
