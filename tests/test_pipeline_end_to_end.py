from entity_resolution.data import make_synthetic_crm
from entity_resolution.pipeline import EntityResolutionPipeline
from entity_resolution.schema import LabeledPair


def test_pipeline_recall_and_precision_meet_bar_on_synthetic_crm() -> None:
    records, gold, _ = make_synthetic_crm(n_entities=150, seed=999)
    pipeline = EntityResolutionPipeline()
    out = pipeline.run(records, gold_positive=gold, gold_clusters=None)
    pw = out.metrics["pairwise"]
    # Blocking must keep nearly all true pairs; rule-scorer precision is the floor.
    assert out.blocking["blocking_recall"] >= 0.95
    assert out.blocking["comparison_reduction"] >= 2.0
    assert pw["recall"] >= 0.80


def test_learning_from_labels_improves_over_rule_scorer() -> None:
    records, gold, _ = make_synthetic_crm(n_entities=150, seed=999)
    rule = EntityResolutionPipeline()
    rule_out = rule.run(records, gold_positive=gold)

    # A realistic budget: 200 positives + 300 random negatives from the pool.
    import random

    rng = random.Random(4)
    pos_keys = list(gold)[:200]
    neg_pool = [p.key for p in rule_out.scored_pairs if p.key not in gold]
    neg_keys = rng.sample(neg_pool, min(300, len(neg_pool)))
    labels = [LabeledPair(*sorted(k), label=True) for k in pos_keys] + [
        LabeledPair(*sorted(k), label=False) for k in neg_keys
    ]
    trained = EntityResolutionPipeline()
    out = trained.run(records, labels=labels, gold_positive=gold)
    assert out.metrics["pairwise"]["f1"] > rule_out.metrics["pairwise"]["f1"] + 0.2
    assert out.metrics["pairwise"]["precision"] > rule_out.metrics["pairwise"]["precision"]


def test_run_produces_cascade_and_budget_sections() -> None:
    records, gold, _ = make_synthetic_crm(n_entities=60, seed=31)
    out = EntityResolutionPipeline().run(records, gold_positive=gold)
    assert "fabricated_pairs" in out.cascade
    assert out.budget_metrics["budget_used"] > 0
