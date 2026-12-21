import numpy as np
import pytest

from entity_resolution.drift import (
    DriftMonitor,
    boundary_mass,
    ks_two_sample,
    population_stability_index,
    transitivity_violation_rate,
)
from entity_resolution.schema import ScoredPair


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_psi_is_zero_for_same_distribution_and_rises_after_shift() -> None:
    ref = _rng(1).random(5000)
    same = _rng(2).random(5000)
    shifted = np.clip(same * 0.4, 0, 1)  # mass moves to low scores
    assert population_stability_index(ref, same) < 0.05
    assert population_stability_index(ref, shifted) > 0.25


def test_ks_flags_score_distribution_shift_without_any_labels() -> None:
    ref = _rng(3).normal(0.8, 0.1, 2000).clip(0, 1)
    ok = _rng(4).normal(0.8, 0.1, 500).clip(0, 1)
    bad = _rng(5).normal(0.45, 0.1, 500).clip(0, 1)
    d_ok, crit = ks_two_sample(ref, ok)
    d_bad, _ = ks_two_sample(ref, bad)
    assert d_ok < crit
    assert d_bad > crit


def test_monitor_alerts_on_gradual_matcher_degradation() -> None:
    mon = DriftMonitor(psi_alert=0.25)
    ref_scores = _rng(6).beta(8, 2, 3000)  # healthy matcher: scores hug 1.0
    mon.set_reference(ref_scores, candidate_count=800)
    healthy = [ScoredPair(f"a{i}", f"b{i}", float(s)) for i, s in enumerate(_rng(7).beta(8, 2, 800))]
    assert not mon.check(healthy).drifted
    degraded = [ScoredPair(f"a{i}", f"b{i}", float(s)) for i, s in enumerate(_rng(8).beta(2, 2, 800))]
    report = mon.check(degraded)
    assert report.drifted
    assert report.psi > 0.25


def test_transitivity_violations_flag_closures_built_on_weak_edges() -> None:
    accepted = [ScoredPair("a", "b", 0.95), ScoredPair("b", "c", 0.52)]
    clusters = {"a": ["a", "b", "c"]}
    # Only a-b and b-c have scores; both above/below threshold logic:
    rate = transitivity_violation_rate(accepted, clusters, threshold=0.6)
    assert rate == 1 / 3  # b-c below; a-c unscored but implied; a-b fine
    clean = [ScoredPair("a", "b", 0.95), ScoredPair("b", "c", 0.9)]
    assert transitivity_violation_rate(clean, clusters, threshold=0.6) == 0.0


def test_boundary_mass_rises_when_model_gets_nervous() -> None:
    confident = _rng(9).choice([0.05, 0.95], size=1000)
    nervous = _rng(10).uniform(0.45, 0.55, size=1000)
    assert boundary_mass(confident, 0.5) < 0.01
    assert boundary_mass(nervous, 0.5) == 1.0


def test_monitor_requires_reference() -> None:
    mon = DriftMonitor()
    with pytest.raises(AssertionError):
        mon.check([ScoredPair("a", "b", 0.5)])
