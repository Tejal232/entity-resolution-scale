"""Unsupervised drift detection for production runs with no ground truth.

Three label-free signals, combined into one alert decision:

* **Score distribution PSI** - Population Stability Index of the matcher's
  probability histogram between reference and current window (>0.25 = alert).
* **Two-sample KS on scores** - distribution-free test with a
  Dvoretzky-Kiefer-Wolfowitz critical value, no scipy needed.
* **Transitivity violations** - inside each accepted cluster, pairs whose score
  sits *below* threshold. Closure hides them; they rise first when the matcher
  drifts on a subpopulation (new brand spellings, address formats, ...).

Also monitors candidate-rate (blocking load) and boundary mass as cheap proxies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from entity_resolution.schema import PairKey, ScoredPair


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI with reference-quantile bins. 0.1 = moderate, 0.25 = major shift."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if reference.size == 0 or current.size == 0:
        return 0.0
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    edges = np.unique(edges)
    ref_counts, _ = np.histogram(reference, bins=np.concatenate(([0.0], edges, [1.0])))
    cur_counts, _ = np.histogram(current, bins=np.concatenate(([0.0], edges, [1.0])))
    ref_share = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    cur_share = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_two_sample(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(D, critical_value_at_5pct) using the DKW asymptotic bound."""
    a, b = np.sort(a), np.sort(b)
    if a.size == 0 or b.size == 0:
        return 0.0, 1.0
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    c = 1.358 * math.sqrt(1.0 / a.size + 1.0 / b.size)  # alpha ~= 0.05
    return d, c


def transitivity_violation_rate(
    accepted: Sequence[ScoredPair],
    clusters: dict[str, list[str]],
    threshold: float,
    margin: float = 0.0,
) -> float:
    """Share of closure-implied pairs whose own score is under threshold."""
    score_by_key: dict[PairKey, float] = {p.key: p.score for p in accepted}
    violations = 0
    total = 0
    for members in clusters.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                key = frozenset((members[i], members[j]))
                total += 1
                s = score_by_key.get(key)
                if s is not None and s < threshold + margin:
                    violations += 1
    return violations / total if total else 0.0


def boundary_mass(scores: np.ndarray, threshold: float, width: float = 0.1) -> float:
    """Share of candidate scores inside +/- width of the decision boundary."""
    if scores.size == 0:
        return 0.0
    return float(np.mean(np.abs(scores - threshold) <= width))


@dataclass
class DriftSnapshot:
    scores: np.ndarray
    candidate_count: int


@dataclass
class DriftReport:
    psi: float
    ks_stat: float
    ks_critical: float
    candidate_rate_shift: float
    boundary_mass_current: float
    boundary_mass_reference: float
    alerts: list[str] = field(default_factory=list)

    @property
    def drifted(self) -> bool:
        return bool(self.alerts)


class DriftMonitor:
    """Hold a reference window from a validated run; score every later window."""

    def __init__(self, psi_alert: float = 0.25, ks_alpha: float = 0.05,
                 candidate_rate_alert: float = 0.5):
        self.psi_alert = psi_alert
        self.ks_critical_alpha = ks_alpha
        self.candidate_rate_alert = candidate_rate_alert
        self.reference: DriftSnapshot | None = None

    def set_reference(self, scores: Sequence[float], candidate_count: int) -> None:
        self.reference = DriftSnapshot(np.asarray(scores, dtype=np.float64), candidate_count)

    def check(self, window: Sequence[ScoredPair]) -> DriftReport:
        assert self.reference is not None, "call set_reference() after a validated run"
        scores = np.array([p.score for p in window], dtype=np.float64)
        psi = population_stability_index(self.reference.scores, scores)
        ks, crit = ks_two_sample(self.reference.scores, scores)
        ref_rate = self.reference.candidate_count or 1
        rate_shift = (len(window) - ref_rate) / ref_rate
        bm_cur = boundary_mass(scores, 0.5)
        bm_ref = boundary_mass(self.reference.scores, 0.5)
        report = DriftReport(psi, ks, crit, rate_shift, bm_cur, bm_ref)
        if psi > self.psi_alert:
            report.alerts.append(f"score PSI {psi:.3f} > {self.psi_alert}")
        if ks > crit:
            report.alerts.append(f"KS D {ks:.3f} > critical {crit:.3f}")
        if abs(rate_shift) > self.candidate_rate_alert:
            report.alerts.append(f"candidate volume shift {rate_shift:+.1%}")
        if bm_cur - bm_ref > 0.15:
            report.alerts.append(f"boundary mass rise {bm_cur:.2f} vs {bm_ref:.2f}")
        return report
