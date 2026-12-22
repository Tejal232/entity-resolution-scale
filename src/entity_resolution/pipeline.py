"""End-to-end orchestration: block -> featurize -> match -> cluster -> report.

The pipeline is the single entry point used by the API, the batch CLI, the
benchmark scripts and the tests. Thresholds, budgets and blocker parameters come
from ``Settings`` so a run is reproducible from one env file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from entity_resolution.blocking import (
    CanopyBlocker,
    MinHashLSHBlocker,
    blocking_stats,
    union_candidate_pairs,
)
from entity_resolution.clustering import cascade_report, cluster_from_pairs
from entity_resolution.config import Settings
from entity_resolution.evaluation import cluster_metrics, metrics_at_budget, pairwise_metrics
from entity_resolution.features import FEATURE_NAMES, feature_matrix
from entity_resolution.matching import LogisticPairwiseMatcher
from entity_resolution.schema import LabeledPair, PairKey, Record, ScoredPair


@dataclass
class PipelineOutput:
    scored_pairs: list[ScoredPair]
    accepted: list[ScoredPair]
    clusters: dict[str, list[str]]
    blocking: dict[str, float]
    cascade: dict[str, object] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    budget_metrics: dict[str, float] = field(default_factory=dict)
    #: The cutoff these numbers were produced at, so a report is self-describing.
    threshold: float = 0.0


class EntityResolutionPipeline:
    def __init__(self, settings: Settings | None = None, matcher: LogisticPairwiseMatcher | None = None,
                 text_field: str = "name"):
        self.settings = settings or Settings.from_env()
        self.matcher = matcher
        self.text_field = text_field

    # --- stage 1: blocking ------------------------------------------------
    def block(self, records: Sequence[Record],
              gold_positive: set[PairKey] | None = None) -> tuple[set[PairKey], dict[str, float]]:
        bs = self.settings.blocking
        lsh = MinHashLSHBlocker(num_perm=bs.num_perm, num_bands=max(2, bs.num_perm // 2),
                                shingle_size=bs.shingle_size)
        canopy = CanopyBlocker(cosine_threshold=bs.canopy_cosine, shingle_size=bs.shingle_size + 1)
        candidates = union_candidate_pairs([
            lsh.candidate_pairs(records, self.text_field),
            canopy.candidate_pairs(records, self.text_field),
        ])
        stats: dict[str, float] = {"survival_at_0.8": lsh.survival_probability(0.8)}
        if gold_positive:
            stats.update(blocking_stats(candidates, gold_positive, len(records)))
        return candidates, stats

    # --- stages 2-4 -------------------------------------------------------
    def score(self, records: Sequence[Record], candidates: set[PairKey]) -> list[ScoredPair]:
        by_id = {r.record_id: r for r in records}
        pairs: list[ScoredPair] = []
        for key in candidates:
            l_id, r_id = sorted(key)
            left, right = by_id[l_id], by_id[r_id]
            vec = feature_matrix([(left, right)], text_field=self.text_field)[0]
            if self.matcher is not None:
                score = float(self.matcher.predict_proba(vec[None, :])[0])
            else:  # untrained fallback: rule score = weighted string similarity
                feats = dict(zip(FEATURE_NAMES, vec.tolist(), strict=False))
                score = 0.6 * feats["jaro_winkler"] + 0.25 * feats["shingle_jaccard"] \
                    + 0.15 * feats["token_jaccard"]
            pairs.append(ScoredPair(left_id=l_id, right_id=r_id, score=score,
                                    features=dict(zip(FEATURE_NAMES, vec.tolist(), strict=False))))
        pairs.sort(key=lambda p: -p.score)
        return pairs

    def cluster(self, scored: Sequence[ScoredPair], threshold: float | None = None,
                all_ids: Sequence[str] | None = None) -> dict[str, list[str]]:
        t = threshold if threshold is not None else self.settings.match.threshold
        accepted = [p for p in scored if p.score >= t]
        return cluster_from_pairs(accepted, all_ids=all_ids)

    def run(
        self,
        records: Sequence[Record],
        labels: Sequence[LabeledPair] | None = None,
        gold_positive: set[PairKey] | None = None,
        gold_clusters: dict[str, list[str]] | None = None,
        threshold: float | None = None,
    ) -> PipelineOutput:
        """Resolve a corpus. `threshold` overrides the configured match cutoff."""
        t = threshold if threshold is not None else self.settings.match.threshold
        if labels and self.matcher is None:
            self.fit_matcher(records, labels)
        candidates, blocking = self.block(records, gold_positive)
        scored = self.score(records, candidates)
        clusters = self.cluster(scored, threshold=t, all_ids=[r.record_id for r in records])
        accepted = [p for p in scored if p.score >= t]
        out = PipelineOutput(scored_pairs=scored, accepted=accepted, clusters=clusters,
                             blocking=blocking, threshold=t)
        if gold_positive is not None:
            pred = {p.key for p in accepted}
            out.metrics["pairwise"] = pairwise_metrics(pred, gold_positive, universe=candidates)
            out.cascade = cascade_report(accepted, gold_positive)
            out.budget_metrics = metrics_at_budget(scored, gold_positive, self.settings.review.budget)
        if gold_clusters is not None:
            out.metrics["cluster"] = cluster_metrics(clusters, gold_clusters)
        return out

    # --- training helper ---------------------------------------------------
    def fit_matcher(self, records: Sequence[Record], labels: Sequence[LabeledPair]) -> LogisticPairwiseMatcher:
        by_id = {r.record_id: r for r in records}
        rows: list[np.ndarray] = []
        ys: list[float] = []
        for lab in labels:
            if lab.left_id not in by_id or lab.right_id not in by_id:
                continue
            rows.append(feature_matrix([(by_id[lab.left_id], by_id[lab.right_id])],
                                       text_field=self.text_field)[0])
            ys.append(1.0 if lab.label else 0.0)
        if not rows:
            raise ValueError("no usable training labels")
        self.matcher = LogisticPairwiseMatcher(
            l2=self.settings.match.l2,
            lr=self.settings.match.learning_rate,
            epochs=self.settings.match.epochs,
        ).fit(np.vstack(rows), np.array(ys))
        return self.matcher
