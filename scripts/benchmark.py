"""Benchmark runner: evaluate the pipeline on one dataset and dump the report.

Examples (see docs/evaluation-plan.md):
    python scripts/benchmark.py --dataset synthetic --n-entities 300
    python scripts/benchmark.py --dataset magellan --csv data/dblp_acm/test.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from entity_resolution.data import iter_magellan_csv, make_synthetic_crm
from entity_resolution.pipeline import EntityResolutionPipeline
from entity_resolution.schema import LabeledPair, PairKey, Record


def benchmark_synthetic(n_entities: int) -> dict:
    records, gold, _ = make_synthetic_crm(n_entities=n_entities)
    out = EntityResolutionPipeline().run(records, gold_positive=gold, gold_clusters=None)
    return {
        "dataset": "synthetic",
        "blocking": out.blocking,
        "pairwise": out.metrics.get("pairwise", {}),
        "cascade": out.cascade,
        "budget": out.budget_metrics,
    }


def benchmark_magellan(csv_path: Path) -> dict:
    """Pairwise benchmark on a Magellan-format CSV (left_*/right_*/label).

    Blocking stats are not computed here: the CSV is pre-paired, so this run
    measures matcher quality only. Full blocking recall on the raw tables is
    the Week 2 task tracked in docs/evaluation-plan.md.
    """
    pairs = list(iter_magellan_csv(csv_path))
    records: list[Record] = []
    seen: set[str] = set()
    for left, right, _lab in pairs:
        for rec in (left, right):
            if rec.record_id not in seen:
                seen.add(rec.record_id)
                records.append(rec)
    gold: set[PairKey] = {frozenset((left.record_id, right.record_id)) for left, right, lab in pairs if lab}
    labels = [LabeledPair(left.record_id, right.record_id, lab) for left, right, lab in pairs]
    pipeline = EntityResolutionPipeline()
    out = pipeline.run(records, labels=labels[:500], gold_positive=gold)
    return {
        "dataset": str(csv_path),
        "pairwise": out.metrics.get("pairwise", {}),
        "budget": out.budget_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "magellan"], required=True)
    ap.add_argument("--n-entities", type=int, default=300)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("artifacts/benchmark.json"))
    args = ap.parse_args()
    report = (benchmark_synthetic(args.n_entities) if args.dataset == "synthetic"
              else benchmark_magellan(args.csv))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
