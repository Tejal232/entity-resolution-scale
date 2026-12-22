"""Batch CLI: resolve a JSONL corpus (or the synthetic generator) to a report.

Usage:
    python -m entity_resolution.batch --synthetic --records 300 --out artifacts/run.json
    python -m entity_resolution.batch --input data/crm_export.jsonl --out artifacts/run.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from entity_resolution.data import make_synthetic_crm
from entity_resolution.pipeline import EntityResolutionPipeline
from entity_resolution.schema import Record


def load_records(path: Path) -> list[Record]:
    records: list[Record] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            records.append(Record(record_id=str(obj["record_id"]),
                                  fields={k: str(v) for k, v in obj.get("fields", {}).items()},
                                  source=obj.get("source", "file")))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL file: {record_id, fields, source}")
    parser.add_argument("--synthetic", action="store_true", help="use the built-in CRM generator")
    parser.add_argument("--records", type=int, default=300, help="entities for --synthetic")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out", type=Path, default=Path("artifacts/run.json"))
    args = parser.parse_args(argv)

    if args.synthetic:
        records, gold, _ = make_synthetic_crm(n_entities=args.records)
    elif args.input:
        records, gold = load_records(args.input), None
    else:
        parser.error("pass --synthetic or --input")
        return 2

    pipeline = EntityResolutionPipeline()
    out = pipeline.run(records, gold_positive=gold, threshold=args.threshold)
    report = {
        "n_records": len(records),
        "threshold": out.threshold,
        "n_clusters": len(out.clusters),
        "blocking": out.blocking,
        "metrics": out.metrics,
        "cascade": out.cascade,
        "budget_metrics": out.budget_metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    json.dump(report, sys.stdout, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
