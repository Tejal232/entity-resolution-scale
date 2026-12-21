"""Export the next active-learning batch as a Label Studio-importable JSONL.

    python scripts/label_queue.py --records data/crm_export.jsonl --budget 500 \
        --out artifacts/label_batch.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from entity_resolution.active_learning import select_batch
from entity_resolution.features import feature_matrix
from entity_resolution.pipeline import EntityResolutionPipeline
from entity_resolution.schema import Record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True, help="JSONL {record_id, fields}")
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("artifacts/label_batch.jsonl"))
    args = ap.parse_args()

    records = [
        Record(record_id=str(o["record_id"]), fields=dict(o.get("fields", {})))
        for line in args.records.read_text(encoding="utf-8").splitlines() if line.strip()
        for o in [json.loads(line)]
    ]
    pipeline = EntityResolutionPipeline()
    candidates, _ = pipeline.block(records)
    scored = pipeline.score(records, candidates)
    feats = feature_matrix(
        [(next(r for r in records if r.record_id == p.left_id),
          next(r for r in records if r.record_id == p.right_id)) for p in scored]
    ) if scored else None
    idx = select_batch(scored, feats, budget=args.budget)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for i in idx:
            p = scored[i]
            choice = "match" if p.score >= 0.5 else "no-match"
            row = {
                "data": {"left": p.left_id, "right": p.right_id,
                         "score": round(p.score, 4), "features": p.features},
                "predictions": [{"result": [{"from_id": p.left_id, "to_id": p.right_id,
                                             "value": [choice]}]}],
            }
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(idx)} pairs to {args.out}")


if __name__ == "__main__":
    main()
