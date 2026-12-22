"""`--threshold` has to move the report it is documented on.

`batch.main` declared `--threshold` and then never read `args.threshold`: the
pipeline always ran at `settings.match.threshold`, so the offline report a README
number would be quoted from was identical for every value a reader passed. The
synthetic corpus is seeded, so the comparison below is exactly reproducible:
`--threshold 0.99` and `--threshold 0.5` both reported 1 cluster over 40 entities,
while the clustering stage driven directly at those thresholds gives 1 and 82.
"""
from __future__ import annotations

import json

from entity_resolution.batch import main


def _report(tmp_path, threshold: float) -> dict:
    out = tmp_path / f"run_{threshold}.json"
    code = main([
        "--synthetic", "--records", "40",
        "--threshold", str(threshold),
        "--out", str(out),
    ])
    assert code == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_a_stricter_threshold_produces_more_clusters(tmp_path) -> None:
    loose = _report(tmp_path, 0.5)
    strict = _report(tmp_path, 0.99)
    assert strict["threshold"] == 0.99
    assert loose["threshold"] == 0.5
    assert strict["n_clusters"] > loose["n_clusters"], (
        f"0.99 -> {strict['n_clusters']} clusters, 0.5 -> {loose['n_clusters']}: "
        "the flag did not reach the clustering stage"
    )


def test_the_threshold_changes_the_pairwise_metrics(tmp_path) -> None:
    loose = _report(tmp_path, 0.5)
    strict = _report(tmp_path, 0.9)
    assert loose["metrics"]["pairwise"]["f1"] != strict["metrics"]["pairwise"]["f1"]


def test_default_run_is_unchanged_when_the_flag_is_absent(tmp_path) -> None:
    """Omitting --threshold must keep using the configured value, not 0."""
    from entity_resolution.config import Settings

    out = tmp_path / "run_default.json"
    assert main(["--synthetic", "--records", "40", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    configured = Settings.from_env().match.threshold
    direct = _report(tmp_path, configured)
    assert report["threshold"] == configured
    assert report["n_clusters"] == direct["n_clusters"]
