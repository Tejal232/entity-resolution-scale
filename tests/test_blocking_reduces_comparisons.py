import math
import random

from entity_resolution.blocking import CanopyBlocker, MinHashLSHBlocker, blocking_stats, total_pairs
from entity_resolution.preprocessing import normalize_text
from entity_resolution.schema import Record


def _records(names: list[str]) -> list[Record]:
    return [Record(record_id=f"x{i}", fields={"name": n}) for i, n in enumerate(names)]


def _distinct_catalogue_names(n: int, seed: int = 9) -> list[str]:
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    names = set()
    while len(names) < n:
        parts = ["".join(rng.choices(letters, k=8)) for _ in range(3)]
        names.add(" ".join(parts))
    return list(names)


def test_lsh_yields_far_fewer_pairs_than_cartesian_product() -> None:
    names = _distinct_catalogue_names(300)
    lsh = MinHashLSHBlocker(num_perm=64, num_bands=16)
    pairs = lsh.candidate_pairs(_records(names), "name")
    # No shared brands -> candidate set must be a tiny slice of the quadratic space.
    assert len(pairs) < 0.05 * total_pairs(300)


def test_lsh_recall_on_synthetic_crm_exceeds_target(synthetic_crm) -> None:
    records, gold = synthetic_crm
    lsh = MinHashLSHBlocker(num_perm=128, num_bands=64, shingle_size=3)
    pairs = lsh.candidate_pairs(records, "name")
    stats = blocking_stats(pairs, gold, len(records))
    assert stats["blocking_recall"] >= 0.95
    assert stats["comparison_reduction"] >= 2.0


def test_canopy_catches_token_reorder_variants() -> None:
    records = _records([
        "st. johns hospital",
        "Saint Johns Hospital",
        "plumbing supplies co",
        "zeta robotics ltd",
    ])
    canopy = CanopyBlocker(cosine_threshold=0.30)
    pairs = canopy.candidate_pairs(records, "name")
    assert frozenset(("x0", "x1")) in pairs
    assert frozenset(("x0", "x2")) not in pairs


def test_union_of_blockers_beats_each_alone(synthetic_crm) -> None:
    records, gold = synthetic_crm
    lsh = MinHashLSHBlocker(num_perm=64, num_bands=16)
    canopy = CanopyBlocker(cosine_threshold=0.35)
    lsh_pairs = lsh.candidate_pairs(records, "name")
    canopy_pairs = canopy.candidate_pairs(records, "name")
    both = blocking_stats(lsh_pairs | canopy_pairs, gold, len(records))
    only_lsh = blocking_stats(lsh_pairs, gold, len(records))
    only_canopy = blocking_stats(canopy_pairs, gold, len(records))
    assert both["blocking_recall"] >= max(only_lsh["blocking_recall"], only_canopy["blocking_recall"])


def test_s_curve_monotonic_in_similarity() -> None:
    lsh = MinHashLSHBlocker(num_perm=64, num_bands=16)
    probs = [lsh.survival_probability(s / 10) for s in range(0, 11)]
    assert all(b >= a for a, b in zip(probs, probs[1:], strict=False))
    assert math.isclose(probs[0], 0.0, abs_tol=1e-9)
    assert probs[-1] == 1.0


def test_normalization_does_not_change_blocking_identity() -> None:
    dirty = _records(["ACME  Corp!", "acme corp", "acme corp ", "ACME CORP"])
    lsh = MinHashLSHBlocker(num_perm=64, num_bands=16)
    assert normalize_text("ACME  Corp!") == "acme corp"
    pairs = lsh.candidate_pairs(dirty, "name")
    # All four normalise to the same string -> all co-blocked.
    for i in range(4):
        for j in range(i + 1, 4):
            assert frozenset((f"x{i}", f"x{j}")) in pairs
