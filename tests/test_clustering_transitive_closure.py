from entity_resolution.clustering import (
    UnionFind,
    cascade_report,
    cluster_from_pairs,
    edge_cascade_size,
    induced_pairs,
)
from entity_resolution.schema import ScoredPair


def _p(a: str, b: str, score: float = 0.9) -> ScoredPair:
    return ScoredPair(left_id=a, right_id=b, score=score)


def test_transitive_closure_merges_chains() -> None:
    clusters = cluster_from_pairs([_p("a", "b"), _p("b", "c")])
    assert len(clusters) == 1
    assert set(next(iter(clusters.values()))) == {"a", "b", "c"}


def test_union_find_tracks_component_sizes_under_interleaved_unions() -> None:
    uf = UnionFind()
    uf.union("x", "y")
    uf.union("z", "w")
    uf.union("y", "z")
    assert uf.size("x") == 4
    assert uf.find("w") == uf.find("x")


def test_induced_pairs_counts_all_closure_assertions() -> None:
    clusters = cluster_from_pairs([_p("a", "b"), _p("b", "c")])
    assert induced_pairs(clusters) == {frozenset(("a", "b")), frozenset(("b", "c")), frozenset(("a", "c"))}


def test_single_bad_merge_cascades_into_multiple_false_pairs() -> None:
    # True entities: {a,b} and {c,d}. One false edge b-c collapses them.
    accepted = [_p("a", "b"), _p("c", "d"), _p("b", "c", 0.55)]
    gold = {frozenset(("a", "b")), frozenset(("c", "d"))}
    report = cascade_report(accepted, gold)
    assert report["false_merge_edges"] == 1
    assert report["implied_pairs"] == 6  # closure over 4 members
    assert report["fabricated_pairs"] == 3  # a-c, a-d, b-d exist only via the bad b-c edge
    assert report["clusters"] == 1


def test_cascade_size_of_bridge_edge() -> None:
    clusters = {"root": ["a", "b", "c", "d"]}
    assert edge_cascade_size(frozenset(("b", "c")), clusters) == 6 - 3  # 4*3/2 - (4-1)


def test_clean_run_reports_zero_false_merges() -> None:
    accepted = [_p("a", "b"), _p("c", "d")]
    gold = {frozenset(("a", "b")), frozenset(("c", "d"))}
    report = cascade_report(accepted, gold)
    assert report["false_merge_edges"] == 0
    assert report["fabricated_pairs"] == 0


def test_two_bad_edges_into_same_cluster_compound() -> None:
    # Entities {a,b}, {c,d}, {e,f}; edges b-c and d-e merge three into one.
    accepted = [_p("a", "b"), _p("c", "d"), _p("e", "f"), _p("b", "c", 0.6), _p("d", "e", 0.6)]
    gold = {frozenset(("a", "b")), frozenset(("c", "d")), frozenset(("e", "f"))}
    report = cascade_report(accepted, gold)
    # 6 members -> 15 implied pairs; 5 direct edges, 10 fabricated by closure.
    assert report["implied_pairs"] == 15
    assert report["fabricated_pairs"] == 10
    assert len(report["worst_cascades"]) == 2
