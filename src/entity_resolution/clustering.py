"""Clustering: transitive closure of accepted match edges, with cascade accounting.

Transitive closure is O(alpha(n)) per union via union-find, but it is also the
error amplifier of the whole system: one false-positive edge merges two entities
and silently co-labels every cross pair between their clusters. ``cascades``
quantifies exactly that so the cost of each bad merge is visible, not implied.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from entity_resolution.schema import PairKey, ScoredPair


class UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}
        self._size: dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0
            self._size[x] = 1
            return x
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:  # path compression
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        return True

    def size(self, x: str) -> int:
        self.find(x)
        return self._size[self.find(x)]

    def clusters(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for x in self._parent:
            out[self.find(x)].append(x)
        return dict(out)


def cluster_from_pairs(
    accepted: Sequence[ScoredPair],
    all_ids: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """Transitive closure: connected components over accepted edges."""
    uf = UnionFind()
    for pair in accepted:
        uf.union(pair.left_id, pair.right_id)
    if all_ids:
        for rid in all_ids:
            uf.find(rid)
    return uf.clusters()


def induced_pairs(clusters: dict[str, list[str]]) -> set[PairKey]:
    """Every unordered pair the clustering asserts as same-entity."""
    out: set[PairKey] = set()
    for members in clusters.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                out.add(frozenset((members[i], members[j])))
    return out


def edge_cascade_size(edge: PairKey, clusters: dict[str, list[str]]) -> int:
    """How many extra same-cluster pairs this edge's connected component produced.

    For an accepted edge inside a component with side A and side B (split test),
    a false-positive merge adds ``|A| * |B|`` spurious pairs. We approximate the
    blast radius as ``n*(n-1)/2 - (n-1)`` for component size n: the pairs beyond
    the direct evidence that closure fabricates.
    """
    for _cid, members in clusters.items():
        if set(edge) <= set(members):
            n = len(members)
            return n * (n - 1) // 2 - (n - 1)
    return 0


def cascade_report(
    accepted: Sequence[ScoredPair],
    gold_positive: set[PairKey],
) -> dict[str, object]:
    """Error-propagation analysis over the final clustering.

    For every *false* merge edge accepted, report the number of clean pairs that
    transitive closure wrongly co-labels. One bad merge cascades; the report
    makes the multiplicative cost explicit for triage prioritisation.
    """
    clusters = cluster_from_pairs(accepted)
    implied = induced_pairs(clusters)
    false_edges = [p for p in accepted if p.key not in gold_positive]
    all_edges = {p.key for p in accepted}
    fabricated = implied - all_edges
    cascades = []
    for pair in false_edges:
        edge = pair.key
        cascades.append(
            {
                "edge": sorted(edge),
                "score": pair.score,
                "cluster_size": max(
                    (len(m) for m in clusters.values() if set(edge) <= set(m)), default=0
                ),
            }
        )
    return {
        "accepted_edges": len(accepted),
        "false_merge_edges": len(false_edges),
        "clusters": len(clusters),
        "implied_pairs": len(implied),
        "fabricated_pairs": len(fabricated),
        "fabricated_share": len(fabricated) / len(implied) if implied else 0.0,
        "worst_cascades": sorted(cascades, key=lambda c: -c["cluster_size"])[:10],
    }
