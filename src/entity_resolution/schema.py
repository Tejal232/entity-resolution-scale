"""Core data types shared by blocking, matching, clustering and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _pair_key(left_id: str, right_id: str) -> frozenset[str]:
    """Canonical, order-independent identity for an unordered record pair."""
    return frozenset((left_id, right_id))


PairKey = frozenset[str]


@dataclass
class Record:
    """One CRM or catalogue row. Field names are dataset-agnostic."""

    record_id: str
    fields: dict[str, str] = field(default_factory=dict)
    source: str = "unknown"

    def text(self, *names: str) -> str:
        """Concatenate the first present fields among ``names`` (for blocking text)."""
        for n in names:
            v = self.fields.get(n)
            if v:
                return v
        return " ".join(self.fields.values())


@dataclass
class CandidatePair:
    left_id: str
    right_id: str
    origin: str = "lsh"  # which blocker produced it
    similarity: float | None = None

    @property
    def key(self) -> PairKey:
        return _pair_key(self.left_id, self.right_id)


@dataclass
class ScoredPair:
    left_id: str
    right_id: str
    score: float
    features: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> PairKey:
        return _pair_key(self.left_id, self.right_id)


@dataclass
class LabeledPair:
    left_id: str
    right_id: str
    label: bool
    by: str = "human"

    @property
    def key(self) -> PairKey:
        return _pair_key(self.left_id, self.right_id)


@dataclass
class Cluster:
    cluster_id: str
    member_ids: list[str]
    members: list[Record] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"cluster_id": self.cluster_id, "member_ids": self.member_ids}
