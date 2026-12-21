"""Blocking: cut the quadratic comparison space, with a measured recall trade-off.

Two blockers, both pure NumPy so they run in CI and on the 3.14 dev box:

* ``MinHashLSHBlocker`` - Jaccard-on-shingles locality-sensitive hashing with
  band/row LSH. The probability a pair with Jaccard similarity s survives is
  ``1 - (1 - s**r)**b`` (b bands, r rows); band/row choice sets the S-curve.
* ``CanopyBlocker`` - greedy cosine-canopy over hashed character-n-gram vectors;
  catches pairs LSH misses when shingle overlap is low but token overlap is high.

Union the candidate sets; report comparisons saved vs blocking recall so the
trade-off is always quantified instead of assumed.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

from entity_resolution.features import shingles
from entity_resolution.schema import CandidatePair, PairKey, Record

_MERSENNE_PRIME = (1 << 61) - 1  # kept for docs; hashing uses uint64 multiply-shift


def _hash_shingles(tokens: Iterable[str]) -> np.ndarray:
    vals = [int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big")
            for t in tokens]
    return np.array(vals, dtype=np.uint64) if vals else np.zeros(0, dtype=np.uint64)


def minhash_signature(text: str, num_perm: int, rng: np.random.Generator, k: int = 3) -> np.ndarray:
    """MinHash of character k-shingles via multiply-shift permutations (uint64 wrap).

    ``rng`` must be the SAME generator state across compared records, or the
    permutations differ and signatures are not comparable. Blockers pre-draw
    ``(a, b)`` once for this reason.
    """
    hs = _hash_shingles(shingles(text, k))
    if hs.size == 0:
        return np.zeros(num_perm, dtype=np.uint64)
    a = rng.integers(0, 1 << 62, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    b = rng.integers(0, 1 << 62, size=num_perm, dtype=np.uint64)
    hashed = a[:, None] * hs[None, :] + b[:, None]  # uint64 overflow = mod 2**64
    return hashed.min(axis=1).astype(np.uint64)


def minhash_signature_fixed(text: str, a: np.ndarray, b: np.ndarray, k: int = 3) -> np.ndarray:
    hs = _hash_shingles(shingles(text, k))
    if hs.size == 0:
        return np.zeros(a.size, dtype=np.uint64)
    hashed = a[:, None] * hs[None, :] + b[:, None]
    return hashed.min(axis=1).astype(np.uint64)


class MinHashLSHBlocker:
    def __init__(self, num_perm: int = 64, num_bands: int = 16, shingle_size: int = 3, seed: int = 7):
        if num_perm % num_bands != 0:
            raise ValueError("num_bands must divide num_perm")
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands
        self.shingle_size = shingle_size
        seed_rng = np.random.default_rng(seed)
        # One fixed set of permutations, reused for every record.
        self._a = seed_rng.integers(0, 1 << 62, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        self._b = seed_rng.integers(0, 1 << 62, size=num_perm, dtype=np.uint64)
        self._signatures: dict[str, np.ndarray] = {}

    def survival_probability(self, similarity: float) -> float:
        """S-curve: chance a true pair with given Jaccard similarity is kept."""
        r = self.rows_per_band
        b = self.num_bands
        return 1.0 - (1.0 - similarity**r) ** b

    def candidate_pairs(self, records: Sequence[Record], text_field: str = "name") -> set[PairKey]:
        band_buckets: dict[tuple[int, bytes], list[str]] = defaultdict(list)
        for rec in records:
            sig = minhash_signature_fixed(rec.fields.get(text_field, ""), self._a, self._b,
                                          self.shingle_size)
            self._signatures[rec.record_id] = sig
            for band_idx in range(self.num_bands):
                chunk = sig[band_idx * self.rows_per_band : (band_idx + 1) * self.rows_per_band]
                key = (band_idx, chunk.tobytes())
                band_buckets[key].append(rec.record_id)
        pairs: set[PairKey] = set()
        for members in band_buckets.values():
            if len(members) > 200:  # pathological mega-bucket guard, see docs
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add(frozenset((members[i], members[j])))
        return pairs


class CanopyBlocker:
    """Greedy cosine canopy over hashed char-n-gram indicator vectors."""

    def __init__(self, cosine_threshold: float = 0.35, hash_dim: int = 512, shingle_size: int = 4,
                 seed: int = 11):
        self.cosine_threshold = cosine_threshold
        self.hash_dim = hash_dim
        self.shingle_size = shingle_size
        self._rng = np.random.default_rng(seed)

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.hash_dim, dtype=np.float64)
        for sh in shingles(text, self.shingle_size):
            idx = int.from_bytes(hashlib.blake2b(sh.encode(), digest_size=4).digest(), "big") % self.hash_dim
            v[idx] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def candidate_pairs(self, records: Sequence[Record], text_field: str = "name") -> set[PairKey]:
        vecs = np.vstack([self._vector(r.fields.get(text_field, "")) for r in records]) if records \
            else np.zeros((0, self.hash_dim))
        unassigned = set(range(len(records)))
        pairs: set[PairKey] = set()
        while unassigned:
            center = min(unassigned)
            unassigned.discard(center)
            sims = vecs @ vecs[center]
            neighbors = [i for i in unassigned if sims[i] >= self.cosine_threshold]
            for i in neighbors:
                pairs.add(frozenset((records[center].record_id, records[i].record_id)))
            unassigned.difference_update(neighbors)
        return pairs


def union_candidate_pairs(blocks: Iterable[set[PairKey]]) -> set[PairKey]:
    out: set[PairKey] = set()
    for b in blocks:
        out |= b
    return out


def total_pairs(n: int) -> int:
    return n * (n - 1) // 2


def blocking_stats(
    candidates: set[PairKey],
    gold_positives: set[PairKey],
    n_records: int,
) -> dict[str, float]:
    """Quantify the blocking trade-off: comparisons kept vs true pairs recalled."""
    tot = total_pairs(n_records)
    kept = len(candidates)
    hit = sum(1 for g in gold_positives if g in candidates)
    return {
        "total_pairs": float(tot),
        "candidate_pairs": float(kept),
        "comparison_reduction": (tot / kept) if kept else math.inf,
        "blocking_recall": hit / len(gold_positives) if gold_positives else 1.0,
        "precision_of_candidates": hit / kept if kept else 0.0,
    }
