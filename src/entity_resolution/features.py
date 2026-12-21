"""Pairwise similarity features. Pure Python/NumPy so they run everywhere, incl. CI."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from entity_resolution.preprocessing import canonical_number, normalize_text
from entity_resolution.schema import Record

FEATURE_NAMES: tuple[str, ...] = (
    "jaro_winkler",
    "shingle_jaccard",
    "token_jaccard",
    "token_containment",
    "length_ratio",
    "numeric_rel_diff",
    "exact_normalized",
    "phone_exact",
)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def jaro(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if not len1 or not len2:
        return 0.0
    window = max(len1, len2) // 2 - 1
    if window < 0:
        window = 0
    f1 = [False] * len1
    f2 = [False] * len2
    matches = 0
    for i in range(len1):
        lo = max(0, i - window)
        hi = min(i + window + 1, len2)
        for j in range(lo, hi):
            if f2[j] or s1[i] != s2[j]:
                continue
            f1[i] = f2[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    transpositions = 0
    for i in range(len1):
        if not f1[i]:
            continue
        while not f2[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    transpositions //= 2
    return (matches / len1 + matches / len2 + (matches - transpositions) / matches) / 3.0


def jaro_winkler(s1: str, s2: str, p: float = 0.1) -> float:
    base = jaro(s1, s2)
    prefix = 0
    for a, b in zip(s1, s2, strict=False):
        if a != b:
            break
        prefix += 1
    prefix = min(prefix, 4)
    return base + prefix * p * (1.0 - base)


def shingles(text: str, k: int = 3) -> set[str]:
    t = normalize_text(text)
    if len(t) < k:
        return {t} if t else set()
    return {t[i : i + k] for i in range(len(t) - k + 1)}


def _safe_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def tokens(text: str) -> set[str]:
    return set(normalize_text(text).split()) if text else set()


def _hash32(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")


def _log_ratio(x: float, y: float) -> float:
    if x <= 0 or y <= 0:
        return 1.0  # missing/invalid on either side: treat as maximal disagreement
    return abs(math.log(x / y))


def field_features(left: str, right: str) -> dict[str, float]:
    """Similarity signals for one text field pair."""
    lbl, r = normalize_text(left), normalize_text(right)
    lt, rt = tokens(left), tokens(right)
    denom = max(len(lbl), len(r))
    return {
        "jaro_winkler": jaro_winkler(lbl, r) if lbl or r else 1.0,
        "shingle_jaccard": _safe_jaccard(shingles(lbl), shingles(r)),
        "token_jaccard": _safe_jaccard(lt, rt),
        "token_containment": (len(lt & rt) / min(len(lt), len(rt))) if lt and rt else 1.0,
        "length_ratio": min(len(lbl), len(r)) / denom if denom else 1.0,
        "exact_normalized": float(lbl == r),
    }


def numeric_feature(left: str, right: str) -> float:
    x, y = canonical_number(left), canonical_number(right)
    if x is None or y is None:
        return 1.0
    return _log_ratio(x, y)


def pair_feature_vector(
    left: Record,
    right: Record,
    *,
    text_field: str = "name",
    numeric_field: str | None = None,
    phone_field: str | None = None,
) -> np.ndarray:
    """Assemble the fixed-length feature vector consumed by the matcher."""
    feats = field_features(left.fields.get(text_field, ""), right.fields.get(text_field, ""))
    if numeric_field is not None:
        feats["numeric_rel_diff"] = numeric_feature(
            left.fields.get(numeric_field, ""), right.fields.get(numeric_field, "")
        )
    else:
        feats["numeric_rel_diff"] = 0.0
    if phone_field is not None:
        lp = normalize_text(left.fields.get(phone_field, ""))
        rp = normalize_text(right.fields.get(phone_field, ""))
        feats["phone_exact"] = float(lp == rp and lp != "")
    else:
        feats["phone_exact"] = 0.0
    return np.array([feats[n] for n in FEATURE_NAMES], dtype=np.float64)


def feature_matrix(
    pairs: Sequence[tuple[Record, Record]],
    *,
    text_field: str = "name",
    numeric_field: str | None = None,
    phone_field: str | None = None,
) -> np.ndarray:
    return np.vstack(
        [
            pair_feature_vector(
                lft,
                rgt,
                text_field=text_field,
                numeric_field=numeric_field,
                phone_field=phone_field,
            )
            for lft, rgt in pairs
        ]
    ) if pairs else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
