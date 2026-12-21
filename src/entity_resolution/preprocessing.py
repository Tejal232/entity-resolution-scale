"""Normalisation and tokenisation. Everything deterministic and stdlib-only."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(value: str) -> str:
    """NFKC, lowercase, punctuation-free, whitespace-collapsed."""
    value = unicodedata.normalize("NFKC", value)
    value = value.lower().strip()
    value = _PUNCT.sub(" ", value)
    return _WS.sub(" ", value).strip()


def tokenize(value: str) -> list[str]:
    return normalize_text(value).split(" ") if value else []


def canonical_number(value: str) -> float | None:
    """Parse '1,299.00', '$749', '20.57' into a float; None when unparseable."""
    cleaned = re.sub(r"[^0-9.\-]", "", value or "")
    if not cleaned or cleaned in {"-", "."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def canonical_phone(value: str) -> str:
    return re.sub(r"\D", "", value or "")


def char_shingles(text: str, n: int = 3) -> set[str]:
    """Character n-grams of normalised text; the unit hashed by MinHash."""
    t = normalize_text(text)
    if len(t) < n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def merged_fields(record_fields: Iterable[str]) -> str:
    return " ".join(f for f in record_fields if f)
