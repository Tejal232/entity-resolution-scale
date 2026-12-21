"""Dataset loaders and a deterministic synthetic CRM generator.

Real datasets (verified URLs, README "Datasets" section):
* Zenodo 8164151 (Papadakis, CC-BY-4.0): Magellan-era clean-clean benchmarks
  (DBLP-ACM, Abt-Buy, Amazon-Google, ...), one zip per dataset.
* WDC Products (Peeters et al., EDBT'24): JSON-lines pair files with
  is_hard_negative flags.

The synthetic generator exists so CI has a labelled corpus with identical
semantics (typos, format noise, cluster sizes) without a 620 MB download.
"""

from __future__ import annotations

import csv
import json
import random
import zipfile
from collections.abc import Iterator
from pathlib import Path

from entity_resolution.schema import PairKey, Record

DATASET_URLS: dict[str, str] = {
    "zenodo_clean_clean_benchmarks": "https://zenodo.org/records/8164151",
    "wdc_products_landing": "https://webdatacommons.org/largescaleproductcorpus/wdc-products/",
    "wdc_products_80pct_pairwise": (
        "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/"
        "wdc-products/80pair.zip"
    ),
    "deepmatcher_dataset_index": (
        "https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md"
    ),
}

_FIRST = ["james", "mary", "robert", "patricia", "jennifer", "michael", "linda",
          "david", "elizabeth", "jose", "maria", "wei", "aisha", "ivan", "nina"]
_LAST = ["smith", "johnson", "williams", "brown", "garcia", "miller", "lopez",
         "chen", "patel", "kim", "nguyen", "mueller", "rossi", "silva", "novak"]
_CITY = ["austin", "dallas", "houston", "phoenix", "denver", "seattle", "miami",
         "chicago", "boston", "atlanta"]


def _corrupt(rng: random.Random, text: str) -> str:
    """Inject one realistic dirty-Data mutation."""
    if not text:
        return text
    op = rng.choice(["case", "typo", "space", "suffix", "missing"])
    chars = list(text)
    i = rng.randrange(len(chars))
    if op == "case":
        return text.upper() if rng.random() < 0.5 else text.capitalize()
    if op == "typo" and chars[i].isalpha():
        chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
        return "".join(chars)
    if op == "space":
        return text + " " if rng.random() < 0.5 else "  " + text
    if op == "suffix" and " " in text:
        return text + rng.choice([" inc", " llc", " jr", " uk", " us"])
    if op == "missing" and len(chars) > 3:
        del chars[i]
        return "".join(chars)
    return text


def make_synthetic_crm(
    n_entities: int = 300,
    duplicates_per_entity: tuple[int, ...] = (1, 2, 3),
    seed: int = 42,
) -> tuple[list[Record], set[PairKey], list[LabeledPair]]:
    """Generate dirty customer records; return records, gold positive pairs, oracle labels.

    Entities are customer names + city + phone. 0-3 corrupted duplicates per
    entity; negatives share no signal. Gold = all pairs inside an entity.
    """
    rng = random.Random(seed)
    records: list[Record] = []
    gold: set[PairKey] = set()
    eid = 0
    for _ in range(n_entities):
        first = rng.choice(_FIRST)
        last = rng.choice(_LAST)
        name = f"{first} {last}"
        city = rng.choice(_CITY)
        phone = f"512-555-{rng.randrange(1000, 9999)}"
        variants = [(name, city, phone)]
        for _ in range(rng.choice(duplicates_per_entity)):
            variants.append((_corrupt(rng, name), _corrupt(rng, city), phone))
        ids = []
        for k, (nm, ct, ph) in enumerate(variants):
            rid = f"r{eid:05d}_{k}"
            records.append(Record(record_id=rid, fields={"name": nm, "city": ct, "phone": ph},
                                  source="synthetic"))
            ids.append(rid)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                gold.add(frozenset((ids[i], ids[j])))
        eid += 1
    return records, gold, []


def iter_magellan_csv(path: Path) -> Iterator[tuple[Record, Record, bool]]:
    """Yield (left, right, label) from a Magellan-style CSV (left_*/right_*/label cols)."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        left_cols = [c for c in cols if c.startswith("left_")]
        right_cols = [c for c in cols if c.startswith("right_")]
        for row in reader:
            label = str(row.get("label", "0")).strip().lower() in {"1", "true", "t", "y"}
            lid = row.get("left_id", "")
            rid = row.get("right_id", "")
            left = Record(record_id=f"L{lid}", fields={c[6:]: row[c] for c in left_cols})
            right = Record(record_id=f"R{rid}", fields={c[7:]: row[c] for c in right_cols})
            yield left, right, label


def load_wdc_pairwise(zip_path: Path, member: str | None = None) -> Iterator[dict]:
    """Stream offer-pair JSON lines from a WDC Products zip (e.g. 80pair.zip)."""
    with zipfile.ZipFile(zip_path) as zf:
        name = member or next(n for n in zf.namelist() if n.endswith((".json", ".json.gz")))
        with zf.open(name) as raw:
            text = raw.read().decode("utf-8", errors="replace")
            for line in text.splitlines():
                line = line.strip().rstrip(",").strip('"')
                if line.startswith("{"):
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        yield obj


def unpack_zenodo_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract one downloaded Dn*.zip dataset bundle; returns CSV paths."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
        for n in zf.namelist():
            if n.lower().endswith(".csv"):
                out.append(dest_dir / n)
    return out
