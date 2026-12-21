from collections.abc import Iterator

import pytest

from entity_resolution.data import make_synthetic_crm
from entity_resolution.pipeline import EntityResolutionPipeline
from entity_resolution.schema import PairKey, Record


@pytest.fixture(scope="session")
def synthetic_crm() -> tuple[list[Record], set[PairKey]]:
    records, gold, _ = make_synthetic_crm(n_entities=120, seed=123)
    return records, gold


@pytest.fixture(scope="session")
def pipeline() -> Iterator[EntityResolutionPipeline]:
    yield EntityResolutionPipeline()
