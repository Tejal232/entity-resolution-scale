"""Entity resolution at production scale: blocking -> learned matching -> clustering.

Public surface used by the API, batch CLI and tests.
"""

from entity_resolution.config import Settings
from entity_resolution.schema import CandidatePair, LabeledPair, Record

__version__ = "0.1.0"

__all__ = ["CandidatePair", "LabeledPair", "Record", "Settings", "__version__"]
