"""Structural stability alerts: RDKit's BRENK catalog, scored on three axes.

    from mini_xspec.stability import BrenkChecker

    BrenkChecker(smiles_col="smiles", id_col="id").assess(frame)

Triage only, and independent of the models: `clean` means no alert matched, not
that the compound is stable. The README says what the catalog misses.
"""

from .catalog import CatalogSchema, build_catalog, build_schema, slugify
from .checker import BrenkChecker
from .config import AXES, load_config
from .io import read_results, write_metadata
from .scoring import Scorer

__all__ = [
    "AXES",
    "BrenkChecker",
    "CatalogSchema",
    "Scorer",
    "build_catalog",
    "build_schema",
    "load_config",
    "read_results",
    "slugify",
    "write_metadata",
]
