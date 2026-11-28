"""The on-disk bundle format: one self-contained directory per trained model.

    <bundle>/
      manifest.json      what the model is, how to featurize, provenance
      estimator.joblib   the fitted estimator, and nothing else
      arrays.npz         scaler parameters and applicability-domain reference set
      reference.csv      molecules with their expected predictions

`estimator.joblib` holds only the third-party estimator object (a scikit-learn,
LightGBM or XGBoost instance). No ADMET-XSpec class is ever pickled into a
bundle, so loading one does not require that package to be installed, or even to
exist under the same name it had at training time.

`reference.csv` is what makes a bundle trustworthy. Library versions move, RDKit
descriptors change, estimator internals get rewritten. Re-predicting the stored
molecules and comparing against the stored values turns any such drift into an
immediate, obvious failure instead of quietly wrong numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SCHEMA_VERSION = 1

MANIFEST_NAME = "manifest.json"
ESTIMATOR_NAME = "estimator.joblib"
ARRAYS_NAME = "arrays.npz"
REFERENCE_NAME = "reference.csv"

REGRESSION = "regression"
BINARY_CLASSIFICATION = "binary_classification"


@dataclass
class BundleManifest:
    """The contents of `manifest.json`."""

    name: str
    task: str
    task_setting: str
    featurizer: Dict[str, Any]
    estimator_class: str
    schema_version: int = SCHEMA_VERSION
    scaler: Optional[Dict[str, Any]] = None
    class_threshold: float = 0.5
    attributed: bool = False
    # Source label -> one-hot row appended to the features of attributed models.
    endpoint_ohe_map: Optional[Dict[str, List[float]]] = None
    # Estimator parameter setting its thread count, e.g. "n_jobs"; None if it has none.
    thread_param: Optional[str] = None
    n_features_in: Optional[int] = None
    applicability_domain: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    environment: Dict[str, str] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_classifier(self) -> bool:
        return self.task_setting == BINARY_CLASSIFICATION

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BundleManifest":
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Bundle uses manifest schema version {version}, this mini-xspec "
                f"reads version {SCHEMA_VERSION}."
            )
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(
                f"Manifest has unexpected field(s): {sorted(unknown)}. "
                "A newer mini-xspec may be needed for this bundle."
            )
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
        }


def read_manifest(bundle_dir: Path) -> BundleManifest:
    """Read and validate `manifest.json` of `bundle_dir`."""
    path = Path(bundle_dir) / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"`{path}` not found; `{bundle_dir}` is not a mini-xspec bundle."
        )
    with open(path) as fh:
        return BundleManifest.from_dict(json.load(fh))


def write_manifest(bundle_dir: Path, manifest: BundleManifest) -> Path:
    """Write `manifest.json` into `bundle_dir`."""
    path = Path(bundle_dir) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(manifest.to_dict(), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path


def read_arrays(bundle_dir: Path) -> Dict[str, np.ndarray]:
    """Read `arrays.npz`, or return an empty mapping if the bundle has none."""
    path = Path(bundle_dir) / ARRAYS_NAME
    if not path.is_file():
        return {}
    # No pickled objects: SMILES are stored as a numpy unicode array, so the
    # archive can be read without enabling pickle.
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_arrays(bundle_dir: Path, arrays: Dict[str, np.ndarray]) -> Optional[Path]:
    """Write `arrays.npz` into `bundle_dir`, or nothing if there are no arrays."""
    if not arrays:
        return None
    path = Path(bundle_dir) / ARRAYS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path
