"""Fixtures building bundles without ADMET-XSpec, which is not installed here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from mini_xspec.featurizers import featurizer_from_spec
from mini_xspec.standardize import standardize_many

TRAIN_SMILES = [
    "CCO",
    "CCCO",
    "CCCCO",
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "Clc1ccccc1",
    "CCC(=O)O",
    "CCCC(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "C1CCCCC1",
    "c1ccncc1",
    "CCN(CC)CC",
    "CCOCC",
    "CC(C)O",
    "OCC(O)CO",
    "NCCO",
    "CCBr",
    "CCCCCCCC",
    "N[C@@H](C)C(=O)O",
    "COc1ccccc1",
    "CSc1ccccc1",
    "c1ccc2ccccc2c1",
]

MACCS_SPEC = {"kind": "maccs"}
ECFP_SPEC = {"kind": "ecfp", "radius": 2, "n_bits": 128, "count": False}


def _write_bundle(
    directory: Path,
    estimator: Any,
    featurizer_spec: Dict[str, Any],
    task: str,
    task_setting: str,
    reference: pd.DataFrame,
    scaler: Optional[Dict[str, Any]] = None,
    arrays: Optional[Dict[str, np.ndarray]] = None,
    **manifest_overrides: Any,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "name": directory.name,
        "task": task,
        "task_setting": task_setting,
        "featurizer": featurizer_spec,
        "scaler": scaler,
        "estimator_class": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
        "class_threshold": 0.5,
        "attributed": False,
        "endpoint_ohe_map": None,
        "thread_param": None,
        "n_features_in": int(getattr(estimator, "n_features_in_", 0)) or None,
        "applicability_domain": None,
        "provenance": {},
        "environment": {"python": "3.11.0", "rdkit": "1900.01.1", "numpy": "0.0.1"},
        "training": {},
        "metrics": {},
    }
    manifest.update(manifest_overrides)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    joblib.dump(estimator, directory / "estimator.joblib")
    reference.to_csv(directory / "reference.csv", index=False)
    if arrays:
        np.savez_compressed(directory / "arrays.npz", **arrays)
    return directory


def _fit(estimator, featurizer_spec: Dict[str, Any], classification: bool):
    smiles = [s for s in standardize_many(TRAIN_SMILES) if s is not None]
    X = featurizer_from_spec(featurizer_spec).featurize(smiles).astype(np.float32)
    y = np.array([len(s) for s in smiles], dtype=float)
    if classification:
        y = (y > np.median(y)).astype(int)
    estimator.fit(X, y)
    return estimator, smiles


def make_bundle(
    directory: Path,
    featurizer_spec: Dict[str, Any] = MACCS_SPEC,
    task: str = "demo_endpoint",
    classification: bool = False,
    **manifest_overrides: Any,
) -> Path:
    """Build a working bundle, with reference predictions that match it."""
    estimator = (
        LogisticRegression(max_iter=1000) if classification else LinearRegression()
    )
    estimator, smiles = _fit(estimator, featurizer_spec, classification)

    X = featurizer_from_spec(featurizer_spec).featurize(smiles).astype(np.float32)
    if classification:
        predictions = estimator.predict_proba(X)[:, 1]
    else:
        predictions = estimator.predict(X)
    reference = pd.DataFrame({"smiles": smiles, "prediction": predictions})

    return _write_bundle(
        directory,
        estimator,
        featurizer_spec,
        task=task,
        task_setting="binary_classification" if classification else "regression",
        reference=reference,
        **manifest_overrides,
    )


@pytest.fixture
def bundle(tmp_path) -> Path:
    return make_bundle(tmp_path / "demo")


@pytest.fixture
def classifier_bundle(tmp_path) -> Path:
    return make_bundle(tmp_path / "demo_clf", classification=True)


@pytest.fixture
def forest_bundle(tmp_path) -> Path:
    """A bundle whose estimator has a thread parameter."""
    estimator = RandomForestRegressor(n_estimators=5, random_state=0)
    estimator, smiles = _fit(estimator, MACCS_SPEC, classification=False)
    X = featurizer_from_spec(MACCS_SPEC).featurize(smiles).astype(np.float32)
    reference = pd.DataFrame({"smiles": smiles, "prediction": estimator.predict(X)})
    return _write_bundle(
        tmp_path / "forest",
        estimator,
        MACCS_SPEC,
        task="forest_endpoint",
        task_setting="regression",
        reference=reference,
        thread_param="n_jobs",
    )
