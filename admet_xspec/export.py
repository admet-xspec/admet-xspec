"""Export a trained model as a mini-xspec bundle.

A bundle is the portable form of a model: everything needed to predict, and
nothing that ties the result to this repository. In particular the estimator is
written on its own, so the pickle inside a bundle references only scikit-learn,
LightGBM or XGBoost classes. The feature pipeline, the scaler parameters and the
applicability domain are written as data instead of pickled objects.

See `mini-xspec/README.md` for the format and `scripts/export_bundle.py` for the
command line wrapper.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from rdkit.Chem import rdBase
from sklearn.preprocessing import StandardScaler

from admet_xspec.data.applicability_domain import (
    ApplicabilityDomainBase,
    TanimotoKnnDomain,
)
from admet_xspec.data.featurizer import (
    EcfpFeaturizer,
    FeaturizerBase,
    KlekotaRothFeaturizer,
    MaccsFeaturizer,
    MapLightFeaturizer,
    PropertyEcfpFeaturizer,
    PropertyFeaturizer,
    _MAPLIGHT_DESCRIPTORS,
    _PROPERTY_DESCRIPTORS,
    _TailScaler,
)
from admet_xspec.data.data_interface import DataInterface
from admet_xspec.predictor.predictor_base import BinaryClassifierBase, PredictorBase
from admet_xspec.utils import get_clean_smiles, parse_project_version

SCHEMA_VERSION = 1

MANIFEST_NAME = "manifest.json"
ESTIMATOR_NAME = "estimator.joblib"
ARRAYS_NAME = "arrays.npz"
REFERENCE_NAME = "reference.csv"

# Molecules used to pin a bundle's numerical behaviour. Small, diverse, and drawn
# from well-known drugs so the list is easy to eyeball: if a bundle stops
# reproducing these, something in the environment changed the features or the
# estimator. Callers can pass their own.
DEFAULT_REFERENCE_SMILES = (
    "CCO",
    "c1ccccc1",
    "c1ccc(O)cc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CN1CCC[C@H]1c1cccnc1",
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc12",
    "CC(=O)Nc1ccc(O)cc1",
    "OC(=O)c1ccccc1O",
    "CCCCCCCCCCCCCCCC(=O)O",
    "c1ccc2c(c1)ccc1ccccc12",
    "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
    "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CC(C)(C)NC[C@H](O)c1ccc(O)c(CO)c1",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "FC(F)(F)c1cccc(c1)N1CCN(CCCCOc2ccc(cc2)C(=O)N)CC1",
    "CC1=C(C(=O)Nc2ccccc2)S(=O)(=O)CCO1",
    "[Na+].[Cl-].CC(=O)Oc1ccccc1C(=O)[O-]",
    "C1CC1N2C=C(C(=O)C3=CC(=C(C=C32)N4CCNCC4)F)C(=O)O",
)

_REFERENCE_SOURCE_COL = "source"

logger = logging.getLogger(__name__)


class ExportError(RuntimeError):
    """A model cannot be represented as a bundle."""


# --- featurizer specs ---


def _maplight_descriptor_names() -> List[str]:
    """Return the descriptor names `MapLightFeaturizer` is fixed to."""
    return list(_MAPLIGHT_DESCRIPTORS)


def _property_descriptor_names() -> List[str]:
    """Return the descriptor names `PropertyFeaturizer` is fixed to.

    Both lists are recorded in the bundle rather than assumed, so mini-xspec
    computes the same columns in the same order and refuses to load on an RDKit
    that cannot provide them.
    """
    return list(_PROPERTY_DESCRIPTORS)


def featurizer_spec(featurizer: FeaturizerBase) -> Dict[str, Any]:
    """Describe `featurizer` as the JSON spec a bundle carries."""
    if isinstance(featurizer, MapLightFeaturizer):
        return {
            "kind": "maplight",
            "morgan_radius": featurizer.morgan_radius,
            "morgan_n_bits": featurizer.morgan_n_bits,
            "avalon_n_bits": featurizer.avalon_n_bits,
            "descriptors": _maplight_descriptor_names(),
        }
    # Checked before `EcfpFeaturizer`/`PropertyFeaturizer`, which it composes.
    if isinstance(featurizer, PropertyEcfpFeaturizer):
        return {
            "kind": "property_ecfp",
            "radius": featurizer.ecfp.radius,
            "n_bits": featurizer.ecfp.n_bits,
            "count": featurizer.ecfp.count,
            "descriptors": _property_descriptor_names(),
        }
    if isinstance(featurizer, EcfpFeaturizer):
        return {
            "kind": "ecfp",
            "radius": featurizer.radius,
            "n_bits": featurizer.n_bits,
            "count": featurizer.count,
        }
    if isinstance(featurizer, PropertyFeaturizer):
        return {"kind": "property", "descriptors": _property_descriptor_names()}
    if isinstance(featurizer, MaccsFeaturizer):
        return {"kind": "maccs"}
    if isinstance(featurizer, KlekotaRothFeaturizer):
        raise ExportError(
            "Klekota-Roth models need their SMARTS keys embedded in the bundle, "
            "which this exporter does not do yet."
        )
    raise ExportError(
        f"Featurizer `{type(featurizer).__name__}` has no bundle representation."
    )


# --- scaler parameters ---


def scaler_spec(scaler: Any) -> tuple[Optional[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Return the bundle spec and parameter arrays of a fitted feature scaler.

    The scaler is never pickled: only `mean_` and `scale_` leave this repository,
    so a bundle holds no scikit-learn transformer and cannot break on a
    scikit-learn upgrade.
    """
    if scaler is None:
        return None, {}

    start = 0
    inner = scaler
    if isinstance(scaler, _TailScaler):
        start = int(scaler.start)
        inner = getattr(scaler, "scaler_", None)
        if inner is None:
            raise ExportError(
                "Tail scaler is not fitted; the model was saved before its scaler was fit."
            )
    if not isinstance(inner, StandardScaler):
        raise ExportError(
            f"Scaler `{type(inner).__name__}` has no bundle representation; "
            "only StandardScaler, alone or wrapped in a tail scaler, is supported."
        )

    arrays: Dict[str, np.ndarray] = {}
    if getattr(inner, "mean_", None) is not None:
        arrays["scaler_mean"] = np.asarray(inner.mean_, dtype=np.float64)
    if getattr(inner, "scale_", None) is not None:
        arrays["scaler_scale"] = np.asarray(inner.scale_, dtype=np.float64)
    if not arrays:
        raise ExportError("Scaler is not fitted; it has neither `mean_` nor `scale_`.")
    return {"start": start}, arrays


# --- applicability domain ---


def domain_spec(
    domain: ApplicabilityDomainBase,
) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Return the bundle spec and reference arrays of a fitted domain."""
    if not isinstance(domain, TanimotoKnnDomain):
        raise ExportError(
            f"Applicability domain `{type(domain).__name__}` has no bundle "
            "representation."
        )
    if not domain.is_fitted:
        raise ExportError("Applicability domain is not fitted.")

    spec = {
        "kind": "tanimoto_knn",
        "featurizer": featurizer_spec(domain.featurizer),
        "n_bits": int(domain.n_bits_),
        "k": int(domain.k_),
        "threshold": float(domain.threshold_),
        "threshold_percentile": float(domain.threshold_percentile),
        "chunk_size": int(domain.chunk_size),
        "n_reference_molecules": int(len(domain.reference_smiles_)),
        # Knot count of the continuous score's grid; the percentiles themselves are
        # `linspace(0, 100, n)`, so only the similarity values need storing.
        "support_grid_size": int(len(domain._support_grid())),
    }
    arrays = {
        "domain_reference_bits": np.asarray(domain.reference_bits_, dtype=np.uint8),
        "domain_reference_counts": np.asarray(
            domain.reference_counts_, dtype=np.float32
        ),
        # A unicode array, not an object array, so the archive reads back without
        # enabling pickle.
        "domain_reference_smiles": np.asarray(domain.reference_smiles_, dtype=str),
        "domain_support_grid": np.asarray(domain._support_grid(), dtype=np.float64),
    }
    return spec, arrays


# --- environment provenance ---


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_versions() -> Dict[str, str]:
    """Record the libraries whose version can change a prediction."""
    versions = {
        "python": platform.python_version(),
        "rdkit": rdBase.rdkitVersion,
        "admet_xspec": parse_project_version(),
    }
    for package in ("numpy", "scipy", "scikit-learn", "lightgbm", "xgboost", "joblib"):
        version = _package_version(package)
        if version is not None:
            versions[package] = version
    return versions


# --- the exporter ---


def _estimator_class_path(estimator: Any) -> str:
    cls = type(estimator)
    return f"{cls.__module__}.{cls.__qualname__}"


def _task_setting(predictor: PredictorBase) -> str:
    return (
        "binary_classification"
        if isinstance(predictor, BinaryClassifierBase)
        else "regression"
    )


def _reference_frame(
    predictor: PredictorBase,
    reference_smiles: Sequence[str],
    domain: Optional[ApplicabilityDomainBase],
) -> pd.DataFrame:
    """Predict the reference molecules, to be stored for later verification."""
    clean = [get_clean_smiles(smi) for smi in reference_smiles]
    usable = [(raw, c) for raw, c in zip(reference_smiles, clean) if c is not None]
    if not usable:
        raise ExportError("No reference molecule survived SMILES standardization.")
    raw_smiles = [raw for raw, _ in usable]
    clean_smiles = [c for _, c in usable]

    frame = pd.DataFrame({"smiles": clean_smiles})
    source = None
    if predictor.is_attributed and predictor.endpoint_ohe_map:
        source = sorted(predictor.endpoint_ohe_map)[0]
        frame[_REFERENCE_SOURCE_COL] = source

    predictions = np.asarray(predictor.predict(frame), dtype=float)
    reference = pd.DataFrame({"smiles": raw_smiles, "prediction": predictions})
    if source is not None:
        reference[_REFERENCE_SOURCE_COL] = source
    if domain is not None:
        scores = domain.score(clean_smiles)
        reference["ad_similarity"] = scores[domain.score_col].to_numpy()
    return reference


def export_bundle(
    predictor: PredictorBase,
    out_dir: str | Path,
    name: str,
    domain: Optional[ApplicabilityDomainBase] = None,
    provenance: Optional[Dict[str, Any]] = None,
    training: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    reference_smiles: Sequence[str] = DEFAULT_REFERENCE_SMILES,
    compress: int = 3,
    overwrite: bool = False,
) -> Path:
    """Write `predictor` to `out_dir` as a mini-xspec bundle and return its path.

    The bundle is assembled in a temporary directory and moved into place, so a
    failed export never leaves a half-written bundle behind.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"`{out_dir}` exists. Pass `overwrite=True` to replace it."
            )
        if not out_dir.is_dir():
            raise NotADirectoryError(f"`{out_dir}` exists and is not a directory.")

    estimator = getattr(predictor, "model", None)
    if estimator is None:
        raise ExportError(f"Predictor `{name}` is not trained; it has no estimator.")
    featurizer = predictor.get_featurizer()
    if featurizer is None:
        raise ExportError(f"Predictor `{name}` has no featurizer.")
    # New molecules rarely repeat, so caching them would only grow the cache file.
    featurizer.disable_cache()
    predictor.set_column_ids("smiles", "source", "y")

    spec_featurizer = featurizer_spec(featurizer)
    spec_scaler, arrays = scaler_spec(getattr(predictor, "feature_scaler", None))
    if domain is not None:
        spec_domain, domain_arrays = domain_spec(domain)
        arrays.update(domain_arrays)
    else:
        spec_domain = None

    reference = _reference_frame(predictor, reference_smiles, domain)

    endpoint_ohe_map = None
    if predictor.is_attributed:
        if not predictor.endpoint_ohe_map:
            raise ExportError(
                f"Predictor `{name}` is attributed but carries no endpoint map."
            )
        endpoint_ohe_map = {
            str(source): [float(v) for v in vector]
            for source, vector in predictor.endpoint_ohe_map.items()
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "task": predictor.task,
        "task_setting": _task_setting(predictor),
        "featurizer": spec_featurizer,
        "scaler": spec_scaler,
        "estimator_class": _estimator_class_path(estimator),
        "class_threshold": float(getattr(predictor, "class_threshold", 0.5)),
        "attributed": bool(predictor.is_attributed),
        "endpoint_ohe_map": endpoint_ohe_map,
        "thread_param": getattr(predictor, "thread_param", None),
        "n_features_in": _n_features_in(estimator),
        "applicability_domain": spec_domain,
        "provenance": {
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "predictor": predictor.name,
            "featurizer": featurizer.name,
            **(provenance or {}),
        },
        "environment": environment_versions(),
        "training": training or {},
        "metrics": metrics or {},
    }

    # Staged next to the destination so the final move is a rename on the same
    # filesystem, and so a crash leaves the existing bundle untouched.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bundle-", dir=out_dir.parent))
    try:
        with open(staging / MANIFEST_NAME, "w") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
        joblib.dump(estimator, staging / ESTIMATOR_NAME, compress=compress)
        if arrays:
            np.savez_compressed(staging / ARRAYS_NAME, **arrays)
        reference.to_csv(staging / REFERENCE_NAME, index=False)

        if out_dir.exists():
            shutil.rmtree(out_dir)
        staging.replace(out_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*")) / 1e6
    logger.info(f"Exported bundle `{name}` to `{out_dir}` ({size_mb:.1f} MB).")
    return out_dir


def _n_features_in(estimator: Any) -> Optional[int]:
    """Return the estimator's input width, where it records one."""
    for attribute in ("n_features_in_", "n_features_"):
        value = getattr(estimator, attribute, None)
        if value is not None:
            return int(value)
    return None


def export_cached_model(
    data_interface: DataInterface,
    model_cache_key: str,
    data_cache_key: str,
    out_dir: str | Path,
    name: Optional[str] = None,
    refit: bool = True,
    domain_cache_key: Optional[str] = None,
    reference_smiles: Sequence[str] = DEFAULT_REFERENCE_SMILES,
    compress: int = 3,
    overwrite: bool = False,
) -> Path:
    """Export a model from this repository's cache, with its domain and metadata."""
    predictor = data_interface.unpickle_model(
        model_cache_key=model_cache_key,
        data_cache_key=data_cache_key,
        refit=refit,
    )
    if not isinstance(predictor, PredictorBase):
        raise ExportError(
            f"Cached object is not a PredictorBase: {type(predictor).__name__}"
        )

    domain = None
    if domain_cache_key:
        if not data_interface.check_domain_exists(
            data_cache_key, domain_cache_key, refit
        ):
            raise ExportError(
                f"Applicability domain `{domain_cache_key}` of split "
                f"`{data_cache_key}` is not fitted. Run `applicability_domain.py` "
                "first, or export without a domain."
            )
        domain = data_interface.load_domain(data_cache_key, domain_cache_key, refit)

    metadata = _safe_yaml(
        data_interface.models_dir
        / model_cache_key
        / data_cache_key
        / data_interface.model_metadata_filename
    )
    metrics = _safe_yaml(
        data_interface.models_dir
        / model_cache_key
        / data_cache_key
        / data_interface.model_metrics_filename
    )

    return export_bundle(
        predictor=predictor,
        out_dir=out_dir,
        name=name or f"{model_cache_key}__{data_cache_key}",
        domain=domain,
        provenance={
            "model_cache_key": model_cache_key,
            "data_cache_key": data_cache_key,
            "refit": refit,
            "source_model_file": (
                data_interface.model_refit_filename
                if refit
                else data_interface.model_filename
            ),
        },
        training=metadata,
        metrics=metrics,
        reference_smiles=reference_smiles,
        compress=compress,
        overwrite=overwrite,
    )


def _safe_yaml(path: Path) -> Dict[str, Any]:
    """Read a YAML side file, returning {} when it is missing or unreadable."""
    import yaml

    try:
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except (FileNotFoundError, OSError, yaml.YAMLError):
        return {}
