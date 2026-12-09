"""The class a consuming project imports: load a bundle, predict for SMILES."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from .bundle import (
    ESTIMATOR_NAME,
    REFERENCE_NAME,
    BundleManifest,
    read_arrays,
    read_manifest,
)
from .domain import (
    SUPPORT_COL,
    SUPPORT_DECILE_COL,
    NEAREST_COL,
    SCORE_COL,
    TanimotoKnnDomain,
    domain_from_bundle,
)
from .environment import format_version_differences
from .featurizers import Featurizer, featurizer_from_spec
from .scaling import Scaler, scaler_from_arrays
from .standardize import standardize_many

logger = logging.getLogger(__name__)

SMILES_COL = "smiles"
CLEAN_SMILES_COL = "smiles_clean"
ERROR_COL = "error"


class VerificationError(RuntimeError):
    """A bundle did not reproduce the predictions recorded when it was exported."""


class Predictor:
    """One trained ADMET-XSpec model, loaded from a bundle directory.

    Predicting never raises on bad input: molecules RDKit cannot standardize get
    an empty prediction and a reason in the `error` column, matching how the
    training repository's inference pipeline treats them.
    """

    def __init__(
        self,
        manifest: BundleManifest,
        estimator: Any,
        featurizer: Featurizer,
        scaler: Optional[Scaler] = None,
        domain: Optional[TanimotoKnnDomain] = None,
        bundle_dir: Optional[Path] = None,
    ):
        self.manifest = manifest
        self.estimator = estimator
        self.featurizer = featurizer
        self.scaler = scaler
        self.domain = domain
        self.bundle_dir = bundle_dir

    # --- construction ---

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        n_threads: Optional[int] = None,
        verify: bool = True,
        with_domain: bool = True,
    ) -> "Predictor":
        """Load the bundle in `bundle_dir`.

        Args:
            bundle_dir: Directory holding `manifest.json` and `estimator.joblib`.
            n_threads: Thread budget for the estimator, where it has one. Set it
                to 1 inside a request handler or a worker pool; the default
                leaves whatever the estimator was saved with.
            verify: Re-predict the bundle's reference molecules and refuse to
                load if the numbers have moved. On by default: a library version
                that changes predictions does not announce itself, and a wrong
                prediction is worse than a failed load. Costs one prediction
                over a few dozen molecules. Turn it off only once an environment
                is known good, for instance after verifying at startup.
            with_domain: Load the applicability domain, if the bundle has one.
                Turning it off saves its reference fingerprints' memory.
        """
        bundle_dir = Path(bundle_dir)
        manifest = read_manifest(bundle_dir)
        arrays = read_arrays(bundle_dir)

        estimator_path = bundle_dir / ESTIMATOR_NAME
        if not estimator_path.is_file():
            raise FileNotFoundError(f"`{estimator_path}` not found.")
        estimator = joblib.load(estimator_path)

        domain_spec = manifest.applicability_domain if with_domain else None
        predictor = cls(
            manifest=manifest,
            estimator=estimator,
            featurizer=featurizer_from_spec(manifest.featurizer),
            scaler=scaler_from_arrays(manifest.scaler, arrays),
            domain=domain_from_bundle(domain_spec, arrays),
            bundle_dir=bundle_dir,
        )
        if n_threads is not None:
            predictor.set_n_threads(n_threads)
        if verify:
            predictor.verify()
        return predictor

    # --- properties ---

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def task(self) -> str:
        """Name of the predicted endpoint; also the prediction's column name."""
        return self.manifest.task

    @property
    def is_classifier(self) -> bool:
        return self.manifest.is_classifier

    @property
    def featurizer_key(self) -> str:
        """Identity of the feature pipeline, for sharing work across predictors."""
        return json.dumps(self.manifest.featurizer, sort_keys=True)

    @property
    def expected_sources(self) -> Optional[List[str]]:
        """Source labels an attributed model accepts, or None if it is not attributed."""
        if not self.manifest.attributed or self.manifest.endpoint_ohe_map is None:
            return None
        return sorted(self.manifest.endpoint_ohe_map)

    def set_n_threads(self, n_threads: int) -> None:
        """Limit the estimator's native parallelism, where it has a thread parameter."""
        param = self.manifest.thread_param
        if param is None:
            return
        try:
            self.estimator.set_params(**{param: n_threads})
        except Exception as exc:  # pragma: no cover - estimator-specific
            logger.warning(
                "Could not set `%s=%s` on %s: %s",
                param,
                n_threads,
                type(self.estimator).__name__,
                exc,
            )

    # --- prediction ---

    def predict(
        self,
        smiles: Sequence[str],
        source: Optional[str] = None,
        standardize: bool = True,
    ) -> pd.DataFrame:
        """Predict for `smiles` and return one row per input, in input order.

        Args:
            smiles: Raw SMILES. They are standardized exactly as during training
                unless `standardize` is off, which is only correct when the
                caller already applied `standardize_smiles`.
            source: Source label for an attributed model. Optional when the model
                knows exactly one source.

        Returns:
            A frame with `smiles`, `smiles_clean`, the prediction under
            `self.task`, `<task>_class` for classifiers, the applicability-domain
            columns when the bundle has a domain, and `error`.
        """
        frame, valid, valid_smiles = _input_frame(smiles, standardize)
        features = self.featurize(valid_smiles) if valid_smiles else None
        self._write_predictions(frame, valid, features, source)
        if self.domain is not None:
            bits = self.domain.fingerprint(valid_smiles) if valid_smiles else None
            self._write_domain(frame, valid, bits)
        return frame

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        """Return raw, unscaled features for already standardized SMILES."""
        return np.asarray(self.featurizer.featurize(list(smiles)))

    def predict_from_features(
        self, features: np.ndarray, source: Optional[str] = None
    ) -> np.ndarray:
        """Predict from raw features produced by a featurizer of this bundle's kind.

        Applies this model's own scaler and endpoint encoding, so several models
        sharing a featurizer can reuse one feature matrix.
        """
        X = features
        if self.scaler is not None:
            X = self.scaler.transform(X)
        if self.manifest.attributed:
            X = np.hstack([X, self._endpoint_features(len(X), source)])
        X = np.asarray(X, dtype=np.float32)

        n_nan = int(np.isnan(X).sum())
        n_inf = int(np.isinf(X).sum())
        if n_nan or n_inf:
            logger.warning(
                "Input contains %d NaN(s) and %d infinite value(s). Replacing with 0.",
                n_nan,
                n_inf,
            )
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        expected = self.manifest.n_features_in
        if expected is not None and X.shape[1] != expected:
            raise ValueError(
                f"Model `{self.name}` expects {expected} features, got {X.shape[1]}. "
                "The featurizer and the estimator disagree, which means the "
                "bundle is inconsistent or was built with a different RDKit."
            )

        if hasattr(self.estimator, "predict_proba"):
            proba = self.estimator.predict_proba(X)
            proba = np.asarray(proba)
            preds = (
                proba[:, 1]
                if proba.ndim == 2 and proba.shape[1] >= 2
                else proba.ravel()
            )
        else:
            preds = self.estimator.predict(X)
        return np.asarray(preds, dtype=float)

    def classify(self, scores: np.ndarray) -> np.ndarray:
        """Turn classifier scores into hard labels with the bundle's threshold."""
        return np.asarray(scores) > self.manifest.class_threshold

    # --- verification ---

    def reference_molecules(self) -> Optional[pd.DataFrame]:
        """Return the bundle's reference predictions, or None if it has none."""
        if self.bundle_dir is None:
            return None
        path = self.bundle_dir / REFERENCE_NAME
        if not path.is_file():
            return None
        return pd.read_csv(path)

    def verify(self, rtol: float = 1e-5, atol: float = 1e-6) -> pd.DataFrame:
        """Re-predict the bundle's reference molecules and compare.

        Raises:
            VerificationError: if any prediction differs beyond the tolerance,
                which means this environment does not reproduce the numbers the
                model was exported with. Investigate before trusting any output.
        """
        reference = self.reference_molecules()
        if reference is None or reference.empty:
            raise VerificationError(
                f"Bundle `{self.name}` has no `{REFERENCE_NAME}`, so it cannot be "
                "verified. Re-export it with a newer ADMET-XSpec."
            )

        source = reference["source"].iloc[0] if "source" in reference else None
        got = self.predict(reference[SMILES_COL].tolist(), source=source)

        expected_values = reference["prediction"].to_numpy(dtype=float)
        actual_values = got[self.task].to_numpy(dtype=float)
        close = np.isclose(actual_values, expected_values, rtol=rtol, atol=atol)
        close |= np.isnan(actual_values) & np.isnan(expected_values)

        report = pd.DataFrame(
            {
                SMILES_COL: reference[SMILES_COL],
                "expected": expected_values,
                "actual": actual_values,
                "matches": close,
            }
        )
        if not close.all():
            worst = report.loc[~close].head(5)
            raise VerificationError(
                f"Bundle `{self.name}` does not reproduce its reference "
                f"predictions in this environment: {int((~close).sum())} of "
                f"{len(close)} molecules differ.\n\n"
                f"{worst.to_string(index=False)}\n\n"
                f"{format_version_differences(self.manifest.environment)}\n\n"
                "Predictions from this bundle are not trustworthy here. Align "
                "the libraries above, or re-export the bundle from a training "
                "environment that matches this one."
            )
        return report

    # --- internals ---

    def _write_predictions(
        self,
        frame: pd.DataFrame,
        valid: np.ndarray,
        features: Optional[np.ndarray],
        source: Optional[str],
    ) -> None:
        """Add the prediction column, and the class column for classifiers."""
        frame[self.task] = np.nan
        if self.is_classifier:
            frame[f"{self.task}_class"] = pd.Series(
                pd.NA, index=frame.index, dtype="boolean"
            )
        if features is None or len(features) == 0:
            return

        preds = self.predict_from_features(features, source=source)
        if len(preds) != int(valid.sum()):
            raise RuntimeError(
                f"Prediction length mismatch: {len(preds)} predictions for "
                f"{int(valid.sum())} molecules."
            )
        frame.loc[valid, self.task] = preds
        if self.is_classifier:
            frame.loc[valid, f"{self.task}_class"] = self.classify(preds)

    def _write_domain(
        self, frame: pd.DataFrame, valid: np.ndarray, bits: Optional[np.ndarray]
    ) -> None:
        """Add the applicability-domain columns, prefixed with the task name."""
        score_col = f"{self.task}_{SCORE_COL}"
        support_col = f"{self.task}_{SUPPORT_COL}"
        decile_col = f"{self.task}_{SUPPORT_DECILE_COL}"
        nearest_col = f"{self.task}_{NEAREST_COL}"
        frame[score_col] = np.nan
        if self.domain.has_support:
            frame[support_col] = np.nan
            # Nullable, so a molecule that could not be scored stays empty rather
            # than taking a decile that would read as a real one.
            frame[decile_col] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
        frame[nearest_col] = pd.Series(None, index=frame.index, dtype=object)
        if bits is None or len(bits) == 0:
            return

        scores = self.domain.score_from_fingerprints(bits)
        frame.loc[valid, score_col] = scores[SCORE_COL]
        if self.domain.has_support:
            frame.loc[valid, support_col] = scores[SUPPORT_COL]
            frame.loc[valid, decile_col] = scores[SUPPORT_DECILE_COL]
        frame.loc[valid, nearest_col] = scores[NEAREST_COL]

    def _endpoint_features(self, n_rows: int, source: Optional[str]) -> np.ndarray:
        """Return the one-hot endpoint block an attributed model expects."""
        ohe_map = self.manifest.endpoint_ohe_map or {}
        if not ohe_map:
            raise ValueError(
                f"Model `{self.name}` is attributed but its bundle carries no "
                "endpoint map; re-export it."
            )
        if source is None:
            if len(ohe_map) > 1:
                raise ValueError(
                    f"Model `{self.name}` was trained on several sources "
                    f"{sorted(ohe_map)}; pass `source=` to say which one to "
                    "predict for."
                )
            source = next(iter(ohe_map))
        if source not in ohe_map:
            raise ValueError(
                f"Unknown source `{source}` for model `{self.name}`. "
                f"Known sources: {sorted(ohe_map)}."
            )
        return np.tile(np.asarray(ohe_map[source], dtype=np.float32), (n_rows, 1))

    def __repr__(self) -> str:
        kind = "classifier" if self.is_classifier else "regressor"
        domain = "with AD" if self.domain is not None else "no AD"
        return f"<Predictor {self.name!r} {kind} task={self.task!r} {domain}>"


class PredictorSet:
    """Several bundles predicting for the same molecules.

    Featurization dominates the cost of a prediction, so models sharing a
    featurizer are fed one matrix instead of recomputing it each. The same is
    done for applicability-domain fingerprints.
    """

    def __init__(self, predictors: Iterable[Predictor]):
        self.predictors = list(predictors)
        if not self.predictors:
            raise ValueError("A PredictorSet needs at least one predictor.")
        duplicates = _duplicates([p.task for p in self.predictors])
        if duplicates:
            raise ValueError(
                f"Predictors share the task name(s) {duplicates}, so their output "
                "columns would collide. Load them separately."
            )

    @classmethod
    def from_bundles(
        cls,
        bundle_dirs: Iterable[str | Path],
        n_threads: Optional[int] = None,
        verify: bool = True,
        with_domain: bool = True,
    ) -> "PredictorSet":
        """Load each of `bundle_dirs`."""
        return cls(
            Predictor.from_bundle(
                d, n_threads=n_threads, verify=verify, with_domain=with_domain
            )
            for d in bundle_dirs
        )

    @classmethod
    def from_directory(
        cls,
        root: str | Path,
        n_threads: Optional[int] = None,
        verify: bool = True,
        with_domain: bool = True,
    ) -> "PredictorSet":
        """Load every bundle directly inside `root`."""
        root = Path(root)
        bundles = sorted(p.parent for p in root.glob("*/manifest.json"))
        if not bundles:
            raise FileNotFoundError(f"No bundles found in `{root}`.")
        return cls.from_bundles(
            bundles, n_threads=n_threads, verify=verify, with_domain=with_domain
        )

    @property
    def tasks(self) -> List[str]:
        return [p.task for p in self.predictors]

    def verify(self, rtol: float = 1e-5, atol: float = 1e-6) -> None:
        """Verify every bundle, reporting all failures rather than only the first."""
        failures = []
        for predictor in self.predictors:
            try:
                predictor.verify(rtol=rtol, atol=atol)
            except VerificationError as exc:
                failures.append(str(exc))
        if failures:
            raise VerificationError("\n\n".join(failures))

    def predict(
        self,
        smiles: Sequence[str],
        sources: Optional[Dict[str, str]] = None,
        standardize: bool = True,
    ) -> pd.DataFrame:
        """Predict every endpoint for `smiles`, one row per input molecule.

        Args:
            sources: Source label per task, for attributed models.
        """
        sources = sources or {}
        frame, valid, valid_smiles = _input_frame(smiles, standardize)

        feature_cache: Dict[str, np.ndarray] = {}
        fingerprint_cache: Dict[str, np.ndarray] = {}
        for predictor in self.predictors:
            features = None
            if valid_smiles:
                key = predictor.featurizer_key
                if key not in feature_cache:
                    feature_cache[key] = predictor.featurize(valid_smiles)
                features = feature_cache[key]
            predictor._write_predictions(
                frame, valid, features, sources.get(predictor.task)
            )
            if predictor.domain is not None:
                bits = None
                if valid_smiles:
                    key = json.dumps(
                        predictor.manifest.applicability_domain["featurizer"],
                        sort_keys=True,
                    )
                    if key not in fingerprint_cache:
                        fingerprint_cache[key] = predictor.domain.fingerprint(
                            valid_smiles
                        )
                    bits = fingerprint_cache[key]
                predictor._write_domain(frame, valid, bits)
        return frame

    def __len__(self) -> int:
        return len(self.predictors)

    def __iter__(self):
        return iter(self.predictors)

    def __repr__(self) -> str:
        return f"<PredictorSet {len(self.predictors)} models: {', '.join(self.tasks)}>"


def _input_frame(
    smiles: Sequence[str], standardize: bool
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Return the output frame seeded with the inputs, the valid mask and its SMILES.

    Molecules RDKit cannot standardize keep their row, with a reason in `error`
    and no prediction, matching how the training repository treats them.
    """
    smiles = list(smiles)
    clean = standardize_many(smiles) if standardize else list(smiles)

    frame = pd.DataFrame({SMILES_COL: smiles, CLEAN_SMILES_COL: clean})
    frame[ERROR_COL] = np.where(
        frame[CLEAN_SMILES_COL].isna(), "invalid or unparseable SMILES", None
    )
    valid = frame[CLEAN_SMILES_COL].notna().to_numpy()

    n_invalid = int((~valid).sum())
    if n_invalid:
        logger.warning(
            "%d of %d input SMILES could not be standardized; "
            "their predictions are left empty.",
            n_invalid,
            len(smiles),
        )
    return frame, valid, frame.loc[valid, CLEAN_SMILES_COL].tolist()


def _duplicates(values: Sequence[str]) -> List[str]:
    seen, repeated = set(), []
    for value in values:
        if value in seen and value not in repeated:
            repeated.append(value)
        seen.add(value)
    return repeated
