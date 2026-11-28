"""Feature scaling rebuilt from exported parameters.

The training pipeline fits a `StandardScaler`, on its own or wrapped so it only
touches the trailing descriptor columns. Bundles export that scaler's `mean_`
and `scale_` arrays rather than pickling the estimator, so a bundle carries no
scikit-learn pickle at all and survives scikit-learn upgrades.

The arithmetic below reproduces `StandardScaler.transform` exactly, including
its dtype behaviour: float32 and float64 inputs keep their precision, anything
else is promoted to float64.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# The dtypes `sklearn.utils.check_array(..., dtype=FLOAT_DTYPES)` preserves.
_FLOAT_DTYPES = (np.float64, np.float32, np.float16)


class Scaler:
    """Standardize columns `start:` of a feature matrix.

    With `start = 0` this is a plain `StandardScaler`; with `start > 0` it is the
    tail scaler the pipeline uses for featurizers whose leading columns are
    fingerprint bits that must not be scaled.
    """

    def __init__(
        self,
        mean: Optional[np.ndarray],
        scale: Optional[np.ndarray],
        start: int = 0,
    ):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float64)
        self.start = int(start)

    @property
    def n_scaled_features(self) -> int:
        for array in (self.mean, self.scale):
            if array is not None:
                return int(array.shape[0])
        return 0

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return `X` with its trailing columns standardized."""
        head, tail = X[:, : self.start], X[:, self.start :]
        expected = self.n_scaled_features
        if expected and tail.shape[1] != expected:
            raise ValueError(
                f"Scaler expects {expected} columns from index {self.start}, "
                f"got {tail.shape[1]}. The featurizer and the scaler disagree, "
                "which means the bundle is inconsistent."
            )

        # `check_array(copy=True, dtype=FLOAT_DTYPES)` semantics.
        dtype = tail.dtype if tail.dtype in _FLOAT_DTYPES else np.float64
        tail = np.array(tail, dtype=dtype, copy=True)
        if self.mean is not None:
            tail -= self.mean
        if self.scale is not None:
            tail /= self.scale

        if self.start == 0:
            return tail
        return np.hstack([head, tail])

    def to_spec(self) -> Dict[str, Any]:
        return {"start": self.start}


def scaler_from_arrays(
    spec: Optional[Dict[str, Any]], arrays: Dict[str, np.ndarray]
) -> Optional[Scaler]:
    """Build the scaler a bundle's `scaler` spec and parameter arrays describe."""
    if spec is None:
        return None
    return Scaler(
        mean=arrays.get("scaler_mean"),
        scale=arrays.get("scaler_scale"),
        start=int(spec.get("start", 0)),
    )
