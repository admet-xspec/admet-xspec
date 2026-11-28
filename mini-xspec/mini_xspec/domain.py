"""Applicability domain scoring.

Only scoring lives here: a domain is fitted once in the training repository and
exported into the bundle as packed reference fingerprints plus a threshold.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .featurizers import Featurizer, featurizer_from_spec

SCORE_COL = "ad_similarity"
IN_DOMAIN_COL = "ad_in_domain"
SUPPORT_COL = "ad_support"
NEAREST_COL = "ad_nearest_smiles"


class TanimotoKnnDomain:
    """Mean Tanimoto similarity to the `k` most similar reference molecules.

    A molecule is in the domain when that score reaches `threshold`, which the
    training repository set from the reference molecules' own leave-one-out
    scores.

    `support_grid` re-expresses the same similarity on a 0-1 scale: the fraction
    of reference molecules a query is at least as well supported as. The grid holds
    the similarity at each of `linspace(0, 100, len(grid))` percentiles of the
    reference distribution, and `ad_support >= threshold_percentile / 100` is
    exactly `ad_in_domain`. Bundles exported before the score existed carry no
    grid; those report no `ad_support` rather than a guessed one.
    """

    kind = "tanimoto_knn"

    def __init__(
        self,
        featurizer: Featurizer,
        reference_bits: np.ndarray,
        reference_counts: np.ndarray,
        reference_smiles: np.ndarray,
        n_bits: int,
        k: int,
        threshold: float,
        support_grid: Optional[Sequence[float]] = None,
        threshold_percentile: float = 5.0,
        chunk_size: int = 2048,
    ):
        self.featurizer = featurizer
        self.reference_bits = reference_bits
        self.reference_counts = reference_counts.astype(np.float32)
        self.reference_smiles = np.asarray(reference_smiles, dtype=object)
        self.n_bits = int(n_bits)
        self.k = int(k)
        self.threshold = float(threshold)
        self.threshold_percentile = float(threshold_percentile)
        self.support_grid = (
            None if support_grid is None else np.asarray(support_grid, dtype=float)
        )
        if self.support_grid is not None:
            if self.support_grid.ndim != 1 or len(self.support_grid) < 2:
                raise ValueError("`support_grid` must hold at least two knots.")
            if not np.all(np.diff(self.support_grid) >= 0):
                raise ValueError("`support_grid` must be non-decreasing.")
        self.chunk_size = int(chunk_size)

    @property
    def has_support(self) -> bool:
        return self.support_grid is not None

    def support(self, scores: np.ndarray) -> np.ndarray:
        """Return the 0-1 applicability score of each similarity."""
        if self.support_grid is None:
            raise ValueError(
                "This bundle's applicability domain carries no support grid. "
                "Re-export it from a training repository that records one."
            )
        scores = np.asarray(scores, dtype=float)
        percentiles = np.linspace(0.0, 100.0, len(self.support_grid)) / 100.0
        values = np.interp(scores, self.support_grid, percentiles)
        # Keep `ad_support >= threshold_percentile / 100` and `ad_in_domain` the
        # same molecules, whatever ties in the grid do to the interpolation.
        cut = self.threshold_percentile / 100.0
        values = np.where(
            scores >= self.threshold,
            np.maximum(values, cut),
            np.minimum(values, np.nextafter(cut, 0.0)),
        )
        return np.clip(values, 0.0, 1.0)

    @property
    def n_reference_molecules(self) -> int:
        return len(self.reference_smiles)

    def fingerprint(self, smiles: Sequence[str]) -> np.ndarray:
        """Return the boolean fingerprint matrix this domain compares against."""
        return np.asarray(self.featurizer.featurize(list(smiles))) > 0

    def score(self, smiles: Sequence[str]) -> Dict[str, np.ndarray]:
        """Return the similarity score, in-domain flag and nearest reference SMILES."""
        if len(smiles) == 0:
            return self.score_from_fingerprints(np.empty((0, self.n_bits), dtype=bool))
        return self.score_from_fingerprints(self.fingerprint(smiles))

    def score_from_fingerprints(self, bits: np.ndarray) -> Dict[str, np.ndarray]:
        """Score molecules whose fingerprints are already computed.

        Lets a `PredictorSet` fingerprint each molecule once and share the result
        across every model whose domain uses the same featurizer.
        """
        if len(bits) == 0:
            empty = {
                SCORE_COL: np.empty(0, dtype=float),
                IN_DOMAIN_COL: np.empty(0, dtype=bool),
                NEAREST_COL: np.empty(0, dtype=object),
            }
            if self.has_support:
                empty[SUPPORT_COL] = np.empty(0, dtype=float)
            return empty
        if bits.shape[1] != self.n_bits:
            raise ValueError(
                f"Fingerprints have {bits.shape[1]} bits, the reference set "
                f"{self.n_bits}."
            )
        similarities, indices = self._knn(bits)
        scores = similarities.mean(axis=1)
        result = {
            SCORE_COL: scores.astype(float),
            IN_DOMAIN_COL: scores >= self.threshold,
            NEAREST_COL: self.reference_smiles[indices[:, 0]],
        }
        if self.has_support:
            result[SUPPORT_COL] = self.support(scores)
        return result

    def _knn(self, query_bits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return the `k` highest similarities to the reference set and their indices.

        Both are sorted by decreasing similarity. The reference fingerprints are
        unpacked one block at a time, so memory stays bounded by `chunk_size`.
        """
        k, step = self.k, self.chunk_size
        n_reference = len(self.reference_bits)
        all_similarities, all_indices = [], []
        for q_start in range(0, len(query_bits), step):
            query = query_bits[q_start : q_start + step].astype(np.float32)
            query_counts = query.sum(axis=1)
            best = np.full((len(query), 0), -np.inf, dtype=np.float32)
            best_indices = np.zeros((len(query), 0), dtype=np.int64)
            for r_start in range(0, n_reference, step):
                reference = np.unpackbits(
                    self.reference_bits[r_start : r_start + step],
                    axis=1,
                    count=self.n_bits,
                ).astype(np.float32)
                intersection = query @ reference.T
                union = (
                    query_counts[:, None]
                    + self.reference_counts[r_start : r_start + step][None, :]
                    - intersection
                )
                similarities = np.divide(
                    intersection,
                    union,
                    out=np.zeros_like(intersection),
                    where=union > 0,
                )
                candidates = np.hstack([best, similarities])
                candidate_indices = np.hstack(
                    [
                        best_indices,
                        np.broadcast_to(
                            np.arange(r_start, r_start + len(reference)),
                            similarities.shape,
                        ),
                    ]
                )
                n_keep = min(k, candidates.shape[1])
                keep = np.argpartition(-candidates, n_keep - 1, axis=1)[:, :n_keep]
                best = np.take_along_axis(candidates, keep, axis=1)
                best_indices = np.take_along_axis(candidate_indices, keep, axis=1)

            order = np.argsort(-best, axis=1, kind="stable")
            all_similarities.append(np.take_along_axis(best, order, axis=1))
            all_indices.append(np.take_along_axis(best_indices, order, axis=1))
        return np.vstack(all_similarities), np.vstack(all_indices)


def domain_from_bundle(
    spec: Optional[Dict[str, Any]], arrays: Dict[str, np.ndarray]
) -> Optional[TanimotoKnnDomain]:
    """Build the applicability domain a bundle describes, or None if it has none."""
    if spec is None:
        return None
    kind = spec.get("kind")
    if kind != TanimotoKnnDomain.kind:
        raise ValueError(
            f"Unknown applicability domain kind `{kind}`. "
            "A newer mini-xspec may be needed for this bundle."
        )
    return TanimotoKnnDomain(
        featurizer=featurizer_from_spec(spec["featurizer"]),
        reference_bits=arrays["domain_reference_bits"],
        reference_counts=arrays["domain_reference_counts"],
        reference_smiles=arrays["domain_reference_smiles"],
        n_bits=spec["n_bits"],
        k=spec["k"],
        threshold=spec["threshold"],
        support_grid=arrays.get("domain_support_grid"),
        threshold_percentile=spec.get("threshold_percentile", 5.0),
        chunk_size=spec.get("chunk_size", 2048),
    )
