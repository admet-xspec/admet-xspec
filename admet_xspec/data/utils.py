import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.DataStructs import ExplicitBitVect

from admet_xspec.data.featurizer import EcfpFeaturizer, FeaturizerBase


def get_label_counts(df: pd.DataFrame, column_name="source") -> dict:
    """Return the number of rows per unique value of `column_name`."""
    return {
        name: len(df[df[column_name] == name]) for name in df[column_name].unique()
    }


class TanimotoCalculator:
    """Compute Tanimoto distances between query molecules and a reference set.

    Defaults to 2048-bit ECFP4; any `FeaturizerBase` producing binary vectors works.
    """

    def __init__(
        self,
        smiles_list: List[str],
        featurizer: FeaturizerBase | None = None,
    ):
        if featurizer is None:
            logging.warning(
                "No featurizer object provided to the constructor of "
                "TanimotoCalculator, defaulting to 2048-bit ECFP4."
            )
            featurizer = EcfpFeaturizer(n_bits=2048, radius=2)
        self.featurizer = featurizer
        self.smiles_list = smiles_list
        self.fingerprints = self._to_bitvects(featurizer.featurize(smiles_list))

    def min_distances(self, queries: List[str]) -> List[Optional[float]]:
        """Return each query's distance to the closest reference molecule.

        A query the featurizer cannot handle yields `None`; callers must handle it.
        """
        # One call for the whole batch: a disk-cached featurizer rewrites its cache
        # file on every `featurize`, so featurizing per query made the cost of a
        # filtering pass quadratic in the cache size.
        try:
            fingerprints = self._to_bitvects(self.featurizer.featurize(queries))
        except Exception:
            logging.debug(
                "Batch featurization failed; falling back to one query at a time."
            )
            return [self._min_distance(query) for query in queries]
        return [self._nearest_distance(fp) for fp in fingerprints]

    def _min_distance(self, query: str) -> Optional[float]:
        """Return one query's distance to the reference set, or None if it fails."""
        try:
            return self._nearest_distance(
                self._to_bitvects(self.featurizer.featurize([query]))[0]
            )
        except Exception:
            logging.debug(
                f"Failed to query Tanimoto for {query}, "
                "adding None and expecting the caller to handle it"
            )
            return None

    def _nearest_distance(self, query_fp: ExplicitBitVect) -> float:
        """Return the Tanimoto distance from `query_fp` to the closest reference."""
        similarities = DataStructs.BulkTanimotoSimilarity(query_fp, self.fingerprints)
        return 1.0 - float(max(similarities))

    @staticmethod
    def _to_bitvects(fingerprints: np.ndarray) -> List[ExplicitBitVect]:
        """Convert numpy fingerprints to `ExplicitBitVect`s (nonzero -> on bit)."""
        bitvects = []
        for fingerprint in fingerprints:
            bitvect = DataStructs.ExplicitBitVect(len(fingerprint))
            bitvect.SetBitsFromList(np.where(fingerprint > 0)[0].tolist())
            bitvects.append(bitvect)
        return bitvects
