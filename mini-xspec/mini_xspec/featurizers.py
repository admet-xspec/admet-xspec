"""Featurizers rebuilt from a bundle's declarative spec.

Bundles store *how* to featurize (a JSON spec), never a pickled featurizer
object. That keeps every bundle free of first-party module paths and of the
pickle-compatibility problems that come with them.

Descriptor-based featurizers carry the exact descriptor name list captured at
export time. RDKit's `Descriptors._descList` grows between releases, so
computing "all descriptors" at inference would silently change the width and
order of the feature matrix; naming them pins both.
"""

from __future__ import annotations

import abc
import logging
from typing import Any, Dict, List, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Avalon.pyAvalonTools import GetAvalonCountFP
from rdkit.Chem import Descriptors, MACCSkeys, rdReducedGraphs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

logger = logging.getLogger(__name__)

# Length of the ErG fingerprint, fixed by RDKit.
_ERG_SIZE = 315


def _descriptor_funcs(names: Sequence[str]) -> List[Any]:
    """Return the RDKit descriptor callables for `names`, in order.

    Raises if this RDKit build does not provide one of them, which is the whole
    point: a silently missing descriptor would shift every later column.
    """
    available = dict(Descriptors._descList)
    missing = [name for name in names if name not in available]
    if missing:
        raise RuntimeError(
            f"This RDKit build ({Chem.rdBase.rdkitVersion}) does not provide "
            f"{len(missing)} descriptor(s) the bundle was built with: {missing[:10]}. "
            "Install an RDKit version that has them, or re-export the bundle."
        )
    return [available[name] for name in names]


class Featurizer(abc.ABC):
    """Turns standardized SMILES into a feature matrix."""

    kind: str = ""

    @abc.abstractmethod
    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        """Return one feature row per SMILES."""

    @property
    @abc.abstractmethod
    def n_features(self) -> int:
        """Width of the matrix `featurize` returns."""

    @staticmethod
    def _to_mols(smiles: Sequence[str]) -> List[Chem.Mol]:
        """Parse SMILES, raising if any fails.

        Callers pass SMILES already standardized by `standardize_smiles`, which
        only returns strings RDKit itself produced, so a failure here means the
        input bypassed standardization.
        """
        mols = [Chem.MolFromSmiles(smi) for smi in smiles]
        failed = [smi for smi, mol in zip(smiles, mols) if mol is None]
        if failed:
            raise ValueError(
                f"RDKit failed to parse {len(failed)} SMILES: {failed[:10]}"
            )
        return mols


class EcfpFeaturizer(Featurizer):
    """Morgan/ECFP fingerprint, as bits or counts."""

    kind = "ecfp"

    def __init__(self, radius: int = 2, n_bits: int = 2048, count: bool = False):
        self.radius = radius
        self.n_bits = n_bits
        self.count = count
        self._generator = GetMorganGenerator(radius=radius, fpSize=n_bits)

    @property
    def n_features(self) -> int:
        return self.n_bits

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        mols = self._to_mols(smiles)
        if self.count:
            fps = [self._generator.GetCountFingerprintAsNumPy(mol) for mol in mols]
        else:
            fps = [self._generator.GetFingerprintAsNumPy(mol) for mol in mols]
        return np.stack(fps)


class PropertyFeaturizer(Featurizer):
    """RDKit descriptors, in the exact order recorded in the bundle."""

    kind = "property"

    def __init__(self, descriptors: Sequence[str]):
        self.descriptors = list(descriptors)
        self._funcs = _descriptor_funcs(self.descriptors)

    @property
    def n_features(self) -> int:
        return len(self.descriptors)

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        mols = [Chem.MolFromSmiles(smi) for smi in smiles]
        rows = np.array(
            [self._compute(mol) for mol in mols],
            dtype=np.float64,
        )
        # A failed descriptor is zero-filled before the cast, matching the
        # `fillna(0)` the training pipeline applies to its descriptor frame.
        rows = np.nan_to_num(rows, nan=0.0, posinf=np.inf, neginf=-np.inf)
        features = rows.astype(np.float32)
        return _zero_nonfinite(features, self.kind)

    def _compute(self, mol) -> np.ndarray:
        values = []
        for func in self._funcs:
            try:
                values.append(func(mol))
            except Exception:
                values.append(np.nan)
        return np.array(values, dtype=np.float64)


class MaccsFeaturizer(Featurizer):
    """166 MACCS keys plus RDKit's unused leading bit."""

    kind = "maccs"

    @property
    def n_features(self) -> int:
        return 167

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        mols = self._to_mols(smiles)
        return np.array([np.array(MACCSkeys.GenMACCSKeys(mol)) for mol in mols])


class KlekotaRothFeaturizer(Featurizer):
    """Presence bits of the Klekota-Roth substructures carried by the bundle."""

    kind = "klekota_roth"

    def __init__(self, keys: Sequence[str]):
        self.keys = list(keys)
        self._key_mols = [Chem.MolFromSmarts(key) for key in self.keys]
        bad = [k for k, m in zip(self.keys, self._key_mols) if m is None]
        if bad:
            raise RuntimeError(
                f"RDKit could not parse {len(bad)} Klekota-Roth SMARTS keys: {bad[:5]}"
            )

    @property
    def n_features(self) -> int:
        return len(self.keys)

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        mols = self._to_mols(smiles)
        return np.array(
            [
                [int(mol.HasSubstructMatch(key)) for key in self._key_mols]
                for mol in mols
            ]
        )


class PropertyEcfpFeaturizer(Featurizer):
    """ECFP columns followed by descriptor columns."""

    kind = "property_ecfp"

    def __init__(
        self,
        radius: int,
        n_bits: int,
        count: bool,
        descriptors: Sequence[str],
    ):
        self.ecfp = EcfpFeaturizer(radius=radius, n_bits=n_bits, count=count)
        self.properties = PropertyFeaturizer(descriptors)

    @property
    def n_features(self) -> int:
        return self.ecfp.n_features + self.properties.n_features

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        return np.hstack(
            (self.ecfp.featurize(smiles), self.properties.featurize(smiles))
        )


class MapLightFeaturizer(Featurizer):
    """Morgan counts, Avalon counts, ErG and the recorded RDKit descriptors.

    Paper: https://arxiv.org/abs/2310.00174
    """

    kind = "maplight"

    def __init__(
        self,
        morgan_radius: int,
        morgan_n_bits: int,
        avalon_n_bits: int,
        descriptors: Sequence[str],
    ):
        self.morgan_radius = morgan_radius
        self.morgan_n_bits = morgan_n_bits
        self.avalon_n_bits = avalon_n_bits
        self.descriptors = list(descriptors)
        self._funcs = _descriptor_funcs(self.descriptors)
        self._morgan = GetMorganGenerator(radius=morgan_radius, fpSize=morgan_n_bits)

    @property
    def n_fingerprint_features(self) -> int:
        """Number of leading fingerprint columns, which precede the descriptors."""
        return self.morgan_n_bits + self.avalon_n_bits + _ERG_SIZE

    @property
    def n_features(self) -> int:
        return self.n_fingerprint_features + len(self.descriptors)

    def featurize(self, smiles: Sequence[str]) -> np.ndarray:
        mols = self._to_mols(smiles)
        # float32 cast can overflow large descriptors (e.g. Ipc) to inf.
        features = np.array(
            [self._molecule_features(mol) for mol in mols], dtype=np.float32
        )
        return _zero_nonfinite(features, self.kind)

    def _molecule_features(self, mol: Chem.Mol) -> np.ndarray:
        avalon = np.zeros((self.avalon_n_bits,))
        DataStructs.ConvertToNumpyArray(
            GetAvalonCountFP(mol, nBits=self.avalon_n_bits), avalon
        )
        return np.concatenate(
            [
                self._morgan.GetCountFingerprintAsNumPy(mol),
                avalon,
                rdReducedGraphs.GetErGFingerprint(mol),
                self._compute_descriptors(mol),
            ]
        )

    def _compute_descriptors(self, mol: Chem.Mol) -> np.ndarray:
        values = []
        for func in self._funcs:
            try:
                values.append(func(mol))
            except Exception:
                values.append(np.nan)
        return np.array(values, dtype=np.float64)


def _zero_nonfinite(features: np.ndarray, kind: str) -> np.ndarray:
    """Replace NaN and infinities with zeros, warning when any were present."""
    n_nan = int(np.isnan(features).sum())
    n_inf = int(np.isinf(features).sum())
    if n_nan or n_inf:
        logger.warning(
            "%s: found %d NaN(s) and %d infinite value(s) in features; "
            "replacing with zeros.",
            kind,
            n_nan,
            n_inf,
        )
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


_FEATURIZERS = {
    cls.kind: cls
    for cls in (
        EcfpFeaturizer,
        PropertyFeaturizer,
        MaccsFeaturizer,
        KlekotaRothFeaturizer,
        PropertyEcfpFeaturizer,
        MapLightFeaturizer,
    )
}


def featurizer_from_spec(spec: Dict[str, Any]) -> Featurizer:
    """Build the featurizer a bundle's `featurizer` spec describes."""
    spec = dict(spec)
    kind = spec.pop("kind", None)
    if kind not in _FEATURIZERS:
        raise ValueError(
            f"Unknown featurizer kind `{kind}`. Known: {sorted(_FEATURIZERS)}. "
            "A newer mini-xspec may be needed for this bundle."
        )
    return _FEATURIZERS[kind](**spec)
