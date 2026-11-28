"""SMILES standardization.

This must stay byte-identical to `admet_xspec.utils.get_clean_smiles`: models are
trained on standardized SMILES, so applying a different standardization at
inference silently shifts every prediction. Nothing checks that automatically, so
change the two together; a bundle's reference predictions are what catches a drift,
and only once the bundle is loaded.
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
from rdkit.Chem.SaltRemover import SaltRemover

RDLogger.DisableLog("rdApp.*")

logger = logging.getLogger(__name__)

_UNCHARGER = Uncharger()
_SALT_REMOVER = SaltRemover()


def standardize_smiles(smiles: str, remove_salt: bool = True) -> Optional[str]:
    """Strip salts, neutralize charges and return canonical SMILES.

    Returns:
        Canonical SMILES with at least one atom, or None if the input is not a
        string, cannot be parsed, has no atoms (before or after salt stripping),
        or RDKit fails unexpectedly.
    """
    if not isinstance(smiles, str):
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        if remove_salt:
            stripped = _SALT_REMOVER.StripMol(mol)
            if stripped is not None:
                mol = stripped
            mol = _UNCHARGER.uncharge(mol)
            # Keep the largest fragment.
            mol_fragments = Chem.GetMolFrags(mol, asMols=True)
            if len(mol_fragments) > 0:
                mol = max(mol_fragments, key=lambda x: x.GetNumAtoms())

        # "" parses to a zero-atom Mol, so this is needed even without salt removal.
        if mol.GetNumAtoms() == 0:
            return None

        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True) or None

    except Exception:
        logger.warning("standardize_smiles failed for input %r", smiles, exc_info=True)
        return None


def standardize_many(
    smiles: Iterable[str], remove_salt: bool = True
) -> List[Optional[str]]:
    """Standardize each SMILES, keeping position; unparseable entries become None."""
    return [standardize_smiles(s, remove_salt=remove_salt) for s in smiles]
