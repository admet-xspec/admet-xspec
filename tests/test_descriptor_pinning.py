"""The descriptor featurizers must not follow whatever RDKit happens to offer.

`PropertyFeaturizer` used to iterate `Descriptors._descList` at call time. That list
grows between RDKit releases, so the number and order of its features depended on the
installed version: a model trained under one release read shifted columns under another,
with nothing raising. Both descriptor featurizers are now fixed to a named list.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from admet_xspec.data.featurizer import (
    _MAPLIGHT_DESCRIPTORS,
    _PROPERTY_DESCRIPTORS,
    MapLightFeaturizer,
    PropertyEcfpFeaturizer,
    PropertyFeaturizer,
    _resolve_descriptors,
)

PINNED_LISTS = {
    "property": _PROPERTY_DESCRIPTORS,
    "maplight": _MAPLIGHT_DESCRIPTORS,
}


@pytest.mark.parametrize("name,descriptors", PINNED_LISTS.items())
def test_every_pinned_descriptor_exists_in_this_rdkit(name, descriptors):
    """The invariant that matters: nothing pinned may be missing.

    RDKit *adding* descriptors is fine and deliberately ignored, so models keep
    the columns they were trained on. RDKit *removing* one is not: it would make
    the featurizer unable to reproduce its own training features.
    """
    available = {descriptor_name for descriptor_name, _ in Descriptors._descList}
    missing = sorted(set(descriptors) - available)
    assert not missing, (
        f"the {name} descriptor list names {len(missing)} descriptor(s) this RDKit "
        f"does not provide: {missing}. Models using it cannot be reproduced here."
    )


@pytest.mark.parametrize("name,descriptors", PINNED_LISTS.items())
def test_pinned_descriptors_are_unique(name, descriptors):
    assert len(set(descriptors)) == len(descriptors), f"{name} list has duplicates"


def test_resolve_descriptors_rejects_an_unknown_name():
    with pytest.raises(RuntimeError, match="does not provide"):
        _resolve_descriptors(("MolWt", "NotARealDescriptor"))


def test_resolve_descriptors_keeps_the_requested_order():
    forward = _resolve_descriptors(("MolWt", "TPSA"))
    reverse = _resolve_descriptors(("TPSA", "MolWt"))
    assert [f.__name__ for f in forward] == [f.__name__ for f in reverse][::-1]


def test_property_featurizer_width_follows_the_pinned_list():
    features = PropertyFeaturizer().featurize(["CCO", "c1ccccc1"])
    assert features.shape == (2, len(_PROPERTY_DESCRIPTORS))


def test_property_featurizer_column_order_follows_the_pinned_list():
    """A named descriptor must land in the column its position in the list implies."""
    features = PropertyFeaturizer().featurize(["CCO"])
    molecule = Chem.MolFromSmiles("CCO")
    functions = dict(Descriptors._descList)
    for name in ("MolWt", "TPSA", "NumHDonors", "MolLogP"):
        column = _PROPERTY_DESCRIPTORS.index(name)
        assert features[0, column] == pytest.approx(functions[name](molecule), rel=1e-6)


def test_maplight_width_follows_the_pinned_list():
    featurizer = MapLightFeaturizer(morgan_n_bits=64, avalon_n_bits=64)
    features = featurizer.featurize(["CCO"])
    assert features.shape[1] == 64 + 64 + 315 + len(_MAPLIGHT_DESCRIPTORS)


def test_property_ecfp_puts_descriptors_after_the_fingerprint():
    featurizer = PropertyEcfpFeaturizer(n_bits=128)
    features = featurizer.featurize(["CCO"])
    assert features.shape == (1, 128 + len(_PROPERTY_DESCRIPTORS))
    # The scaler must standardize exactly the descriptor tail.
    assert featurizer.make_scaler().start == 128


def test_descriptor_featurizers_are_deterministic():
    featurizer = PropertyFeaturizer()
    np.testing.assert_array_equal(
        featurizer.featurize(["CCO", "c1ccccc1O"]),
        featurizer.featurize(["CCO", "c1ccccc1O"]),
    )


def test_property_featurizer_cache_key_is_stable():
    """The key names existing cache directories; changing it orphans trained models."""
    assert PropertyFeaturizer().get_cache_key() == "prop_featurizer_fd69b"
    assert MapLightFeaturizer().get_cache_key() == "maplight_featurizer_2d9ee"
