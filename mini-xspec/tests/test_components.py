"""Standardization, scaling, featurizers and the applicability domain."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from mini_xspec.domain import TanimotoKnnDomain
from mini_xspec.environment import compare_versions, installed_versions
from mini_xspec.featurizers import featurizer_from_spec
from mini_xspec.scaling import Scaler
from mini_xspec.standardize import standardize_many, standardize_smiles


# --- standardization ---


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("CCO", "CCO"),
        ("OCC", "CCO"),  # canonicalized
        ("c1ccccc1O", "Oc1ccccc1"),
        ("[Na+].[Cl-].CC(=O)Oc1ccccc1C(=O)[O-]", "CC(=O)Oc1ccccc1C(=O)O"),
        ("CC[NH3+]", "CCN"),  # neutralized
        ("[O-]c1ccccc1", "Oc1ccccc1"),
    ],
)
def test_standardize_smiles(raw, expected):
    assert standardize_smiles(raw) == expected


@pytest.mark.parametrize("raw", ["", "not a molecule", None, 42, "C(C", "[Xx]"])
def test_unstandardizable_input_yields_none(raw):
    assert standardize_smiles(raw) is None


def test_standardize_is_idempotent():
    once = standardize_smiles("[Na+].[Cl-].CC(=O)Oc1ccccc1C(=O)[O-]")
    assert standardize_smiles(once) == once


def test_a_molecule_that_is_entirely_a_salt_is_dropped():
    """Acetic acid is on RDKit's salt list, so nothing survives stripping.

    This matches the training pipeline exactly, which is why it is pinned here:
    such compounds were dropped from training and get no prediction now.
    """
    assert standardize_smiles("CC(=O)O") is None
    assert standardize_smiles("Cl") is None


def test_standardize_many_keeps_position():
    assert standardize_many(["CCO", "junk", "OCC"]) == ["CCO", None, "CCO"]


def test_salt_stripping_can_be_disabled():
    assert standardize_smiles("CC(=O)O", remove_salt=False) == "CC(=O)O"


# --- scaling ---


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaler_matches_sklearn_exactly(dtype):
    rng = np.random.default_rng(0)
    train = rng.normal(5, 3, size=(50, 8))
    test = rng.normal(5, 3, size=(7, 8)).astype(dtype)

    reference = StandardScaler().fit(train)
    ours = Scaler(mean=reference.mean_, scale=reference.scale_)

    np.testing.assert_array_equal(ours.transform(test), reference.transform(test))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tail_scaler_leaves_leading_columns_untouched(dtype):
    rng = np.random.default_rng(1)
    train = rng.normal(5, 3, size=(50, 10))
    test = rng.normal(5, 3, size=(6, 10)).astype(dtype)
    start = 4

    reference = StandardScaler().fit(train[:, start:])
    ours = Scaler(mean=reference.mean_, scale=reference.scale_, start=start)
    result = ours.transform(test)

    np.testing.assert_array_equal(result[:, :start], test[:, :start])
    np.testing.assert_array_equal(
        result[:, start:], reference.transform(test[:, start:])
    )


def test_scaler_preserves_float32_precision():
    """Matching sklearn's dtype behaviour keeps predictions bit-identical."""
    scaler = Scaler(mean=np.zeros(3), scale=np.ones(3))
    assert scaler.transform(np.ones((2, 3), dtype=np.float32)).dtype == np.float32
    assert scaler.transform(np.ones((2, 3), dtype=np.int64)).dtype == np.float64


def test_scaler_rejects_a_width_mismatch():
    scaler = Scaler(mean=np.zeros(5), scale=np.ones(5))
    with pytest.raises(ValueError, match="expects 5 columns"):
        scaler.transform(np.ones((2, 3)))


# --- featurizers ---


@pytest.mark.parametrize(
    "spec,width",
    [
        ({"kind": "ecfp", "radius": 2, "n_bits": 64, "count": False}, 64),
        ({"kind": "ecfp", "radius": 3, "n_bits": 32, "count": True}, 32),
        ({"kind": "maccs"}, 167),
    ],
)
def test_featurizer_width(spec, width):
    featurizer = featurizer_from_spec(spec)
    features = featurizer.featurize(["CCO", "c1ccccc1"])
    assert features.shape == (2, width) == (2, featurizer.n_features)


def test_featurizer_is_deterministic():
    featurizer = featurizer_from_spec({"kind": "maccs"})
    first = featurizer.featurize(["CCO", "c1ccccc1O"])
    second = featurizer.featurize(["CCO", "c1ccccc1O"])
    np.testing.assert_array_equal(first, second)


def test_descriptor_featurizer_refuses_unknown_descriptor_names():
    """A missing descriptor would shift every later column, so it must raise."""
    with pytest.raises(RuntimeError, match="does not provide"):
        featurizer_from_spec(
            {"kind": "property", "descriptors": ["MolWt", "NotARealDescriptor"]}
        )


def test_descriptor_featurizer_respects_the_recorded_order():
    forward = featurizer_from_spec(
        {"kind": "property", "descriptors": ["MolWt", "TPSA"]}
    )
    reverse = featurizer_from_spec(
        {"kind": "property", "descriptors": ["TPSA", "MolWt"]}
    )
    np.testing.assert_array_equal(
        forward.featurize(["CCO"]), reverse.featurize(["CCO"])[:, ::-1]
    )


def test_featurizer_rejects_unparseable_smiles():
    featurizer = featurizer_from_spec({"kind": "maccs"})
    with pytest.raises(ValueError, match="failed to parse"):
        featurizer.featurize(["CCO", "not a molecule"])


def test_unknown_featurizer_kind_lists_the_known_ones():
    with pytest.raises(ValueError, match="Known:"):
        featurizer_from_spec({"kind": "nonexistent"})


# --- applicability domain ---


def _domain(k: int = 3, threshold: float = 0.2) -> TanimotoKnnDomain:
    featurizer = featurizer_from_spec({"kind": "ecfp", "radius": 2, "n_bits": 256})
    reference_smiles = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1"]
    bits = featurizer.featurize(reference_smiles) > 0
    return TanimotoKnnDomain(
        featurizer=featurizer,
        reference_bits=np.packbits(bits, axis=1),
        reference_counts=bits.sum(axis=1).astype(np.float32),
        reference_smiles=np.array(reference_smiles, dtype=str),
        n_bits=256,
        k=k,
        threshold=threshold,
    )


def test_domain_scores_similar_molecules_higher():
    domain = _domain()
    scores = domain.score(["CCCCCO", "C1CC1N2C=C(C(=O)C3=CC=CC=C32)C(=O)O"])
    assert scores["ad_similarity"][0] > scores["ad_similarity"][1]


def test_domain_reports_the_nearest_reference_molecule():
    domain = _domain()
    scores = domain.score(["CCO"])
    assert scores["ad_nearest_smiles"][0] == "CCO"
    assert scores["ad_similarity"][0] > 0


def test_domain_flags_membership_against_the_threshold():
    domain = _domain(threshold=0.99)
    assert not domain.score(["CCCCCCCCCCCC"])["ad_in_domain"][0]
    domain = _domain(threshold=0.0)
    assert domain.score(["CCCCCCCCCCCC"])["ad_in_domain"][0]


def test_domain_handles_an_empty_batch():
    scores = _domain().score([])
    assert len(scores["ad_similarity"]) == 0


def test_domain_rejects_a_fingerprint_width_mismatch():
    domain = _domain()
    domain.n_bits = 128
    with pytest.raises(ValueError, match="bits"):
        domain.score(["CCO"])


def test_domain_chunking_does_not_change_scores():
    reference = _domain().score(["CCO", "CCCO", "c1ccccc1", "CCCCCCCC"])
    chunked = _domain()
    chunked.chunk_size = 2
    chunked_scores = chunked.score(["CCO", "CCCO", "c1ccccc1", "CCCCCCCC"])
    np.testing.assert_array_equal(
        reference["ad_similarity"], chunked_scores["ad_similarity"]
    )


# --- environment ---


def test_installed_versions_reports_the_relevant_libraries():
    versions = installed_versions()
    assert "rdkit" in versions and "numpy" in versions and "python" in versions


def test_compare_versions_finds_differences():
    differences = compare_versions({"rdkit": "1900.01.1", "numpy": "0.0.1"})
    assert {name for name, _, _ in differences} == {"rdkit", "numpy"}


def test_compare_versions_is_quiet_when_everything_matches():
    assert compare_versions(installed_versions()) == []


def test_compare_versions_ignores_the_training_package():
    """ADMET-XSpec is deliberately absent here, so its version is not a difference."""
    assert compare_versions({"admet_xspec": "1.1.0"}) == []
