"""Standardization, scaling, featurizers and the applicability domain."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from mini_xspec.domain import TanimotoKnnDomain, support_decile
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


def _support_grid(lo: float = 0.0, hi: float = 1.0, n: int = 1001):
    """A linear grid, so support is a predictable function of similarity."""
    return np.linspace(lo, hi, n)


def _domain(k: int = 3, threshold: float = 0.2, support_grid=None,
            threshold_percentile: float = 5.0) -> TanimotoKnnDomain:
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
        support_grid=support_grid,
        threshold_percentile=threshold_percentile,
    )


# --- continuous applicability score ---


def _fitted_grid(percentile: float = 5.0, n: int = 1001, seed: int = 0):
    """Build a grid the way the training side does, from a score distribution.

    Returns the grid and the threshold its knot is pinned to, so tests exercise the
    real construction rather than a hand-made curve.
    """
    rng = np.random.default_rng(seed)
    loo = rng.beta(2.0, 2.0, 4000).astype(np.float32)
    threshold = float(np.percentile(loo, percentile))
    grid = np.percentile(loo, np.linspace(0.0, 100.0, n)).astype(float)
    grid[int(round(percentile / 100.0 * (n - 1)))] = threshold
    return np.maximum.accumulate(grid), threshold


def test_domain_without_a_grid_reports_no_support():
    domain = _domain()
    assert not domain.has_support
    assert "ad_support" not in domain.score(["CCO"])


def test_support_is_reported_when_the_bundle_has_a_grid():
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)
    values = domain.score(["CCO", "CCCCCCCCCCCC"])["ad_support"]
    assert values.dtype.kind == "f"
    assert ((values >= 0.0) & (values <= 1.0)).all()


def test_support_spans_the_unit_interval():
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)
    assert domain.support(np.array([-1.0, 2.0])).tolist() == [0.0, 1.0]
    assert domain.support(np.array([grid[0], grid[-1]])).tolist() == [0.0, 1.0]


def test_support_is_monotone_in_similarity():
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)
    assert np.all(np.diff(domain.support(np.linspace(0.0, 1.0, 500))) >= 0)


def test_support_tracks_the_percentile_it_claims_to_report():
    """`ad_support` must be the fraction of reference molecules scoring no higher."""
    rng = np.random.default_rng(0)
    loo = rng.beta(2.0, 2.0, 4000).astype(np.float32)
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)

    probes = np.quantile(loo, [0.1, 0.3, 0.5, 0.7, 0.9])
    empirical = np.array([(loo <= value).mean() for value in probes])
    np.testing.assert_allclose(domain.support(probes), empirical, atol=0.01)


def test_support_cutoff_is_exactly_the_similarity_threshold():
    """The threshold is the one knot pinned to an exact value; ties must not move it."""
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)
    probes = np.concatenate(
        [
            np.linspace(0.0, 1.0, 5000),
            np.array(
                [
                    threshold,
                    np.nextafter(threshold, 0.0),
                    np.nextafter(threshold, 1.0),
                ]
            ),
        ]
    )
    np.testing.assert_array_equal(
        domain.support(probes) >= 0.05, probes >= domain.threshold
    )


def test_support_at_the_threshold_is_the_threshold_percentile():
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)
    assert domain.support(np.array([threshold]))[0] == 0.05


def test_ties_in_the_grid_do_not_break_the_cutoff():
    """Duplicate molecules collapse many knots onto one similarity value."""
    grid, threshold = _fitted_grid()
    grid[600:] = grid[600]
    grid = np.maximum.accumulate(grid)
    domain = _domain(threshold=threshold, support_grid=grid)
    probes = np.linspace(0.0, 1.0, 3000)
    np.testing.assert_array_equal(
        domain.support(probes) >= 0.05, probes >= domain.threshold
    )


def test_support_raises_without_a_grid():
    with pytest.raises(ValueError, match="no support grid"):
        _domain().support(np.array([0.5]))


def test_a_decreasing_grid_is_rejected():
    with pytest.raises(ValueError, match="non-decreasing"):
        _domain(support_grid=[0.1, 0.9, 0.4])


def test_empty_batch_keeps_the_support_column():
    grid, threshold = _fitted_grid()
    scores = _domain(threshold=threshold, support_grid=grid).score([])
    assert len(scores["ad_support"]) == 0


def test_domain_scores_similar_molecules_higher():
    domain = _domain()
    scores = domain.score(["CCCCCO", "C1CC1N2C=C(C(=O)C3=CC=CC=C32)C(=O)O"])
    assert scores["ad_similarity"][0] > scores["ad_similarity"][1]


def test_domain_reports_the_nearest_reference_molecule():
    domain = _domain()
    scores = domain.score(["CCO"])
    assert scores["ad_nearest_smiles"][0] == "CCO"
    assert scores["ad_similarity"][0] > 0


def test_domain_reports_the_decile_of_the_support_score():
    grid, threshold = _fitted_grid()
    domain = _domain(threshold=threshold, support_grid=grid)
    scores = domain.score(["CCO", "CCCCCCCCCCCC", "c1ccccc1"])
    deciles = scores["ad_support_decile"]
    assert deciles.dtype.kind == "i"
    assert ((deciles >= 1) & (deciles <= 10)).all()
    np.testing.assert_array_equal(
        deciles, np.clip(np.ceil(scores["ad_support"] * 10.0), 1, 10)
    )


def test_decile_edges_fall_where_the_support_score_says():
    """Decile `d` is `((d - 1) / 10, d / 10]`, and 0 support still lands in 1."""
    assert support_decile(np.array([0.0, 0.01, 0.1, 0.11, 0.9, 0.91, 1.0])).tolist() == [
        1,
        1,
        1,
        2,
        9,
        10,
        10,
    ]


def test_a_domain_without_a_grid_reports_no_decile():
    assert "ad_support_decile" not in _domain().score(["CCO"])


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
