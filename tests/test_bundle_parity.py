"""mini-xspec must reproduce this repository's predictions exactly.

These tests train a small model for each featurizer and predictor family,
export it as a bundle, load it with mini-xspec and compare. They are the
contract that lets mini-xspec carry its own copy of the feature pipeline: if
either side drifts, this fails.

Predictions are compared bit-for-bit wherever the estimator is deterministic.
scikit-learn's forests accumulate per-tree probabilities across threads, and
float addition is not associative, so they are pinned to one thread here; see
`test_random_forest_is_not_bit_reproducible_multithreaded`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# mini-xspec is deliberately not a dependency of this repository: it must stay
# installable next to a different set of library versions. Tests reach it by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mini-xspec"))

from admet_xspec.data.applicability_domain import TanimotoKnnDomain  # noqa: E402
from admet_xspec.data.featurizer import (  # noqa: E402
    EcfpFeaturizer,
    MaccsFeaturizer,
    MapLightFeaturizer,
    PropertyEcfpFeaturizer,
    PropertyFeaturizer,
)
from admet_xspec.export import export_bundle  # noqa: E402
from admet_xspec.predictor.scikit_predictors import (  # noqa: E402
    LightGbmClassifier,
    LightGbmRegressor,
    MlpRegressor,
    RfClassifier,
    SvmRegressor,
)
from admet_xspec.utils import get_clean_smiles  # noqa: E402

from mini_xspec import Predictor, PredictorSet, VerificationError  # noqa: E402

TRAIN_SMILES = [
    "CCO",
    "CCCO",
    "CCCCO",
    "CCCCCO",
    "c1ccccc1",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "Clc1ccccc1",
    "Brc1ccccc1",
    "Fc1ccccc1",
    "CC(C)C(=O)O",
    "CCC(=O)O",
    "CCCC(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "OC(=O)c1ccccc1O",
    "c1ccc2ccccc2c1",
    "c1ccc2c(c1)cccc2",
    "C1CCCCC1",
    "C1CCCC1",
    "C1CCNCC1",
    "C1CCOC1",
    "c1ccncc1",
    "c1ccsc1",
    "c1cc[nH]c1",
    "c1cnc2[nH]ccc2c1",
    "CCN(CC)CC",
    "CCOCC",
    "CCSCC",
    "CC(C)(C)O",
    "CC(C)O",
    "OCC(O)CO",
    "NCCO",
    "CC#N",
    "CCBr",
    "ClCCl",
    "CCCCCCCC",
    "CCCCCCCCCC",
    "N[C@@H](C)C(=O)O",
    "N[C@@H](Cc1ccccc1)C(=O)O",
    "O=S(=O)(N)c1ccccc1",
    "O=C(N)c1ccccc1",
    "O=[N+]([O-])c1ccccc1",
    "C1=CC=C(C=C1)C=O",
    "COc1ccccc1",
    "CSc1ccccc1",
]

TEST_SMILES = [
    "CCCCCCO",
    "Oc1ccc(Cl)cc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "[Na+].[Cl-].CC(=O)Oc1ccccc1C(=O)[O-]",  # exercises salt stripping
    "C1CC1N2C=C(C(=O)C3=CC(=C(C=C32)N4CCNCC4)F)C(=O)O",
    "definitely not a molecule",
    "",
]


def _training_frame(classification: bool = False) -> pd.DataFrame:
    """Return a training frame with a deterministic, learnable target."""
    smiles = [get_clean_smiles(s) for s in TRAIN_SMILES]
    assert all(smiles), "a training SMILES failed standardization"
    rng = np.random.default_rng(0)
    y = np.array([len(s) for s in smiles], dtype=float) + rng.normal(
        0, 0.1, len(smiles)
    )
    if classification:
        y = (y > np.median(y)).astype(float)
    return pd.DataFrame({"smiles": smiles, "y": y, "source": "unit_test"})


def _reference_predictions(predictor, smiles: list[str]) -> np.ndarray:
    """Predict with the in-repository predictor, the way the pipeline does."""
    clean = [get_clean_smiles(s) for s in smiles]
    valid = [s for s in clean if s is not None]
    return np.asarray(predictor.predict(pd.DataFrame({"smiles": valid})), dtype=float)


def _build(predictor_cls, featurizer, classification: bool, params=None):
    """Train a small predictor, single-threaded so results are reproducible."""
    predictor = predictor_cls(params=params or {})
    predictor.set_featurizer(featurizer)
    predictor.set_task_name("unit_endpoint")
    predictor.set_n_threads(1)
    predictor.train(_training_frame(classification))
    return predictor


MODELS = [
    (
        "ecfp_lgbm",
        LightGbmRegressor,
        lambda: EcfpFeaturizer(radius=2, n_bits=256),
        False,
    ),
    (
        "ecfp_counts_svm",
        SvmRegressor,
        lambda: EcfpFeaturizer(radius=2, n_bits=256, count=True),
        False,
    ),
    (
        "maplight_lgbm",
        LightGbmRegressor,
        lambda: MapLightFeaturizer(morgan_n_bits=128, avalon_n_bits=128),
        False,
    ),
    (
        "maplight_rf_clf",
        RfClassifier,
        lambda: MapLightFeaturizer(morgan_n_bits=128, avalon_n_bits=128),
        True,
    ),
    ("property_lgbm_clf", LightGbmClassifier, PropertyFeaturizer, True),
    ("property_svm", SvmRegressor, PropertyFeaturizer, False),
    (
        "property_ecfp_svm",
        SvmRegressor,
        lambda: PropertyEcfpFeaturizer(n_bits=256),
        False,
    ),
    ("maccs_lgbm", LightGbmRegressor, MaccsFeaturizer, False),
    ("maccs_mlp", MlpRegressor, MaccsFeaturizer, False),
]


@pytest.mark.parametrize(
    "label,predictor_cls,featurizer_factory,classification", MODELS
)
def test_bundle_reproduces_predictions_exactly(
    tmp_path, label, predictor_cls, featurizer_factory, classification
):
    """A bundle must predict bit-identically to the model it was exported from."""
    predictor = _build(predictor_cls, featurizer_factory(), classification)
    expected = _reference_predictions(predictor, TEST_SMILES)

    bundle_dir = export_bundle(predictor, tmp_path / label, name=label)
    loaded = Predictor.from_bundle(bundle_dir, n_threads=1)
    result = loaded.predict(TEST_SMILES)

    assert len(result) == len(TEST_SMILES), "every input must get a row"
    actual = result[loaded.task].to_numpy(dtype=float)
    valid = ~np.isnan(actual)
    assert valid.sum() == len(expected)
    np.testing.assert_array_equal(
        actual[valid], expected, err_msg=f"{label}: predictions diverged"
    )

    # Molecules RDKit cannot parse get a reason, not an exception.
    assert result.loc[~valid, "error"].notna().all()
    assert result.loc[valid, "error"].isna().all()


@pytest.mark.parametrize(
    "label,predictor_cls,featurizer_factory,classification", MODELS
)
def test_bundle_verifies_against_its_own_reference(
    tmp_path, label, predictor_cls, featurizer_factory, classification
):
    """Every exported bundle passes its own verification in this environment."""
    predictor = _build(predictor_cls, featurizer_factory(), classification)
    bundle_dir = export_bundle(predictor, tmp_path / label, name=label)
    report = Predictor.from_bundle(bundle_dir, n_threads=1, verify=True).verify()
    assert report["matches"].all()
    assert len(report) > 10, "a bundle should pin a meaningful number of molecules"


def test_classifier_bundle_reproduces_hard_labels(tmp_path):
    """The class column must use the same threshold as the training repository."""
    predictor = _build(LightGbmClassifier, MaccsFeaturizer(), classification=True)
    expected_scores = _reference_predictions(predictor, TEST_SMILES)
    expected_labels = predictor.classify(expected_scores)

    bundle_dir = export_bundle(predictor, tmp_path / "clf", name="clf")
    loaded = Predictor.from_bundle(bundle_dir, n_threads=1)
    assert loaded.is_classifier
    result = loaded.predict(TEST_SMILES)

    labels = result[f"{loaded.task}_class"]
    np.testing.assert_array_equal(
        labels[labels.notna()].to_numpy(dtype=bool), expected_labels
    )


def test_attributed_model_round_trips_its_endpoint_map(tmp_path):
    """An attributed model keeps its one-hot source encoding through export."""
    frame = _training_frame()
    frame.loc[: len(frame) // 2, "source"] = "other_source"

    predictor = LightGbmRegressor(params={}, do_attributed_learning=True)
    predictor.set_featurizer(MaccsFeaturizer())
    predictor.set_task_name("attributed_endpoint")
    predictor.set_n_threads(1)
    predictor.train(frame)

    clean = [get_clean_smiles(s) for s in TEST_SMILES]
    valid = [s for s in clean if s is not None]
    expected = np.asarray(
        predictor.predict(pd.DataFrame({"smiles": valid, "source": "unit_test"})),
        dtype=float,
    )

    bundle_dir = export_bundle(predictor, tmp_path / "attributed", name="attributed")
    loaded = Predictor.from_bundle(bundle_dir, n_threads=1)
    assert loaded.expected_sources == ["other_source", "unit_test"]

    result = loaded.predict(TEST_SMILES, source="unit_test")
    actual = result[loaded.task].to_numpy(dtype=float)
    np.testing.assert_array_equal(actual[~np.isnan(actual)], expected)

    # Several sources and no choice made is an error, not a silent default.
    with pytest.raises(ValueError, match="pass `source=`"):
        loaded.predict(["CCO"])
    with pytest.raises(ValueError, match="Unknown source"):
        loaded.predict(["CCO"], source="never_trained_on")


def test_applicability_domain_round_trips(tmp_path):
    """Domain scores, flags and nearest neighbours survive export unchanged."""
    frame = _training_frame()
    predictor = _build(LightGbmRegressor, MaccsFeaturizer(), classification=False)
    domain = TanimotoKnnDomain(featurizer=EcfpFeaturizer(n_bits=256), k=3)
    domain.fit(frame["smiles"].tolist())

    clean = [get_clean_smiles(s) for s in TEST_SMILES]
    valid = [s for s in clean if s is not None]
    expected = domain.score(valid)

    bundle_dir = export_bundle(
        predictor, tmp_path / "with_ad", name="with_ad", domain=domain
    )
    loaded = Predictor.from_bundle(bundle_dir, n_threads=1)
    assert loaded.domain is not None
    assert loaded.domain.threshold == pytest.approx(domain.threshold_)

    result = loaded.predict(TEST_SMILES)
    scored = result[result[f"{loaded.task}_ad_similarity"].notna()]
    np.testing.assert_allclose(
        scored[f"{loaded.task}_ad_similarity"].to_numpy(dtype=float),
        expected["ad_similarity"].to_numpy(),
        rtol=0,
        atol=0,
    )
    np.testing.assert_array_equal(
        scored[f"{loaded.task}_ad_in_domain"].to_numpy(dtype=bool),
        expected["ad_in_domain"].to_numpy(),
    )
    np.testing.assert_array_equal(
        scored[f"{loaded.task}_ad_nearest_smiles"].to_numpy(),
        expected["ad_nearest_smiles"].to_numpy(),
    )
    np.testing.assert_allclose(
        scored[f"{loaded.task}_ad_support"].to_numpy(dtype=float),
        expected["ad_support"].to_numpy(),
        rtol=0,
        atol=0,
    )


def test_support_score_round_trips_and_keeps_the_in_domain_identity(tmp_path):
    """The 0-1 score a bundle reports is the one the training pipeline computes."""
    frame = _training_frame()
    predictor = _build(LightGbmRegressor, MaccsFeaturizer(), classification=False)
    domain = TanimotoKnnDomain(featurizer=EcfpFeaturizer(n_bits=256), k=3)
    domain.fit(frame["smiles"].tolist())

    bundle_dir = export_bundle(
        predictor, tmp_path / "support", name="support", domain=domain
    )
    loaded = Predictor.from_bundle(bundle_dir, n_threads=1)
    assert loaded.domain.has_support

    np.testing.assert_allclose(
        np.asarray(loaded.domain.support_grid, dtype=float),
        np.asarray(domain._support_grid(), dtype=float),
        rtol=0,
        atol=0,
    )
    # Both sides must put the threshold at the same place on the 0-1 scale.
    assert loaded.domain.support(np.array([domain.threshold_]))[0] == 0.05
    assert domain.support(np.array([domain.threshold_]))[0] == 0.05

    result = loaded.predict(TEST_SMILES)
    scored = result[result[f"{loaded.task}_ad_similarity"].notna()]
    support = scored[f"{loaded.task}_ad_support"].to_numpy(dtype=float)
    in_domain = scored[f"{loaded.task}_ad_in_domain"].to_numpy(dtype=bool)
    np.testing.assert_array_equal(support >= 0.05, in_domain)


def test_support_is_the_training_percentile_it_claims_to_be(tmp_path):
    """`ad_support` must equal the fraction of training molecules scoring no higher."""
    frame = _training_frame()
    domain = TanimotoKnnDomain(featurizer=EcfpFeaturizer(n_bits=256), k=3)
    domain.fit(frame["smiles"].tolist())

    reference = domain.reference_smiles_.tolist()
    loo, _ = domain._knn(domain._fingerprints(reference), exclude_self=True)
    loo = loo.mean(axis=1)

    probes = np.percentile(loo, [10, 30, 50, 70, 90])
    empirical = np.array([(loo <= value).mean() for value in probes])
    np.testing.assert_allclose(domain.support(probes), empirical, atol=0.02)


def test_support_survives_a_domain_fitted_before_the_score_existed(tmp_path):
    """Old cached domains recompute the grid instead of refusing to score."""
    frame = _training_frame()
    domain = TanimotoKnnDomain(featurizer=EcfpFeaturizer(n_bits=256), k=3)
    domain.fit(frame["smiles"].tolist())
    expected = domain.support(np.array([domain.threshold_, 1.0]))

    del domain.support_grid_  # as unpickling an older cached domain would leave it
    assert not hasattr(domain, "support_grid_")

    np.testing.assert_allclose(
        domain.support(np.array([domain.threshold_, 1.0])), expected, rtol=0, atol=0
    )


def test_bundle_holds_no_first_party_classes(tmp_path):
    """A bundle's pickle must reference only third-party estimator classes.

    This is what frees a consuming project from needing ADMET-XSpec installed,
    and from the module paths this package happens to use today.
    """
    import pickletools

    predictor = _build(LightGbmRegressor, MaccsFeaturizer(), classification=False)
    bundle_dir = export_bundle(predictor, tmp_path / "clean", name="clean")

    import joblib

    # joblib writes a plain pickle stream when compression is off.
    raw_dir = export_bundle(predictor, tmp_path / "raw", name="raw", compress=0)
    with open(raw_dir / "estimator.joblib", "rb") as fh:
        modules = {
            str(arg)
            for op, arg, _ in pickletools.genops(fh)
            if op.name in ("STACK_GLOBAL", "GLOBAL", "SHORT_BINUNICODE", "BINUNICODE")
            and arg
        }
    offenders = {m for m in modules if "admet_xspec" in m or m.startswith("src.")}
    assert not offenders, f"bundle pickle references first-party modules: {offenders}"

    assert joblib.load(bundle_dir / "estimator.joblib") is not None


def test_predictor_set_shares_featurization(tmp_path):
    """A set of models gives the same answers as the models used one by one."""
    bundles = []
    for label, predictor_cls, featurizer_factory, classification in MODELS[:3]:
        predictor = _build(predictor_cls, featurizer_factory(), classification)
        predictor.set_task_name(f"endpoint_{label}")
        bundles.append(export_bundle(predictor, tmp_path / label, name=label))

    individually = {
        p.task: p.predict(TEST_SMILES)[p.task].to_numpy(dtype=float)
        for p in (Predictor.from_bundle(b, n_threads=1) for b in bundles)
    }
    together = PredictorSet.from_bundles(bundles, n_threads=1).predict(TEST_SMILES)

    assert set(individually) == set(together.columns) & set(individually)
    for task, expected in individually.items():
        np.testing.assert_array_equal(
            together[task].to_numpy(dtype=float), expected, err_msg=task
        )


def test_predictor_set_rejects_colliding_tasks(tmp_path):
    """Two models predicting the same endpoint would overwrite each other."""
    bundles = []
    for i in range(2):
        predictor = _build(LightGbmRegressor, MaccsFeaturizer(), classification=False)
        bundles.append(export_bundle(predictor, tmp_path / f"dup{i}", name=f"dup{i}"))
    with pytest.raises(ValueError, match="share the task name"):
        PredictorSet.from_bundles(bundles)


def test_verification_catches_a_changed_model(tmp_path):
    """Verification must fail when the estimator no longer matches the reference."""
    predictor = _build(LightGbmRegressor, MaccsFeaturizer(), classification=False)
    bundle_dir = export_bundle(predictor, tmp_path / "drift", name="drift")

    other = _build(
        LightGbmRegressor,
        MaccsFeaturizer(),
        classification=False,
        params={"n_estimators": 7},
    )
    import joblib

    joblib.dump(other.model, bundle_dir / "estimator.joblib", compress=3)

    with pytest.raises(VerificationError, match="does not reproduce"):
        Predictor.from_bundle(bundle_dir, n_threads=1).verify()


def test_random_forest_is_not_bit_reproducible_multithreaded():
    """Document why verification uses a tolerance rather than exact equality.

    scikit-learn's forests sum per-tree probabilities across threads, and float
    addition is not associative, so the last bit depends on thread scheduling.
    The model disagrees with itself; mini-xspec cannot do better.
    """
    predictor = _build(RfClassifier, MaccsFeaturizer(), classification=True)
    predictor.set_n_threads(1)
    single = [tuple(_reference_predictions(predictor, TEST_SMILES)) for _ in range(3)]
    assert len(set(single)) == 1, "a single-threaded forest must be deterministic"

    # The tolerance verification uses is far wider than any such discrepancy.
    predictor.set_n_threads(4)
    multi = np.array([_reference_predictions(predictor, TEST_SMILES) for _ in range(5)])
    assert np.allclose(multi, multi[0], rtol=1e-5, atol=1e-6)
