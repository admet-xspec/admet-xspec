"""Behaviour a consuming project depends on."""

from __future__ import annotations

import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from mini_xspec import Predictor, PredictorSet, VerificationError
from mini_xspec.predictor import CLEAN_SMILES_COL, ERROR_COL, SMILES_COL

from conftest import ECFP_SPEC, MACCS_SPEC, make_bundle


def test_predict_returns_one_row_per_input_in_order(bundle):
    predictor = Predictor.from_bundle(bundle)
    smiles = ["CCO", "c1ccccc1", "CCCO"]
    result = predictor.predict(smiles)

    assert list(result[SMILES_COL]) == smiles
    assert result[predictor.task].notna().all()


def test_unparseable_smiles_get_an_empty_prediction_not_an_exception(bundle):
    predictor = Predictor.from_bundle(bundle)
    result = predictor.predict(["CCO", "not a molecule", "", "c1ccccc1"])

    assert len(result) == 4
    assert result[predictor.task].notna().tolist() == [True, False, False, True]
    assert result[ERROR_COL].isna().tolist() == [True, False, False, True]


def test_all_inputs_invalid_is_handled(bundle):
    """A batch with nothing predictable must still return a well-formed frame."""
    predictor = Predictor.from_bundle(bundle)
    result = predictor.predict(["???", ""])

    assert len(result) == 2
    assert result[predictor.task].isna().all()
    assert result[ERROR_COL].notna().all()


def test_empty_input_is_handled(bundle):
    predictor = Predictor.from_bundle(bundle)
    result = predictor.predict([])
    assert len(result) == 0
    assert predictor.task in result.columns


def test_salts_are_stripped_before_prediction(bundle):
    """A salt form must predict as its parent, as it did during training."""
    predictor = Predictor.from_bundle(bundle)
    result = predictor.predict(
        ["CC(=O)Oc1ccccc1C(=O)O", "[Na+].[Cl-].CC(=O)Oc1ccccc1C(=O)[O-]"]
    )
    assert result[CLEAN_SMILES_COL].nunique() == 1
    assert result[predictor.task].nunique() == 1


def test_standardization_can_be_skipped_for_already_clean_input(bundle):
    predictor = Predictor.from_bundle(bundle)
    with_standardization = predictor.predict(["CCO"])[predictor.task].iloc[0]
    without = predictor.predict(["CCO"], standardize=False)[predictor.task].iloc[0]
    assert with_standardization == without


def test_classifier_adds_hard_labels(classifier_bundle):
    predictor = Predictor.from_bundle(classifier_bundle)
    assert predictor.is_classifier

    result = predictor.predict(["CCO", "c1ccccc1", "bad"])
    scores = result[predictor.task]
    labels = result[f"{predictor.task}_class"]

    valid = scores.notna()
    np.testing.assert_array_equal(
        labels[valid].to_numpy(dtype=bool), scores[valid].to_numpy() > 0.5
    )
    assert pd.isna(labels[~valid]).all()


def test_regressor_has_no_class_column(bundle):
    predictor = Predictor.from_bundle(bundle)
    assert f"{predictor.task}_class" not in predictor.predict(["CCO"]).columns


def test_verify_passes_for_an_untouched_bundle(bundle):
    report = Predictor.from_bundle(bundle).verify()
    assert report["matches"].all()
    assert len(report) == len(pd.read_csv(bundle / "reference.csv"))


def test_verify_detects_a_swapped_estimator(bundle):
    """The check must notice when the model no longer produces its own numbers."""
    other = LinearRegression()
    other.coef_ = np.ones(167)
    other.intercept_ = 0.0
    other.n_features_in_ = 167
    joblib.dump(other, bundle / "estimator.joblib")

    with pytest.raises(VerificationError, match="does not reproduce"):
        Predictor.from_bundle(bundle)


def test_verify_error_names_the_version_differences(bundle):
    """The failure must point at what to fix, not just say the numbers moved."""
    other = LinearRegression()
    other.coef_ = np.ones(167)
    other.intercept_ = 0.0
    other.n_features_in_ = 167
    joblib.dump(other, bundle / "estimator.joblib")

    with pytest.raises(VerificationError) as excinfo:
        Predictor.from_bundle(bundle, verify=True)
    message = str(excinfo.value)
    # The fixture records implausible versions, so every one differs.
    assert "rdkit" in message and "1900.01.1" in message
    assert "exported with" in message


def test_verification_is_on_by_default(bundle):
    """Loading must fail closed: a bundle that cannot reproduce itself is unusable."""
    other = LinearRegression()
    other.coef_ = np.ones(167)
    other.intercept_ = 0.0
    other.n_features_in_ = 167
    joblib.dump(other, bundle / "estimator.joblib")

    with pytest.raises(VerificationError):
        Predictor.from_bundle(bundle)
    # ...and can be waived deliberately.
    assert Predictor.from_bundle(bundle, verify=False) is not None


def test_verify_requires_a_reference(bundle):
    (bundle / "reference.csv").unlink()
    predictor = Predictor.from_bundle(bundle, verify=False)
    with pytest.raises(VerificationError, match="cannot be verified"):
        predictor.verify()


def test_missing_estimator_is_reported_clearly(bundle):
    (bundle / "estimator.joblib").unlink()
    with pytest.raises(FileNotFoundError, match="estimator.joblib"):
        Predictor.from_bundle(bundle)


def test_directory_without_a_manifest_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a mini-xspec bundle"):
        Predictor.from_bundle(tmp_path)


def test_future_schema_version_is_refused(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["schema_version"] = 99
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schema version 99"):
        Predictor.from_bundle(bundle)


def test_unknown_manifest_field_is_refused(bundle):
    """A field this version does not know may change how predictions are made."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["calibration_curve"] = {"a": 1}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unexpected field"):
        Predictor.from_bundle(bundle)


def test_unknown_featurizer_kind_is_refused(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["featurizer"] = {"kind": "quantum_embedding"}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unknown featurizer kind"):
        Predictor.from_bundle(bundle)


def test_feature_width_mismatch_is_caught(bundle):
    """A featurizer that does not match the estimator must fail loudly."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["featurizer"] = ECFP_SPEC
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    predictor = Predictor.from_bundle(bundle, verify=False)
    with pytest.raises(ValueError, match="expects 167 features"):
        predictor.predict(["CCO"])


def test_set_n_threads_applies_to_estimators_that_have_one(forest_bundle):
    predictor = Predictor.from_bundle(forest_bundle, n_threads=2)
    assert predictor.estimator.get_params()["n_jobs"] == 2


def test_set_n_threads_is_a_no_op_without_a_thread_parameter(bundle):
    """A bundle recording no thread parameter must leave the estimator alone.

    The fixture's estimator happens to accept `n_jobs`, so this also pins that
    the manifest decides, not whatever parameters the estimator exposes.
    """
    predictor = Predictor.from_bundle(bundle, n_threads=2)
    assert predictor.manifest.thread_param is None
    assert predictor.estimator.get_params()["n_jobs"] is None


def test_repr_is_informative(bundle):
    assert "demo_endpoint" in repr(Predictor.from_bundle(bundle))


# --- PredictorSet ---


def test_predictor_set_matches_individual_predictors(tmp_path):
    first = make_bundle(tmp_path / "a", MACCS_SPEC, task="endpoint_a")
    second = make_bundle(tmp_path / "b", ECFP_SPEC, task="endpoint_b")
    smiles = ["CCO", "c1ccccc1", "nonsense", "CCCO"]

    combined = PredictorSet.from_bundles([first, second]).predict(smiles)
    for path, task in ((first, "endpoint_a"), (second, "endpoint_b")):
        alone = Predictor.from_bundle(path).predict(smiles)
        np.testing.assert_array_equal(
            combined[task].to_numpy(dtype=float),
            alone[task].to_numpy(dtype=float),
        )


def test_predictor_set_shares_one_featurization(tmp_path, monkeypatch):
    """Models with the same featurizer must featurize the molecules once."""
    first = make_bundle(tmp_path / "a", MACCS_SPEC, task="endpoint_a")
    second = make_bundle(tmp_path / "b", MACCS_SPEC, task="endpoint_b")
    predictors = PredictorSet.from_bundles([first, second])

    calls = []
    for predictor in predictors:
        original = predictor.featurizer.featurize

        def counted(smiles, _original=original):
            calls.append(len(smiles))
            return _original(smiles)

        monkeypatch.setattr(predictor.featurizer, "featurize", counted)

    predictors.predict(["CCO", "c1ccccc1"])
    assert len(calls) == 1, "the second model should reuse the first's features"


def test_predictor_set_from_directory(tmp_path):
    root = tmp_path / "bundles"
    make_bundle(root / "a", MACCS_SPEC, task="endpoint_a")
    make_bundle(root / "b", ECFP_SPEC, task="endpoint_b")

    predictors = PredictorSet.from_directory(root)
    assert sorted(predictors.tasks) == ["endpoint_a", "endpoint_b"]
    assert len(predictors) == 2


def test_predictor_set_from_empty_directory_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="No bundles found"):
        PredictorSet.from_directory(tmp_path)


def test_predictor_set_rejects_duplicate_tasks(tmp_path):
    first = make_bundle(tmp_path / "a", MACCS_SPEC, task="same")
    second = make_bundle(tmp_path / "b", ECFP_SPEC, task="same")
    with pytest.raises(ValueError, match="share the task name"):
        PredictorSet.from_bundles([first, second])


def test_predictor_set_verify_reports_every_failure(tmp_path):
    first = make_bundle(tmp_path / "a", MACCS_SPEC, task="endpoint_a")
    second = make_bundle(tmp_path / "b", MACCS_SPEC, task="endpoint_b")
    predictors = PredictorSet.from_bundles([first, second])

    for path in (first, second):
        broken = LinearRegression()
        broken.coef_ = np.ones(167)
        broken.intercept_ = 0.0
        broken.n_features_in_ = 167
        joblib.dump(broken, path / "estimator.joblib")
    predictors = PredictorSet.from_bundles([first, second], verify=False)

    with pytest.raises(VerificationError) as excinfo:
        predictors.verify()
    assert str(excinfo.value).count("does not reproduce") == 2


# --- attributed models ---


def _attributed_bundle(tmp_path):
    path = make_bundle(tmp_path / "attributed", MACCS_SPEC, task="attributed_endpoint")
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["attributed"] = True
    manifest["endpoint_ohe_map"] = {"human": [1.0, 0.0], "rat": [0.0, 1.0]}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def test_attributed_model_requires_a_source_when_several_exist(tmp_path):
    predictor = Predictor.from_bundle(_attributed_bundle(tmp_path), verify=False)
    assert predictor.expected_sources == ["human", "rat"]
    with pytest.raises(ValueError, match="pass `source=`"):
        predictor.predict(["CCO"])


def test_attributed_model_rejects_an_unknown_source(tmp_path):
    predictor = Predictor.from_bundle(_attributed_bundle(tmp_path), verify=False)
    with pytest.raises(ValueError, match="Unknown source"):
        predictor.predict(["CCO"], source="mouse")


def test_single_source_attributed_model_needs_no_choice(tmp_path):
    path = _attributed_bundle(tmp_path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["endpoint_ohe_map"] = {"human": [1.0]}
    (path / "manifest.json").write_text(json.dumps(manifest))

    predictor = Predictor.from_bundle(path, verify=False)
    assert predictor.expected_sources == ["human"]
    # The feature width no longer matches the fixture's estimator, which is the
    # point: the source was resolved and the one-hot column was appended.
    with pytest.raises(ValueError, match="expects 167 features"):
        predictor.predict(["CCO"])



# --- continuous applicability score ---


def test_prediction_carries_a_support_column(domain_bundle):
    predictor = Predictor.from_bundle(domain_bundle)
    result = predictor.predict(["CCO", "CCCCCCCCCCCCCCCC", "c1ccccc1"])

    support = result["domain_endpoint_ad_support"]
    assert support.notna().all()
    assert support.between(0.0, 1.0).all()


def test_decile_matches_the_support_score_end_to_end(domain_bundle):
    predictor = Predictor.from_bundle(domain_bundle)
    result = predictor.predict(
        ["CCO", "CCCO", "c1ccccc1", "CCCCCCCCCCCCCCCC", "[Na+].[Cl-]", "CCBr"]
    )
    scored = result[result["error"].isna()]

    deciles = scored["domain_endpoint_ad_support_decile"]
    expected = np.clip(
        np.ceil(scored["domain_endpoint_ad_support"] * 10.0), 1, 10
    ).astype("Int64")
    assert deciles.tolist() == expected.tolist()


def test_support_ranks_with_the_similarity_score(domain_bundle):
    predictor = Predictor.from_bundle(domain_bundle)
    result = predictor.predict(
        ["CCO", "CCCCCO", "CCCCCCCCCCCCCCCC", "c1ccccc1", "Oc1ccccc1", "CCBr"]
    )
    ordered = result.sort_values("domain_endpoint_ad_similarity")
    assert ordered["domain_endpoint_ad_support"].is_monotonic_increasing


def test_unparseable_rows_get_no_support(domain_bundle):
    predictor = Predictor.from_bundle(domain_bundle)
    result = predictor.predict(["CCO", "not-a-molecule"])

    assert pd.isna(result.loc[1, "domain_endpoint_ad_support"])
    assert pd.notna(result.loc[0, "domain_endpoint_ad_support"])
    # A missing decile must stay missing, not fall back to the worst one.
    assert pd.isna(result.loc[1, "domain_endpoint_ad_support_decile"])
    assert pd.notna(result.loc[0, "domain_endpoint_ad_support_decile"])


def test_bundles_without_a_grid_still_load_and_omit_the_column(legacy_domain_bundle):
    """A bundle exported before the score existed must not grow a guessed one."""
    predictor = Predictor.from_bundle(legacy_domain_bundle)
    result = predictor.predict(["CCO", "c1ccccc1"])

    assert "domain_endpoint_ad_support" not in result.columns
    assert "domain_endpoint_ad_support_decile" not in result.columns
    assert "domain_endpoint_ad_similarity" in result.columns
    assert not predictor.domain.has_support


def test_with_domain_false_drops_the_support_column(domain_bundle):
    predictor = Predictor.from_bundle(domain_bundle, with_domain=False)
    result = predictor.predict(["CCO"])
    assert not [c for c in result.columns if c.endswith("_ad_support")]


def test_predictor_set_support_matches_single_model_support(domain_bundle, tmp_path):
    root = tmp_path / "panel"
    root.mkdir()
    shutil.copytree(domain_bundle, root / "domain")

    smiles = ["CCO", "c1ccccc1", "CCCCCCCCCCCCCCCC", "CCBr"]
    alone = Predictor.from_bundle(domain_bundle).predict(smiles)
    panel = PredictorSet.from_directory(root).predict(smiles)

    pd.testing.assert_series_equal(
        alone["domain_endpoint_ad_support"], panel["domain_endpoint_ad_support"]
    )


def test_a_decreasing_support_grid_is_rejected(tmp_path):
    from conftest import make_domain_bundle

    bundle_dir = make_domain_bundle(tmp_path / "bad")
    arrays = dict(np.load(bundle_dir / "arrays.npz", allow_pickle=False))
    arrays["domain_support_grid"] = arrays["domain_support_grid"][::-1]
    np.savez_compressed(bundle_dir / "arrays.npz", **arrays)

    with pytest.raises(ValueError, match="non-decreasing"):
        Predictor.from_bundle(bundle_dir)
