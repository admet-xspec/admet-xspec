"""Hyperparameters set during optimization must keep the config params they leave out."""

import gin
import optuna
import pytest

import admet_xspec.processing_pipeline  # noqa: F401  (registers `ProcessingPipeline`)
from admet_xspec.predictor.scikit_predictors import (
    LightGbmClassifier,
    LightGbmRegressor,
    RfRegressor,
)

LGBM_CONFIGS = [
    (kind, variant, cls)
    for kind, cls in [
        ("classifiers", LightGbmClassifier),
        ("regressors", LightGbmRegressor),
    ]
    for variant in ("lgbm", "lgbm_attributed")
]


@pytest.fixture(autouse=True)
def clean_gin():
    gin.clear_config()
    yield
    gin.clear_config()


def test_set_hyperparameters_keeps_unset_params():
    predictor = RfRegressor(params={"n_estimators": 7, "max_features": "log2"})
    predictor.set_hyperparameters({"n_estimators": 11})
    assert predictor.params == {"n_estimators": 11, "max_features": "log2"}
    params = predictor.model.get_params()
    assert params["n_estimators"] == 11
    assert params["max_features"] == "log2"


@pytest.mark.parametrize("kind, variant, cls", LGBM_CONFIGS)
def test_lgbm_search_space(kind, variant, cls):
    gin.parse_config_file(f"configs/predictors/{kind}/{variant}.gin")
    space = gin.query_parameter("ProcessingPipeline.params_distribution")
    fixed = gin.query_parameter(f"{cls.__name__}.params")
    assert {"colsample_bytree", "subsample", "reg_lambda", "reg_alpha"} <= set(space)
    # `num_leaves` controls tree size; a searched depth would cap it.
    assert "max_depth" not in space

    predictor = cls(params=fixed)
    trial = optuna.create_study().ask()
    predictor.set_hyperparameters(predictor.sample_hyperparameters(trial, space))
    params = predictor.model.get_params()
    # Without it, `subsample` does nothing.
    assert params["subsample_freq"] == 1
    assert params["max_depth"] == -1
