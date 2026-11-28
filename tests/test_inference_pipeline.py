"""Inference streams the dataset in chunks; the chunk size must not change the output."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from admet_xspec.data.applicability_domain import TanimotoKnnDomain
from admet_xspec.data.data_interface import DataInterface
from admet_xspec.data.featurizer import EcfpFeaturizer, PropertyEcfpFeaturizer
from admet_xspec.inference_pipeline import InferencePipeline
from admet_xspec.predictor.scikit_predictors import RfClassifier, RfRegressor

MODEL_KEY, SPLIT_KEY = "model", "split"


@pytest.fixture(autouse=True)
def isolated_fp_cache(tmp_path, monkeypatch):
    """Keep any featurizer disk cache out of the shared default directory."""
    monkeypatch.setenv("ADMET_FP_CACHE_DIR", str(tmp_path / "fp_cache"))


def make_dataset() -> pd.DataFrame:
    """Return 90 small molecules with a label, a missing label and an invalid SMILES."""
    rows = []
    for n in range(1, 16):
        chain = "C" * n
        for suffix, offset in [
            ("", 0.0),
            ("O", 0.5),
            ("N", 0.3),
            ("C(=O)N", -0.4),
            ("Cl", 0.2),
        ]:
            rows.append({"smiles": chain + suffix, "y": n + offset})
        rows.append({"smiles": "c1ccccc1" + chain, "y": n + 1.0})
    df = pd.DataFrame(rows)
    # Alternating in pairs, so the even rows used for training hold both sources.
    df["source"] = np.where(df.index // 2 % 2 == 0, "a", "b")
    # Integer-like text with gaps: a type inferred per chunk would format it differently.
    df["extra_id"] = [str(i) if i % 10 else "" for i in range(len(df))]
    df.loc[3, "y"] = np.nan
    df.loc[5, "smiles"] = "not_a_smiles"
    return df


def make_data_interface(root: Path) -> DataInterface:
    return DataInterface(
        dataset_dir=str(root / "datasets"),
        cache_dir=str(root / "cache"),
        visualizations_dir=str(root / "visualizations"),
        data_config_filename="config.yaml",
        prepared_filename="prepared.csv",
    )


def train_model(
    data_interface: DataInterface,
    df: pd.DataFrame,
    classify: bool = False,
    attributed: bool = False,
    featurizer=None,
):
    """Train a small random forest on every other row and save it as the refit model."""
    train = df.iloc[::2].dropna(subset=["y"])
    train = train[train["smiles"] != "not_a_smiles"]
    if classify:
        train = train.assign(y=(train["y"] > 7).astype(int))
    predictor_cls = RfClassifier if classify else RfRegressor
    predictor = predictor_cls(
        params={"n_estimators": 10, "random_state": 0},
        do_attributed_learning=attributed,
    )
    predictor.set_featurizer(featurizer or EcfpFeaturizer(radius=2, n_bits=512))
    predictor.set_task_name("toy")
    predictor.train(train)
    data_interface.pickle_model(predictor, MODEL_KEY, SPLIT_KEY, save_as_refit=True)
    return train


def fit_domain(data_interface: DataInterface, train: pd.DataFrame):
    domain = TanimotoKnnDomain(featurizer=EcfpFeaturizer(radius=2, n_bits=512), k=3)
    data_interface.save_domain(
        domain.fit(train["smiles"].tolist()), SPLIT_KEY, refit=True
    )
    return domain


def run_pipeline(root: Path, batch_size, domain=None, **kwargs) -> InferencePipeline:
    pipeline = InferencePipeline(
        data_interface=make_data_interface(root),
        dataset_path=root / "input.csv",
        model_cache_key=MODEL_KEY,
        data_cache_key=SPLIT_KEY,
        applicability_domain=domain,
        fit_domain_if_missing=False,
        batch_size=batch_size,
        **kwargs,
    )
    pipeline.run()
    return pipeline


def setup_run(tmp_path: Path, classify: bool, use_domain: bool, df=None):
    df = make_dataset() if df is None else df
    if classify:
        df["y"] = df["y"].map(lambda v: v if pd.isna(v) else int(v > 7))
    data_interface = make_data_interface(tmp_path)
    train = train_model(data_interface, df, classify=classify)
    domain = fit_domain(data_interface, train) if use_domain else None
    df.to_csv(tmp_path / "input.csv", index=False)
    return domain


@pytest.mark.parametrize(
    "classify, use_domain", [(False, True), (True, True), (True, False)]
)
def test_batch_size_does_not_change_output(tmp_path, classify, use_domain):
    domain = setup_run(tmp_path, classify, use_domain)
    outputs = {}
    for batch_size in (None, 7, 1):
        pipeline = run_pipeline(tmp_path, batch_size, domain)
        outputs[batch_size] = (
            pipeline.predictions_path.read_text(),
            pipeline.metrics_path.read_text(),
        )
    assert outputs[7] == outputs[None]
    assert outputs[1] == outputs[None]

    predictions = pd.read_csv(pipeline.predictions_path, dtype=str)
    assert len(predictions) == 90
    assert predictions["toy"].isna().sum() == 1  # the invalid SMILES
    # Input columns are written back as they were read.
    assert (
        predictions["extra_id"].fillna("").tolist()
        == make_dataset()["extra_id"].tolist()
    )
    if use_domain:
        assert "applicability_domain" in pipeline.metrics_path.read_text()


def test_metrics_match_predictor_evaluate(tmp_path):
    setup_run(tmp_path, classify=False, use_domain=False)
    pipeline = run_pipeline(tmp_path, batch_size=7)
    df = make_dataset().dropna(subset=["y"])
    df = df[df["smiles"] != "not_a_smiles"]
    expected = pipeline.predictor.evaluate(df)
    metrics = pipeline.evaluate()
    assert metrics == pytest.approx(expected)


def test_featurizer_cache_is_disabled(tmp_path):
    df = make_dataset()
    data_interface = make_data_interface(tmp_path)
    train_model(data_interface, df, featurizer=PropertyEcfpFeaturizer(n_bits=512))
    df.to_csv(tmp_path / "input.csv", index=False)
    pipeline = run_pipeline(tmp_path, batch_size=7)
    featurizer = pipeline.predictor.get_featurizer()
    assert not featurizer.cache_enabled
    assert not featurizer.ecfp.cache_enabled
    assert not featurizer.properties.cache_enabled
    assert not hasattr(featurizer.ecfp, "_smiles_cache")


def test_unmatched_sources_fail_before_writing(tmp_path):
    df = make_dataset()
    data_interface = make_data_interface(tmp_path)
    train_model(data_interface, df, attributed=True)
    df.assign(source="c").to_csv(tmp_path / "input.csv", index=False)
    with pytest.raises(ValueError, match="do not match model endpoint map"):
        run_pipeline(tmp_path, batch_size=7)
    assert not (tmp_path / "cache" / "predictions").exists()


def test_single_source_is_applied_to_every_chunk(tmp_path):
    df = make_dataset().assign(source="a")
    data_interface = make_data_interface(tmp_path)
    train_model(data_interface, df, attributed=True)
    df.assign(source="unknown").to_csv(tmp_path / "input.csv", index=False)
    pipeline = run_pipeline(tmp_path, batch_size=7)
    predictions = pd.read_csv(pipeline.predictions_path)
    assert (predictions["source"] == "a").all()
    assert predictions["toy"].notna().sum() == 89


def test_append_to_input_file(tmp_path):
    setup_run(tmp_path, classify=False, use_domain=False)
    pipeline = run_pipeline(tmp_path, batch_size=7, do_append_to_input_file=True)
    assert (tmp_path / "input.csv").read_text() == pipeline.predictions_path.read_text()


def test_invalid_batch_size(tmp_path):
    setup_run(tmp_path, classify=False, use_domain=False)
    with pytest.raises(ValueError, match="batch_size"):
        run_pipeline(tmp_path, batch_size=0)
