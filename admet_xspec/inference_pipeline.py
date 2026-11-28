from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional
import logging

import gin
import numpy as np
import pandas as pd
import yaml

from admet_xspec.data.applicability_domain import (
    SUPPORT_DECILES,
    ApplicabilityDomainBase,
    decile_range,
    get_or_fit_domain,
    log_calibration,
    log_decile_metrics,
    subset_metrics,
)
from admet_xspec.data.data_interface import DataInterface
from admet_xspec.data.fs_utils import atomic_copy_file
from admet_xspec.predictor.predictor_base import BinaryClassifierBase, PredictorBase
from admet_xspec.utils import get_clean_smiles, log_markdown_table


@gin.configurable
class InferencePipeline:
    """Run a cached predictor on a dataset and save predictions and metrics to cache.

    The dataset is streamed in chunks of `batch_size` rows, so memory does not grow
    with its size. Chunking does not change the output.
    """

    def __init__(
        self,
        data_interface: DataInterface,
        dataset_path: str | Path,
        model_cache_key: str,
        data_cache_key: str,
        task_setting: str = "regression",
        smiles_col: str = "smiles",
        source_col: str = "source",
        target_col: str = "y",
        use_refit_model: bool = True,
        # Off by default: inference input is normally unlabelled, and scoring a
        # model against labels is the exception rather than the rule.
        do_evaluate: bool = False,
        do_append_to_input_file: bool = False,
        logfile: str | None = None,
        override_cache: bool = False,
        applicability_domain: ApplicabilityDomainBase | None = None,
        fit_domain_if_missing: bool = True,
        batch_size: int | None = 50_000,
    ):
        self.data_interface = data_interface
        self.dataset_path = Path(dataset_path)
        self.dataset_file_name = self.dataset_path.stem
        self.model_cache_key = model_cache_key
        self.data_cache_key = data_cache_key
        self.smiles_col = smiles_col
        self.source_col = source_col
        self.target_col = target_col
        self.clean_smiles_col = f"{smiles_col}_clean"
        # The refit model, with its feature scaler, was fit on train + test.
        self.use_refit_model = use_refit_model
        self.do_evaluate = do_evaluate
        self.do_append_to_input_file = do_append_to_input_file
        # Unfitted template; the fitted domain of the model's split is loaded in `run`.
        self.applicability_domain = applicability_domain
        self.fit_domain_if_missing = fit_domain_if_missing
        # Rows per chunk; None reads the whole dataset at once.
        self.batch_size = batch_size
        self.domain: Optional[ApplicabilityDomainBase] = None
        self.domain_metrics: Optional[dict] = None

        self.data_interface.set_task_setting(task_setting)
        if logfile is not None:
            self.data_interface.set_logfile(logfile)
        self.data_interface.set_override_cache(override_cache)

        self.out_dir = (
            self.data_interface.cache_dir
            / "predictions"
            / self.dataset_file_name
            / self.model_cache_key
            / self.data_cache_key
        )
        self.predictions_path = self.out_dir / "predictions.csv"
        self.metrics_path = self.out_dir / "metrics.yaml"
        self.label_name = None

        self.predictor: Optional[PredictorBase] = None
        self.task_setting = task_setting
        # Set from the dataset header in `run`.
        self.has_target = False
        # Label, prediction and decile columns of the rows that can be evaluated,
        # gathered over the chunks: all `evaluate` needs, at a few bytes per row.
        self._eval_parts: list[pd.DataFrame] = []

        self._validate_configuration()

    def run(self) -> Path:
        """Run inference and return the path of the saved predictions."""
        self._log_pipeline_start()
        self.predictor = self._load_predictor()
        self.task_setting = self._detect_task_setting(self.predictor)
        renames = self._resolve_column_renames()
        # Both resolved before predicting, so a mismatch or a required domain that is
        # missing fails fast, and an optional domain that cannot be fitted never costs
        # the predictions.
        source_override = self._resolve_source_alignment(self.predictor)
        if self.applicability_domain is not None:
            self.domain = self._load_domain()

        self._eval_parts = []
        n_rows = n_invalid = 0
        decile_counts: dict[int, int] = {decile: 0 for decile in SUPPORT_DECILES}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # Written aside and renamed at the end, so a failed run leaves no partial file.
        tmp_path = self.predictions_path.with_name(self.predictions_path.name + ".tmp")
        try:
            for i, chunk in enumerate(self._iter_chunks(renames)):
                if source_override is not None:
                    chunk[self.source_col] = source_override
                chunk = self._clean_smiles(chunk)
                chunk = self._predict_dataframe(chunk, self.predictor)
                if self.domain is not None:
                    chunk = self._assess_applicability_domain(chunk)
                    counts = chunk[
                        self._domain_col(self.domain.support_decile_col)
                    ].value_counts()
                    for decile, count in counts.items():
                        decile_counts[int(decile)] += int(count)
                chunk.to_csv(
                    tmp_path, mode="a" if i else "w", header=not i, index=False
                )
                if self.can_compute_metrics():
                    self._eval_parts.append(self._get_evaluation_rows(chunk))
                n_rows += len(chunk)
                n_invalid += int(chunk[self.clean_smiles_col].isna().sum())
                if self.batch_size is not None:
                    logging.info(f"* Predicted {n_rows} rows ({i + 1} chunks)")
            if n_rows == 0:
                raise ValueError(
                    f"Inference dataset `{self.dataset_path}` has no rows."
                )
            tmp_path.replace(self.predictions_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        if n_invalid:
            logging.warning(
                f"{n_invalid} input SMILES could not be cleaned; their predictions are left empty."
            )
        if self.domain is not None:
            self._log_domain_summary(decile_counts, n_rows - n_invalid)
        if self.do_append_to_input_file:
            atomic_copy_file(self.predictions_path, self.dataset_path)

        if self.can_compute_metrics():
            metrics = self.evaluate()
            self._save_metrics(metrics)

        self.data_interface.dump_gin_config(self.out_dir)
        self.data_interface.dump_logs(self.out_dir)
        logging.info(
            f"Inference finished. Predictions saved to `{self.predictions_path}`"
        )
        return self.predictions_path

    def can_compute_metrics(self) -> bool:
        return self.do_evaluate and self.has_target

    def evaluate(self) -> dict:
        """Evaluate the predictions made by `run` against the dataset labels."""
        if self.predictor is None:
            raise RuntimeError("Call run() before evaluate().")
        if not self.has_target:
            raise ValueError(
                f"Cannot evaluate without `{self.target_col}` in inference dataset."
            )
        eval_df = pd.concat(self._eval_parts, ignore_index=True)
        metrics = self.predictor.evaluate_predictions(
            eval_df[self.target_col], eval_df[self.label_name]
        )
        logging.info("Metrics (markdown):")
        log_markdown_table(metrics)
        if self.domain is not None:
            self.domain_metrics = self._evaluate_by_domain(eval_df)
        return metrics

    def _evaluate_by_domain(self, eval_df: pd.DataFrame) -> dict:
        """Return the metrics of the predictions per applicability decile."""
        # The column is nullable, so compare as a Series and drop to a plain bool mask:
        # `to_numpy()` on an `Int64` column yields objects, which `subset_metrics`
        # cannot index with.
        deciles = eval_df[self._domain_col(self.domain.support_decile_col)]
        y_true = eval_df[self.target_col].to_numpy()
        preds = eval_df[self.label_name].to_numpy()
        support_deciles = [
            {
                "decile": decile,
                "support_range": decile_range(decile),
                **subset_metrics(
                    self.predictor,
                    y_true,
                    preds,
                    (deciles == decile).to_numpy(dtype=bool),
                ),
            }
            for decile in SUPPORT_DECILES
        ]
        logging.info("Metrics by applicability decile (10 = best supported):")
        log_decile_metrics(support_deciles)
        return {
            "domain": self.domain.get_cache_key(),
            "support_deciles": support_deciles,
        }

    def _get_evaluation_rows(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Return the label, prediction and decile columns of the rows to evaluate."""
        columns = [self.target_col, self.label_name]
        if self.domain is not None:
            columns.append(self._domain_col(self.domain.support_decile_col))
        rows = self._get_model_input(chunk)[columns].dropna(subset=[self.target_col])
        try:
            # Columns are read as text, see `_iter_chunks`.
            rows[self.target_col] = pd.to_numeric(rows[self.target_col])
        except ValueError as exc:
            raise ValueError(
                f"Target column `{self.target_col}` is not numeric: {exc}. "
                "Set `InferencePipeline.do_evaluate = False` to predict without it."
            ) from exc
        return rows

    def _resolve_column_renames(self) -> dict[str, str]:
        """Return the renames of raw SMILES and label columns, read from the header."""
        header = pd.read_csv(self.dataset_path, nrows=0)
        renames = {}
        if self.smiles_col not in header.columns:
            renames[DataInterface.get_smiles_col_in_raw(header)] = self.smiles_col
        if self.target_col not in header.columns:
            try:
                renames[DataInterface.get_label_col_in_raw(header)] = self.target_col
            except ValueError:
                pass
        self.has_target = self.target_col in header.rename(columns=renames).columns
        if self.has_target and not self.do_evaluate:
            logging.info(
                f"Input has a `{self.target_col}` label column, but evaluation is off. "
                "Set `InferencePipeline.do_evaluate = True` to score the model against it."
            )
        return renames

    def _iter_chunks(self, renames: dict[str, str]) -> Iterator[pd.DataFrame]:
        """Yield the dataset in chunks of `batch_size` rows, or whole if it is None.

        Values are read as text, so every chunk writes its columns back unchanged:
        a type inferred per chunk could format the same column differently.
        """
        reader = pd.read_csv(self.dataset_path, dtype=str, chunksize=self.batch_size)
        chunks = [reader] if self.batch_size is None else reader
        for chunk in chunks:
            yield chunk.rename(columns=renames)

    def _clean_smiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add `<smiles_col>_clean` with SMILES cleaned as for training; invalid ones are NaN."""
        df[self.clean_smiles_col] = df[self.smiles_col].apply(get_clean_smiles)
        return df

    def _get_model_input(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the rows with valid SMILES, with the cleaned SMILES in `smiles_col`."""
        valid = df[df[self.clean_smiles_col].notna()].copy()
        valid[self.smiles_col] = valid[self.clean_smiles_col]
        return valid

    def _load_predictor(self) -> PredictorBase:
        predictor = self.data_interface.unpickle_model(
            model_cache_key=self.model_cache_key,
            data_cache_key=self.data_cache_key,
            refit=self.use_refit_model,
        )
        if not isinstance(predictor, PredictorBase):
            raise TypeError(
                f"Loaded object is not PredictorBase: {type(predictor).__name__}"
            )
        self.label_name = predictor.task
        predictor.set_column_ids(self.smiles_col, self.source_col, self.target_col)
        featurizer = predictor.get_featurizer()
        if featurizer is not None:
            # New molecules rarely repeat, so caching them would only hold every row in
            # memory and rewrite the whole disk cache once per chunk.
            featurizer.disable_cache()
        return predictor

    def _resolve_source_alignment(self, predictor: PredictorBase) -> Optional[str]:
        """Check the source labels against the endpoint map of attributed predictors.

        Returns the source to put in every row when the labels do not match a model
        with a single source, or None to keep them. Raises if they cannot be matched.
        """
        endpoint_ohe_map = getattr(predictor, "endpoint_ohe_map", None)
        if not endpoint_ohe_map:
            return None
        if self.source_col not in pd.read_csv(self.dataset_path, nrows=0).columns:
            raise ValueError(
                f"Attributed model needs a `{self.source_col}` column in the inference dataset."
            )

        expected_sources = set(endpoint_ohe_map.keys())
        observed_sources: set[str] = set()
        # Only the source column, in chunks: a cheap pass that keeps the unique labels.
        reader = pd.read_csv(
            self.dataset_path,
            usecols=[self.source_col],
            dtype=str,
            chunksize=self.batch_size or 1_000_000,
        )
        for chunk in reader:
            observed_sources.update(chunk[self.source_col].astype(str).unique())
        if observed_sources.issubset(expected_sources):
            return None

        if len(expected_sources) == 1:
            inferred_source = next(iter(expected_sources))
            logging.warning(
                "Input source labels do not match model endpoint map; "
                f"using single available source `{inferred_source}` for all rows."
            )
            return inferred_source

        raise ValueError(
            "Input source labels do not match model endpoint map. "
            f"Observed: {sorted(observed_sources)}; expected one of: {sorted(expected_sources)}"
        )

    def _predict_dataframe(
        self, df: pd.DataFrame, predictor: PredictorBase
    ) -> pd.DataFrame:
        model_input = self._get_model_input(df)
        # A chunk may hold only invalid SMILES; featurizers cannot take an empty list.
        preds = predictor.predict(model_input) if len(model_input) else []
        if len(preds) != len(model_input):
            raise RuntimeError(
                f"Prediction length mismatch: {len(preds)} predictions for {len(model_input)} rows"
            )

        df[self.label_name] = np.nan
        df.loc[model_input.index, self.label_name] = np.asarray(preds)
        if self.task_setting in {"binary_classification", "multi_class_classification"}:
            if not isinstance(predictor, BinaryClassifierBase):
                raise TypeError(
                    "Classification task requires predictor to implement `classify`."
                )
            class_col = f"{self.label_name}_class"
            df[class_col] = pd.Series(pd.NA, index=df.index, dtype="boolean")
            df.loc[model_input.index, class_col] = np.asarray(predictor.classify(preds))
        return df

    def _domain_col(self, domain_col: str) -> str:
        """Return the output column of a domain column, e.g. `<label>_ad_similarity`."""
        return f"{self.label_name}_{domain_col}"

    def _load_domain(self) -> Optional[ApplicabilityDomainBase]:
        """Load the fitted domain matching the model, fitting it if allowed and missing.

        Raises if the domain is missing and `fit_domain_if_missing` is off. Otherwise a
        domain that cannot be loaded or fitted (e.g. its split is no longer cached) is
        skipped with a warning, and None is returned.
        """
        domain_key = self.applicability_domain.get_cache_key()
        refit = self.use_refit_model
        if not self.data_interface.check_domain_exists(
            self.data_cache_key, domain_key, refit
        ):
            if not self.fit_domain_if_missing:
                raise FileNotFoundError(
                    f"Applicability domain `{domain_key}` of split `{self.data_cache_key}` "
                    f"is not fitted. Run `python applicability_domain.py --models "
                    f"'{self.model_cache_key}' --splits '{self.data_cache_key}'`, "
                    "or set `InferencePipeline.fit_domain_if_missing = True`."
                )
            logging.warning(
                f"Applicability domain `{domain_key}` is not fitted yet; "
                f"fitting it on the cached split `{self.data_cache_key}`."
            )
        try:
            return get_or_fit_domain(
                self.applicability_domain,
                self.data_interface,
                self.data_cache_key,
                refit,
            )
        except Exception as exc:
            logging.warning(
                f"Could not load or fit applicability domain `{domain_key}`: {exc} "
                "Continuing without it; predictions get no domain columns."
            )
            return None

    def _assess_applicability_domain(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add the applicability score, its decile and the nearest training SMILES."""
        model_input = self._get_model_input(df)
        scores = self.domain.score(model_input[self.smiles_col].tolist())

        empty = {
            self.domain.score_col: np.nan,
            self.domain.support_col: np.nan,
            # Nullable, so rows whose SMILES could not be cleaned stay empty rather
            # than taking a decile that would read as a real one.
            self.domain.support_decile_col: pd.Series(
                pd.NA, index=df.index, dtype="Int64"
            ),
            self.domain.nearest_col: pd.Series(None, index=df.index, dtype=object),
        }
        for column, unscored in empty.items():
            output_col = self._domain_col(column)
            df[output_col] = unscored
            df.loc[model_input.index, output_col] = scores[column].to_numpy()
        return df

    def _log_domain_summary(self, decile_counts: dict[int, int], n_scored: int) -> None:
        """Log how the scored molecules fall across the deciles, and the calibration."""
        spread = ", ".join(
            f"{decile}:{decile_counts[decile]}"
            for decile in SUPPORT_DECILES
            if decile_counts[decile]
        )
        logging.info(
            f"Applicability domain `{self.domain.get_cache_key()}`: {n_scored} molecules "
            f"scored, by decile (10 = best supported): {spread or 'none'}"
        )
        calibration = self.data_interface.load_domain_calibration(
            self.model_cache_key, self.data_cache_key, self.domain.get_cache_key()
        )
        if calibration:
            logging.info("Calibration on the test set of `model.pkl`:")
            log_calibration(calibration)

    def _save_metrics(self, metrics: dict) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_path, "w") as fh:
            # Metric values are numpy scalars, which `safe_dump` cannot represent.
            report = {"metrics": {k: float(v) for k, v in metrics.items()}}
            if self.domain_metrics is not None:
                report["applicability_domain"] = self.domain_metrics
            yaml.safe_dump(report, fh)

    def _detect_task_setting(self, predictor: PredictorBase) -> str:
        """Return the task setting implied by the loaded predictor."""
        if isinstance(predictor, BinaryClassifierBase):
            task_setting = "binary_classification"
        else:
            task_setting = "regression"
        if task_setting != self.task_setting:
            logging.info(f"* Task setting detected from predictor: {task_setting}")
        return task_setting

    def _validate_configuration(self) -> None:
        if not self.data_interface:
            raise ValueError("InferencePipeline requires a valid data_interface")
        if not self.dataset_path:
            raise ValueError("`dataset_path` must be provided")
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Inference dataset file does not exist: `{self.dataset_path}`"
            )
        if not self.model_cache_key:
            raise ValueError("`model_cache_key` must be provided")
        if not self.data_cache_key:
            raise ValueError("`data_cache_key` must be provided")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError(
                f"`batch_size` must be positive or None. Got: {self.batch_size}"
            )

    def _log_pipeline_start(self) -> None:
        logging.info(datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        logging.info(
            "# ================================ ADMET-XSpec ================================ #"
        )
        logging.info("Inference configuration summary:")
        logging.info(f"* Dataset path: {self.dataset_path}")
        logging.info(f"* Model cache key: {self.model_cache_key}")
        logging.info(f"* Data cache key: {self.data_cache_key}")
        logging.info(f"* Use refit model: {self.use_refit_model}")
        logging.info(
            "* Applicability domain: "
            + (
                self.applicability_domain.get_cache_key()
                if self.applicability_domain is not None
                else "None"
            )
        )
        logging.info(f"* Task setting: {self.task_setting}")
        logging.info(f"* Batch size: {self.batch_size}")
        logging.info(f"* Output dir: {self.out_dir}")
