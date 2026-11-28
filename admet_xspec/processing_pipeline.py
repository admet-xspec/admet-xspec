from __future__ import annotations

import hashlib
import logging
import time
from copy import deepcopy
from datetime import datetime
from typing import List, Optional, Tuple

import gin
import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from admet_xspec.data.applicability_domain import (
    ApplicabilityDomainBase,
    fit_domain_for_model,
)
from admet_xspec.data.data_interface import DataInterface
from admet_xspec.data.featurizer import FeaturizerBase
from admet_xspec.data.sim_filter import SimilarityFilterBase
from admet_xspec.data.split import DataSplitterBase
from admet_xspec.data.utils import get_label_counts
from admet_xspec.predictor.predictor_base import PredictorBase
from admet_xspec.utils import (
    format_cli_bar_chart,
    format_cli_histogram,
    get_available_cpus,
    log_markdown_table,
    plan_parallel_trials,
    parse_project_version
)


@gin.configurable
class ProcessingPipeline:
    """Orchestrate dataset loading, splitting, similarity filtering, training and evaluation."""

    def __init__(
        self,
        # Execution flags
        do_load_datasets: bool,
        do_load_train_test: bool,
        do_dump_train_test: bool,
        do_load_optimized_hyperparams: bool,
        do_optimize_hyperparams: bool,
        do_train_model: bool,
        do_get_metrics_confidence_interval: bool,
        do_save_trained_model: bool,
        do_refit_final_model: bool,
        # Core components
        data_interface: DataInterface,
        predictor: PredictorBase | None = None,
        featurizer: FeaturizerBase | None = None,
        splitter: DataSplitterBase | None = None,
        sim_filter: SimilarityFilterBase | None = None,
        hyperparams_source_sim_filter: SimilarityFilterBase | None = None,
        applicability_domain: ApplicabilityDomainBase | None = None,
        # Execution flag with a default, so existing processing plans need not set it
        do_fit_applicability_domain: bool = False,
        # Dataset configuration
        datasets: List[str] | None = None,
        manual_train_splits: List[str] | None = None,
        manual_test_splits: List[str] | None = None,
        test_origin_dataset: str | None = None,
        # Hyperparameter optimization
        params_distribution: dict | None = None,
        n_optim_cv_folds: int | None = None,
        n_optim_iter: int | None = None,
        n_optim_jobs: int = -1,
        n_threads_per_trial: int | None = None,
        target_metric: str | None = None,
        ci_n_bootstraps: int = 1000,
        ci_percentiles: float = 95.0,
        # Other
        task_setting: str = "regression",  # "regression" or "binary_classification"
        smiles_col: str = "smiles",
        source_col: str = "source",
        target_col: str = "y",
        logfile: str | None = None,
        override_cache: bool = False,
        show_progress_bar: bool = False,
        n_cpus: int | None = None,
        # Label-distribution plots
        label_hist_bins: int = 10,
        ascii_plots: bool = False
    ):
        # Execution flags
        self.do_load_datasets = do_load_datasets
        self.do_load_train_test = do_load_train_test
        self.do_dump_train_test = do_dump_train_test
        self.do_load_optimized_hyperparams = do_load_optimized_hyperparams
        self.do_optimize_hyperparams = do_optimize_hyperparams
        self.do_train_model = do_train_model
        self.do_get_metrics_confidence_interval = do_get_metrics_confidence_interval
        self.do_save_trained_model = do_save_trained_model
        self.do_refit_final_model = do_refit_final_model

        # Core components and settings
        self.data_interface = data_interface
        self.predictor = predictor
        self.featurizer = featurizer
        self.splitter = splitter
        self.sim_filter = sim_filter
        self.hyperparams_source_sim_filter = hyperparams_source_sim_filter
        self.applicability_domain = applicability_domain
        self.do_fit_applicability_domain = do_fit_applicability_domain

        # Dataset & column config
        self.datasets = datasets or []
        self.manual_train_splits = manual_train_splits or []
        self.manual_test_splits = manual_test_splits or []
        self.test_origin_dataset = test_origin_dataset
        self.task_setting = task_setting
        self.smiles_col = smiles_col
        self.source_col = source_col
        self.target_col = target_col
        self.logfile = logfile
        self.override_cache = override_cache
        self.ci_n_bootstraps = ci_n_bootstraps
        self.ci_percentiles = ci_percentiles

        # Hyperparameter optimization
        self.params_distribution = params_distribution
        self.n_optim_cv_folds = n_optim_cv_folds
        self.n_optim_iter = n_optim_iter
        self.n_optim_jobs = n_optim_jobs
        self.n_threads_per_trial = n_threads_per_trial
        self.target_metric = target_metric
        self.optuna_sampler = optuna.samplers.TPESampler(seed=42)

        self._validate_configuration()

        self.data_interface.set_task_setting(task_setting)
        self.data_interface.set_logfile(logfile)
        self.data_interface.set_override_cache(override_cache)

        # CPU budget allocated by SLURM/cgroups; the model uses all of it outside HPO.
        self.n_cpus = n_cpus or get_available_cpus()

        if self.predictor is not None:
            self.predictor.set_column_ids(smiles_col, source_col, target_col)
            self.predictor.set_task_name(test_origin_dataset)
            self.predictor.set_featurizer(self.featurizer)
            self.predictor.set_n_threads(self.n_cpus)

        # Derived identifiers / caches
        self.split_key = self._get_split_key(datasets=self.datasets, sim_filter=self.sim_filter)
        self.predictor_key = self._get_predictor_key()
        self.optimized_hyperparameters = None

        # Other
        self.show_progress_bar = show_progress_bar
        self.label_hist_bins = label_hist_bins
        self.ascii_plots = ascii_plots
        self._version = parse_project_version()

    def run(self) -> None:
        """Run the pipeline steps enabled by the `do_*` flags."""
        self._log_pipeline_start()

        augmentation_dfs, origin_df = self._load_all_datasets()

        train_df, test_df = pd.DataFrame(), pd.DataFrame()
        if self.do_load_train_test:
            train_df, test_df = self._get_train_test_splits(augmentation_dfs, origin_df)
            if self.do_dump_train_test:
                self._save_splits(train_df, test_df)

        self._update_registries()

        if self.do_load_optimized_hyperparams:
            self._load_hyperparams_optimized_on_test_origin()

        if self.do_optimize_hyperparams:
            self._optimize_hyperparams(train_df)

        if not self.do_train_model:
            # Without training, the split and model are taken from the cache.
            if self.do_fit_applicability_domain:
                self._fit_applicability_domain()
            return

        self._train(train_df)
        self._evaluate(test_df, get_CIs=self.do_get_metrics_confidence_interval)
        if self.do_save_trained_model:
            self._pickle_trained_model(as_refit=False)
        # Calibrated against the model trained on the train split, before the refit.
        if self.do_fit_applicability_domain:
            self._fit_applicability_domain(train_df, test_df, self.predictor)

        if self.do_refit_final_model:
            self._train_final_model(train_df, test_df)
            if self.do_save_trained_model:
                self._pickle_trained_model(as_refit=True)

        self._dump_training_info()

    # --------------------- Dataset loading & visualization --------------------- #

    def _load_datasets(self, friendly_names: List[str]) -> List[pd.DataFrame]:
        """Load datasets by friendly name and add a `source` column for provenance."""
        if not friendly_names:
            return []

        dfs: List[pd.DataFrame] = []
        for name in friendly_names:
            df = self.data_interface.get_by_friendly_name(name)
            df = df[[self.smiles_col, self.target_col]].copy()
            df[self.source_col] = name
            self._log_label_distribution(df, f"Loaded dataset `{name}`")
            dfs.append(df)
        return dfs

    def _load_split_datasets(self, friendly_names: List[str]) -> List[pd.DataFrame]:
        """Load saved splits by friendly name; they already carry a `source` column."""
        if not friendly_names:
            return []

        dfs: List[pd.DataFrame] = []
        for name in friendly_names:
            df = self.data_interface.get_by_friendly_name(name, is_in_splits=True)
            df = df[[self.smiles_col, self.target_col, self.source_col]].copy()
            self._log_label_distribution(df, f"Loaded split `{name}`")
            dfs.append(df)
        return dfs

    def _load_all_datasets(self) -> Tuple[List[pd.DataFrame], Optional[pd.DataFrame]]:
        """Load configured datasets and separate augmentation vs origin (if any)."""
        if not self.do_load_datasets:
            return [], None

        if not self.datasets:
            raise ValueError("do_load_datasets=True but `datasets` is empty")

        augmentation_names = [n for n in self.datasets if n != self.test_origin_dataset]
        augmentation_dfs = self._load_datasets(augmentation_names)
        logging.info(
            f"\nLoaded {len(augmentation_dfs)} augmentation datasets: {augmentation_names}"
        )

        origin_df: Optional[pd.DataFrame] = None
        if self.test_origin_dataset:
            origin_list = self._load_datasets([self.test_origin_dataset])
            origin_df = origin_list[0] if origin_list else self._empty_dataframe()
            logging.info(f"Loaded split-origin dataset: {self.test_origin_dataset}")

        return augmentation_dfs, origin_df

    # --------------------- Splitting logic --------------------- #

    def _get_train_test_splits(
        self, augmentation_dfs: List[pd.DataFrame], origin_df: Optional[pd.DataFrame]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create or load train/test splits.

        With `datasets` set, split `test_origin_dataset` automatically (or load the
        cached split). Otherwise load `manual_train_splits` / `manual_test_splits`.
        """
        if not self.datasets:
            return self._get_cached_splits(
                self.manual_train_splits, self.manual_test_splits
            )

        if self._check_if_already_splitted(self.split_key) and not self.override_cache:
            logging.info(
                f"Train/test split with key {self.split_key} already exists; loading from cache"
            )
            train_friendly_name, test_friendly_name = (
                self.data_interface.get_split_friendly_names(self.split_key)
            )
            return self._get_cached_splits([train_friendly_name], [test_friendly_name])
        return self._create_automatic_splits(augmentation_dfs, origin_df)

    def _create_automatic_splits(
        self, augmentation_dfs: List[pd.DataFrame], origin_df: Optional[pd.DataFrame]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split the origin, optionally filter augmentations, and combine them for training."""
        split_train_df, split_test_df = self._split_dataset(origin_df)
        logging.info(
            f"Split origin into train={len(split_train_df)}, test={len(split_test_df)}"
        )

        augmentation_df = self._aggregate_dataframes(
            augmentation_dfs, empty_if_none=True
        )
        logging.info(f"Aggregated {len(augmentation_df)} augmentation samples")

        if self.sim_filter:
            combined_pre = pd.concat(
                [augmentation_df, split_train_df], ignore_index=True
            )
            pre_counts = get_label_counts(combined_pre, self.source_col)
            train_df, test_df = self.sim_filter.get_filtered_train_test(
                augmentation_df, split_train_df, split_test_df
            )
            post_counts = get_label_counts(train_df, self.source_col)
            for src, pre in pre_counts.items():
                if src == self.test_origin_dataset:
                    continue
                post = post_counts.get(src, 0)
                logging.info(f"Source {src}: {pre} -> {post} samples after filtering")
            logging.info(f"After filtering: train={len(train_df)}, test={len(test_df)}")
        else:
            train_df = pd.concat([split_train_df, augmentation_df], ignore_index=True)
            test_df = split_test_df
            logging.info(f"No filtering applied. Combined train={len(train_df)}")

        self._log_label_distribution(train_df, "Train set (origin train + augmentation)")
        self._log_label_distribution(test_df, "Test set")
        return train_df, test_df

    def _get_cached_splits(
        self, train_friendly_names: List[str], test_friendly_names: List[str]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and concatenate saved train/test splits."""
        train_dfs = self._load_split_datasets(train_friendly_names)
        test_dfs = self._load_split_datasets(test_friendly_names)

        train = self._aggregate_dataframes(train_dfs, empty_if_none=True)
        test = self._aggregate_dataframes(test_dfs, empty_if_none=True)

        logging.info(f"Cached split loaded: train={len(train)}, test={len(test)}")
        if len(train_dfs) > 1:
            self._log_label_distribution(train, f"Train set ({len(train_dfs)} splits combined)")
        if len(test_dfs) > 1:
            self._log_label_distribution(test, f"Test set ({len(test_dfs)} splits combined)")
        return train, test

    def _save_splits(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """Save the train/test split under `split_key`."""
        self.data_interface.save_train_test_split(
            train_df,
            test_df,
            cache_key=self.split_key,
            split_friendly_name=self.split_key,
            classification_or_regression=self.task_setting,
        )
        logging.info(f"Saved split with cache key: {self.split_key}")

    def _check_if_already_splitted(self, split_key: str) -> bool:
        """Return whether a split with `split_key` is already saved."""
        return self.data_interface.check_train_test_split_exists(split_key)

    def _split_dataset(
        self, df: Optional[pd.DataFrame]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split `df` with the configured splitter; empty input gives empty frames."""
        if df is None or df.empty:
            empty = self._empty_dataframe()
            return empty, empty

        if not self.splitter:
            raise ValueError("No splitter configured for automatic splitting")

        X_train, X_test, y_train, y_test = self.splitter.split(
            df[self.smiles_col], df[self.target_col]
        )

        train_df = pd.DataFrame(
            {
                self.smiles_col: X_train,
                self.target_col: y_train,
                self.source_col: df.loc[X_train.index, self.source_col],
            }
        )
        test_df = pd.DataFrame(
            {
                self.smiles_col: X_test,
                self.target_col: y_test,
                self.source_col: df.loc[X_test.index, self.source_col],
            }
        )
        return train_df, test_df

    # --------------------- Small helpers --------------------- #

    def _aggregate_dataframes(
        self, dfs: List[pd.DataFrame], empty_if_none: bool = False
    ) -> pd.DataFrame:
        """Concatenate `dfs`; with no input, return an empty (optionally typed) frame."""
        if not dfs:
            return self._empty_dataframe() if empty_if_none else pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    def _empty_dataframe(self) -> pd.DataFrame:
        """Return an empty DataFrame with the pipeline's expected columns."""
        return pd.DataFrame(columns=[self.smiles_col, self.target_col, self.source_col])

    def _update_registries(self) -> None:
        """Update data registries; log failures instead of aborting the run."""
        try:
            self.data_interface.update_registries()
        except Exception as exc:
            logging.exception(f"Failed to update registries: {exc}")

    def _log_pipeline_start(self) -> None:
        """Log the pipeline configuration."""
        logging.info(datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        self.log_bar(w_text="ADMET-XSpec " + self._version)
        logging.info("Configuration summary:")
        logging.info(f"* Datasets: {self.datasets}")
        if self.splitter:
            logging.info(f"* Splitter: {self.splitter.name}")
        if self.sim_filter:
            logging.info(
                f"* Filtering aug. data with {self.sim_filter.name} against {self.sim_filter.against}"
            )
        if self.featurizer:
            logging.info(f"* Featurizer: {self.featurizer.name}")
            logging.info(f"* Split key: {self.split_key}")
        if self.predictor:
            logging.info(f"* Predictor: {self.predictor.name}")
            logging.info(f"* Predictor key: {self.predictor_key}")
        if self.do_fit_applicability_domain:
            logging.info(
                f"* Applicability domain: {self.applicability_domain.get_cache_key()}"
            )
        logging.info(f"* Available CPUs: {self.n_cpus}")
        if self.do_load_optimized_hyperparams:
            if self.hyperparams_source_sim_filter:
                logging.info(
                    f"* Loading hyperparams filtered by {self.hyperparams_source_sim_filter.name} against {self.hyperparams_source_sim_filter.against}"
                )
            else:
                logging.info(
                    f"* Loading hyperparams optimized on {self.test_origin_dataset}"
                )
        logging.info(f"* Task setting: {self.task_setting}")

    # --------------------- Label distribution logging --------------------- #

    @property
    def _is_classification(self) -> bool:
        return self.task_setting in {"binary_classification", "multi_class_classification"}

    def _log_label_distribution(self, df: pd.DataFrame, title: str) -> None:
        """Log size and label distribution of `df` as one multi-line record.

        Diagnostics only: failures are logged, never raised.
        """
        try:
            report = self._format_label_report(df, title)
        except Exception as exc:
            logging.warning(f"Could not summarize label distribution of {title}: {exc}")
            return
        logging.info(report)

    def _format_label_report(self, df: pd.DataFrame, title: str) -> str:
        """Format label stats: class bar chart or histogram, plus per-source breakdown."""
        if df is None or df.empty:
            return f"{title}: 0 rows (empty)"
        header = f"{title}: {len(df)} rows"
        if self.target_col not in df.columns:
            return header + f" (no `{self.target_col}` column)"

        y = df[self.target_col]
        lines = [header]
        if self._is_classification:
            class_counts = self._class_counts(y)
            lines.append("Class distribution:")
            lines.append(format_cli_bar_chart(class_counts, ascii_only=self.ascii_plots))
            real_counts = [c for k, c in class_counts.items() if k != "NaN"]
            if len(real_counts) >= 2:
                lines.append(
                    f"  majority/minority ratio: {max(real_counts) / min(real_counts):.2f}"
                )
            elif len(real_counts) == 1:
                lines.append(
                    "  Note: only one class present; ROC-AUC and PR-AUC are undefined on this set."
                )
        else:
            y_num = pd.to_numeric(y, errors="coerce")
            finite = y_num[np.isfinite(y_num)]
            n_bad = len(y_num) - len(finite)
            if len(finite):
                q1, med, q3 = finite.quantile([0.25, 0.5, 0.75])
                lines.append(
                    f"  min={finite.min():.4g}  q1={q1:.4g}  median={med:.4g}  "
                    f"q3={q3:.4g}  max={finite.max():.4g}  "
                    f"mean={finite.mean():.4g}  std={finite.std():.4g}"
                )
            if n_bad:
                lines.append(f"  {n_bad} non-numeric/NaN/inf label(s) excluded from the plot")
            lines.append("Label distribution:")
            lines.append(
                format_cli_histogram(
                    finite, n_bins=self.label_hist_bins, ascii_only=self.ascii_plots
                )
            )

        if self.source_col in df.columns and df[self.source_col].nunique() > 1:
            lines.append("By source:")
            lines.extend(self._format_source_breakdown(df))
        return "\n".join(lines)

    @staticmethod
    def _class_counts(y: pd.Series) -> dict:
        """Return class -> count, sorted by class, with integral labels shown as ints.

        Labels may be stored as floats or objects, e.g. after concat with an empty frame.
        """
        y_num = pd.to_numeric(y, errors="coerce")
        if y_num.notna().all() and (y_num % 1 == 0).all():
            y = y_num.astype(int)
        counts = y.value_counts(dropna=False).sort_index()
        return {("NaN" if pd.isna(k) else k): int(v) for k, v in counts.items()}

    def _format_source_breakdown(self, df: pd.DataFrame) -> List[str]:
        """Return one line per source: class counts or regression summary stats."""
        groups = df.groupby(self.source_col, sort=True)
        name_w = max(len(str(name)) for name, _ in groups)
        lines = []
        for name, group in groups:
            y = group[self.target_col]
            prefix = f"  {str(name):<{name_w}}  n={len(group):<6}"
            if self._is_classification:
                parts = [
                    f"{label}: {count} ({100.0 * count / len(group):.1f}%)"
                    for label, count in self._class_counts(y).items()
                ]
                lines.append(prefix + "  " + "  ".join(parts))
            else:
                y_num = pd.to_numeric(y, errors="coerce")
                y_num = y_num[np.isfinite(y_num)]
                if y_num.empty:
                    lines.append(prefix + "  (no finite labels)")
                    continue
                lines.append(
                    prefix
                    + f"  mean={y_num.mean():.4g}  std={y_num.std():.4g}  "
                    f"min={y_num.min():.4g}  max={y_num.max():.4g}"
                )
        return lines

    # --------------------- Identification / caching --------------------- #

    def _get_split_key(
        self, datasets: List[str], sim_filter: SimilarityFilterBase | None = None
    ) -> str:
        """Return a compact, deterministic identifier of the split configuration."""
        splitter_key = self.splitter.get_cache_key() if self.splitter else "nosplit"
        filter_key = sim_filter.get_cache_key() if sim_filter else "nofilter"
        datasets_params = (
            tuple(sorted(datasets)),
            self.test_origin_dataset,
            self.task_setting,
        )
        datasets_hash = hashlib.md5(str(datasets_params).encode()).hexdigest()[:5]
        return f"{splitter_key}_{filter_key}_{datasets_hash}"

    def _get_predictor_key(self) -> str:
        """Return the predictor cache key, or a placeholder if unset."""
        return self.predictor.get_cache_key() if self.predictor else "nopredictor"

    # --------------------- Model training / evaluation --------------------- #

    def _load_hyperparams_optimized_on_test_origin(self) -> None:
        """Load hyperparams optimized on `test_origin_dataset` into the predictor."""
        test_origin_split_key = self._get_split_key(
            [self.test_origin_dataset], sim_filter=self.hyperparams_source_sim_filter
        )
        model_key = self.predictor.get_cache_key_for_hyperparameter_parsing()
        self.optimized_hyperparameters = self.data_interface.load_hyperparams(
            model_key, test_origin_split_key
        )
        logging.warning(
            f"Loaded hyperparameters optimized previously on {self.test_origin_dataset}"
        )
        logging.warning(
            f"* Optimized hyperparameters: {self.optimized_hyperparameters}"
        )
        logging.warning(
            "This configuration will override hyperparameters provided in the predictor config file!"
        )
        self.predictor.set_hyperparameters(self.optimized_hyperparameters)

    def _train(self, train_df: pd.DataFrame) -> None:
        """Train the predictor and save its hyperparams and metadata."""
        logging.info(f"* Training {self.predictor.__class__.__name__}")
        logging.info(f"* Dataset size: {len(train_df)}")
        logging.debug(f"* Hyperparameters: {self.predictor.get_hyperparameters()}")

        self.predictor.train(train_df)

        if self.predictor.is_attributed:
            logging.info("* Endpoint OHE encoding:")
            for key, value in self.predictor.get_endpoint_OHE_map().items():
                logging.info(f"  - {key}: {np.array2string(value.astype(int))}")

        self.data_interface.save_hyperparams(
            self.predictor.get_hyperparameters(), self.predictor_key, self.split_key
        )

        metadata_dict = {
            "Datasets": self.datasets,
            "Test Origin Dataset": self.test_origin_dataset,
            "Training set size": len(train_df),
            "Training set sources": get_label_counts(train_df, self.source_col),
            "Task Setting": self.task_setting,
            "Splitter": self.splitter.name if self.splitter else "None",
            "Similarity Filter": self.sim_filter.name if self.sim_filter else "None",
            "Featurizer": self.featurizer.name if self.featurizer else "None",
            "Predictor": self.predictor.name,
            "Optimized Hyperparameters": self.do_optimize_hyperparams,
        }

        if self.predictor.is_attributed:
            metadata_dict["Endpoints"] = self.predictor.get_endpoint_OHE_map()

        self.data_interface.save_model_metadata(
            metadata_dict, self.predictor_key, self.split_key
        )

    def _pickle_trained_model(self, as_refit=False) -> None:
        """Pickle the current predictor, optionally as the refit model."""
        self.data_interface.pickle_model(
            self.predictor, self.predictor_key, self.split_key, save_as_refit=as_refit
        )

    def _evaluate(self, test_df: pd.DataFrame, get_CIs=False) -> None:
        """Evaluate on the test set, optionally with bootstrap CIs, and save metrics."""
        self.log_bar(w_text="Evaluation")

        metrics = self.predictor.evaluate(test_df)
        logging.info("Metrics (markdown):")
        log_markdown_table(metrics)

        if get_CIs:
            logging.info("* Estimating confidence intervals")
            logging.info(
                f"* Bootstrap parameters: n={self.ci_n_bootstraps}, percentiles={self.ci_percentiles}"
            )
            ci_lower, ci_upper = self._estimate_confidence_intervals(test_df)
            confidence_intervals = {
                metric: [ci_lower[metric], ci_upper[metric]] for metric in metrics
            }
            logging.info("\nConfidence intervals (markdown):")
            logging.info("* lower")
            log_markdown_table(ci_lower)
            logging.info("* upper")
            log_markdown_table(ci_upper)

            metrics_dict = {
                "metrics": metrics,
                f"percentile_{self.ci_percentiles:g}_ci": confidence_intervals,
            }
        else:
            metrics_dict = {"metrics": metrics}

        self.data_interface.save_metrics(
            metrics_dict, self.predictor_key, self.split_key
        )

    def _estimate_confidence_intervals(
        self, test_df: pd.DataFrame
    ) -> Tuple[dict, dict]:
        """Return percentile-bootstrap (lower, upper) bounds for each metric."""
        rng = np.random.default_rng(self.predictor.random_state)
        metrics_list = [
            self.predictor.evaluate(
                test_df.sample(frac=1.0, replace=True, random_state=rng)
            )
            for _ in tqdm(
                range(self.ci_n_bootstraps), disable=not self.show_progress_bar
            )
        ]
        metrics = pd.DataFrame(metrics_list)
        tail = (100 - self.ci_percentiles) / 200
        ci_lower = metrics.quantile(tail)
        ci_upper = metrics.quantile(1 - tail)
        self.data_interface.save_bootstrap_metrics(
            metrics.to_dict(orient="list"), self.predictor_key, self.split_key
        )
        return ci_lower.to_dict(), ci_upper.to_dict()

    def _fit_applicability_domain(
        self,
        train_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
        predictor: Optional[PredictorBase] = None,
    ) -> None:
        """Fit the domains of the split and calibrate them against the model.

        Without arguments, the split is loaded from the cache and the model from
        `model.pkl`, which works for models trained earlier.
        """
        self.log_bar(w_text="Applicability domain")
        if not self.data_interface.check_train_test_split_exists(self.split_key):
            message = (
                f"Split `{self.split_key}` is not cached, and its applicability domain "
                "is saved with it."
            )
            if train_df is None:
                raise FileNotFoundError(message)
            logging.warning(f"{message} Skipping; set `do_dump_train_test = True`.")
            return
        fit_domain_for_model(
            self.applicability_domain,
            self.data_interface,
            self.predictor_key,
            self.split_key,
            train_df,
            test_df,
            predictor,
        )

    def _train_final_model(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """Retrain the predictor on the combined train+test set and save as refit."""
        if not self.predictor:
            raise ValueError("No predictor configured; cannot retrain final model")

        logging.info("* Retraining the final model on the full dataset (train + test)")
        full_df = pd.concat([train_df, test_df], ignore_index=True)
        self.predictor.train(full_df)

    def _optimize_hyperparams(self, train_df: pd.DataFrame) -> None:
        """Tune hyperparams with Optuna CV and set the best ones on the predictor."""
        self.log_bar()
        logging.info(
            f"\nOptimizing hyperparameters with Optuna for target metric: {self.target_metric}"
        )
        logging.info(f"* Optimization CV folds: {self.n_optim_cv_folds}")
        logging.info(f"* Optimization iterations: {self.n_optim_iter}")
        logging.info(f"* Hyperparameter search space: {self.params_distribution}")

        # TODO: move this somewhere else
        _METRICS_TO_MAXIMIZE = {
            "roc_auc",
            "accuracy",
            "f1",
            "precision",
            "recall",
            "pr_auc",
            "r2",
            "spearman",
        }
        _METRICS_TO_MINIMIZE = {"rmse", "mae", "mse"}
        if self.target_metric in _METRICS_TO_MAXIMIZE:
            direction = "maximize"
        elif self.target_metric in _METRICS_TO_MINIMIZE:
            direction = "minimize"
        else:
            raise ValueError(
                f"Unknown target metric {self.target_metric} for optimization"
            )

        # Split the CPU budget between concurrent trials and threads per model.
        n_workers, threads_per_trial = plan_parallel_trials(
            n_cpus=self.n_cpus,
            n_trials=self.n_optim_iter,
            n_workers=self.n_optim_jobs,
            threads_per_trial=self.n_threads_per_trial,
            model_is_threaded=self.predictor.supports_threading,
        )
        logging.info(
            f"* Parallelism: {n_workers} concurrent trial(s) x {threads_per_trial} "
            f"thread(s) per model ({self.n_cpus} CPUs available)"
        )

        # Featurize once up front so concurrent trials read the cache.
        shared_featurizer = self._warm_shared_featurizer(train_df)

        def objective(trial: optuna.Trial) -> float:
            """Return the mean CV score of a fresh predictor with sampled params."""
            # Memo maps the shared featurizer to itself, so deepcopy doesn't copy its cache.
            memo = {}
            if shared_featurizer is not None:
                memo[id(shared_featurizer)] = shared_featurizer
            trial_predictor = deepcopy(self.predictor, memo)
            trial_predictor.set_n_threads(threads_per_trial)
            params = trial_predictor.sample_hyperparameters(
                trial, self.params_distribution
            )
            logging.debug(f"Trial {trial.number}: {params}")
            trial_predictor.set_hyperparameters(params)
            scores = trial_predictor.cross_validate(
                train_df, n_folds=self.n_optim_cv_folds
            )
            mean_score = float(scores[self.target_metric])
            logging.debug(
                f"Trial {trial.number} {self.target_metric} score: {mean_score}"
            )
            return mean_score

        start_time = time.time()
        study = optuna.create_study(
            direction=direction,
            study_name="_".join([self.predictor_key, self.split_key]),
            sampler=self.optuna_sampler,
        )
        # Cap BLAS pools, which would otherwise spawn a thread per core in every trial.
        with threadpool_limits(limits=threads_per_trial, user_api="blas"):
            study.optimize(objective, n_trials=self.n_optim_iter, n_jobs=n_workers)
        elapsed_time = time.time() - start_time
        logging.info(
            f"Hyperparameter optimization completed in {elapsed_time/60:.2f} minutes"
        )
        logging.info("* Retaining best hyperparams:")
        logging.info(study.best_params)
        self.predictor.set_hyperparameters(study.best_params)

    def _warm_shared_featurizer(self, train_df: pd.DataFrame):
        """Featurize `train_df` once and return the featurizer if trials may share it.

        Only disk-cached featurizers (no fitted state) are shared; after warming, trials
        only read their cache, so sharing across threads is safe.
        """
        featurizer = self.predictor.get_featurizer()
        if (
            featurizer is None
            or not featurizer.cache_enabled
            or not getattr(featurizer, "_use_disk_cache", False)
        ):
            return None
        featurizer.featurize(train_df[self.smiles_col].tolist())
        return featurizer

    def _dump_training_info(self) -> None:
        """Copy training logs and the gin config into the model directory."""
        self.data_interface.dump_training_logs(self.predictor_key, self.split_key)
        self.data_interface.dump_gin_config_to_model_dir(
            self.predictor_key, self.split_key
        )

    def log_bar(self, w_text: str = "") -> None:
        """Log a separator bar with optional centered text."""
        if w_text:
            w_text = " " + w_text + " "
        bar = f"\n# ================================{w_text}================================ #\n"
        logging.info(bar)

    # --------------------- Configuration validation --------------------- #

    def _validate_configuration(self) -> None:
        """Fail early on common misconfigurations."""
        if not self.data_interface:
            raise ValueError("ProcessingPipeline requires a valid data_interface")

        if self.do_train_model and not self.predictor:
            raise ValueError("do_train_model=True but no predictor provided")

        if self.do_fit_applicability_domain and not self.applicability_domain:
            raise ValueError(
                "do_fit_applicability_domain=True but no applicability_domain provided"
            )

        if self.do_fit_applicability_domain and not self.predictor:
            raise ValueError(
                "do_fit_applicability_domain=True but no predictor provided "
                "(it identifies the model in the cache)"
            )

        if self.datasets and self.do_load_train_test and not self.test_origin_dataset:
            raise ValueError(
                "Automatic splitting requested but `test_origin_dataset` is not set"
            )

        if self.do_load_train_test and not (
            self.datasets or self.manual_train_splits or self.manual_test_splits
        ):
            raise ValueError(
                "do_load_train_test=True but no datasets or manual splits are configured"
            )

        if self.datasets and self.do_load_train_test and not self.splitter:
            raise ValueError(
                "Automatic splitting requested but no splitter is configured"
            )
