========================================
Training and hyperparameter optimization
========================================

Introductory notes
------------------

ADMET-XSpec is a tool that allows researchers to investigate the
viability of integrating non-human ADMET data into the human drug development
process. It is worthwhile to keep this in mind when considering major elements of how the tool functions,
including:

- Aggregating splits during training
- Filtering using Tanimoto distance to the test set
- Using an "arbitrary" binary classification threshold, such as the median
  of human regression values

.. note::

   **The goal is to explore as many methods of enriching the training set**
   — normally composed of solely human data — **with data sourced from non-human assays or even simple in vitro studies**.
   If a performance loss is observed, we can modify the training set to include only those non-human data points that are
   sufficiently dissimilar to the human dataset (filtering by Tanimoto distance). If establishing a "proper" source of truth for
   the classification threshold is not necessary (a unanimously agreed-upon value for inactivity vs. activity), we can simply study
   if classification accuracy improves when adding new data using the median of the continuous label :math:`y` as the threshold.


How raw data is prepared
------------------------

.. admonition:: Goals
   :class: tip

   After reading this section, you will understand all of the
   transformations applied to molecular data before it ends up being used
   to train a ML model.

Let's discuss the flow of data through the training pipeline in terms of three major steps:

#. **Arriving at the prepared dataset.** This is handled by the
   :class:`~admet_xspec.data.data_interface.DataInterface` class. The SMILES strings are canonicalized and neutralized, the
   counterions are stripped, and the labels are filtered and transformed according to the dataset's own
   ``params.yaml`` (see :doc:`sourcing_data`).
#. **Splitting the prepared human data** (and integrating augmenting data) to form
   the human test set and (augmented) train set. This is accomplished
   with :class:`~admet_xspec.processing_pipeline.ProcessingPipeline`, relying on
   :class:`~admet_xspec.data.data_interface.DataInterface` for data-loading operations and weaving in some of its own
   manipulations.
#. **Filtering the augmenting train samples by minimum Tanimoto distance** to
   molecules present in the whole human dataset / human test set. This is achieved through using
   :class:`~admet_xspec.data.sim_filter.SimilarityFilterBase` in :class:`~admet_xspec.processing_pipeline.ProcessingPipeline`.

.. _arriving-at-the-prepared-dataset:

Arriving at the prepared dataset
--------------------------------

Recall these parts of ``AChE/human/regression/params.yaml``:

.. code-block:: yaml
   :lineno-start: 6

   filter_criteria:
       Standard Units:
         - "nM"
       Standard Relation:
         - "'='"
       Standard Type:
         - "IC50"
   label_transformations:
     - "log10"
     - "negate"

and these parts in ``AChE/human/binary_classification/params.yaml``:

.. code-block:: yaml
   :lineno-start: 5

   task_setting: "binary_classification"
   ...
   threshold: -3

You can think of these parameters as "hard-coded" filters that you apply to
a raw dataset included in ``data/datasets``. By the time the data reaches
the boundary of **1: Arriving at the prepared dataset** and enters
**2: Splitting the prepared human data**, it is guaranteed to have the
following qualities:

1. Of the molecules in the raw ``.csv``, only those whose SMILES successfully passed canonicalization, neutralization
   and counterion-stripping remain; for the exact details of this step, see
   :func:`~admet_xspec.utils.get_clean_smiles`.

2. Of those molecules, only those that met all ``filter_criteria`` (here: standard unit, standard type and, if
   applicable, standard relation) remain. In the case of transforming ChEMBL data to binary classification,
   only those that could be unambiguously placed in either the inactive or active category remain
   (e.g. a ``>`` value above the threshold or a ``<`` value below it).

3. For those molecules, the label transformations have been applied (``log10`` drops non-positive labels), and in the
   binary classification setting, the transformed labels have been converted to ``0`` (inactive) or ``1`` (active).
   The continuous label is kept in the ``y_cont`` column.

The result is saved as ``prepared_data.csv`` in the dataset's directory, together with a ``preparation_log``, and is
reused by later runs unless ``override_cache = True``.

.. important::

   Before proceeding to the next section, the SMILES undergo featurization. For
   the sake of example, we assume that the featurizer that was specified in the
   general config ``.gin`` file of this experiment is an ECFP featurizer.

Splitting and augmenting the human data
---------------------------------------

As the aim of ADMET-XSpec is exploring the usability of non-human ADMET data in the human drug development
process, **the test sets that the ML models are evaluated on are typically human-only data.** The train-test
split is therefore performed on the test-origin (human) dataset only. If any augmenting datasets (e.g. rat, mouse) are
to be included, only the human train set is augmented by concatenation with the new data. Every row keeps the friendly
name of its dataset in the ``source`` column.

The data splitting functionality is handled by the :class:`~admet_xspec.data.split.DataSplitterBase` class
(:class:`~admet_xspec.data.split.RandomSplitter`, :class:`~admet_xspec.data.split.ScaffoldSplitter`).

Filtering the augmenting data by Tanimoto distance
--------------------------------------------------

The Tanimoto distance is a measure of dissimilarity between two molecular fingerprints.
In the context of ADMET-XSpec, it is used to filter the augmenting training samples (e.g. rat-based, mouse-based) based
on their similarity to molecules present in the full human dataset or just the human test set. **This filtering step can
be used to ensure that the label noise introduced by near-duplicate molecules from the rat or mouse datasets does not
throw off the model's performance on the human test set.** The available filters are described in :doc:`config`.

The filtering functionality is handled by the :class:`~admet_xspec.data.sim_filter.SimilarityFilterBase` class.

Hyperparameter search space configs
-----------------------------------

The configs governing the hyperparameter search space can be found under:

- ``configs/predictors/classifiers/optimization/{model_name}_hyperparams.gin``
- ``configs/predictors/regressors/optimization/{model_name}_hyperparams.gin``

Here is the portion covering the distribution for the LightGBM classifier, as an example:

.. code-block:: text

   ProcessingPipeline.params_distribution = {
   'n_estimators': ('int_log', 100, 2000),
   'learning_rate': ('float_log', 0.01, 0.2),
   'num_leaves': ('int_log', 8, 256),
   'min_child_samples': ('int_log', 3, 100),
   'colsample_bytree': ('float', 0.05, 1.0),
   'subsample': ('float', 0.5, 1.0),
   'reg_lambda': ('float_log', 0.001, 10.0),
   'reg_alpha': ('float_log', 0.001, 10.0)
   }

   ProcessingPipeline.n_optim_cv_folds = 5
   ProcessingPipeline.n_optim_iter = 1000
   ProcessingPipeline.target_metric = 'roc_auc'

The ``params_distribution`` dictionary maps each hyperparameter to be optimized onto a tuple describing the
distribution to sample from. Sampled values override the predictor's ``params``; the ones not searched keep their
config values (e.g. LightGBM's ``subsample_freq = 1``, without which ``subsample`` has no effect). The optimization uses `Optuna <https://optuna.org/>`_ (TPE sampler), and each tuple is
translated into an Optuna ``suggest_*`` call:

.. list-table::
   :header-rows: 1

   * - Tuple
     - Optuna call
   * - ``('int', low, high)``
     - ``suggest_int(name, low, high)``
   * - ``('int_log', low, high)``
     - ``suggest_int(name, low, high, log=True)``
   * - ``('float', low, high)``
     - ``suggest_float(name, low, high)``
   * - ``('float_log', low, high)``
     - ``suggest_float(name, low, high, log=True)``
   * - ``('categorical', [v1, v2, ...])``
     - ``suggest_categorical(name, [v1, v2, ...])``

The ``n_optim_cv_folds`` and ``n_optim_iter`` parameters define the number of cross-validation folds and the number of trials
to run during the optimization process, respectively. The ``target_metric`` parameter defines the metric to optimize
for during hyperparameter tuning. Supported metrics are ``roc_auc``, ``pr_auc``, ``accuracy``, ``f1``, ``precision``,
``recall`` (classification) and ``r2``, ``spearman``, ``rmse``, ``mae``, ``mse`` (regression); the pipeline maximizes
or minimizes them as appropriate.

Optimization trials run in parallel. See ``n_optim_jobs``, ``n_threads_per_trial`` and ``n_cpus`` in :doc:`config`
to control how the CPU budget is shared between trials.

.. _mlp-predictors:

MLP predictors
--------------

:class:`~admet_xspec.predictor.scikit_predictors.MlpRegressor` (``MLP_reg``) and
:class:`~admet_xspec.predictor.scikit_predictors.MlpClassifier` (``MLP_clf``) wrap scikit-learn's
``MLPRegressor`` and ``MLPClassifier``. They are configured in ``configs/predictors/{classifiers,regressors}/mlp.gin``
(and ``mlp_attributed.gin``), and ``configs/examples/train_mlp_optimize.gin`` is a ready-to-run experiment that
optimizes an MLP regressor:

.. code-block:: text

   MlpRegressor.params = {
       'hidden_layer_sizes': [512, 256],
       'activation': 'relu',
       'alpha': 0.001,
       'learning_rate_init': 0.001,
       'batch_size': 64,
       }

Any keyword argument of the scikit-learn estimator can be set in ``params``. Unless overridden there, the predictor
sets the following defaults:

- ``random_state`` -- the predictor's ``random_state`` (default ``42``), so weight initialization, batch
  shuffling and the early-stopping split are reproducible;
- ``early_stopping = True`` -- training stops once the score on an internal validation split (10% of the train set,
  stratified for the classifier) stops improving for 10 epochs;
- ``max_iter = 500`` -- the maximum number of epochs.

**Network architecture.** ``hidden_layer_sizes`` lists the widths of the hidden layers. Optuna cannot sample lists, so
the search space describes the architecture with scalar hyperparameters instead, which the predictor translates into
``hidden_layer_sizes``:

.. code-block:: text

   ProcessingPipeline.params_distribution = {
       'n_hidden_layers': ('int', 1, 3),
       'hidden_layer_width': ('int_log', 128, 1024),
       'layer_shape': ('categorical', ['constant', 'funnel']),
       'alpha': ('float_log', 1e-6, 1e-1),
       'learning_rate_init': ('float_log', 1e-4, 1e-2),
       'batch_size': ('categorical', [32, 64, 128, 256]),
       'activation': ('categorical', ['relu', 'tanh']),
       'early_stopping': ('categorical', [True, False]),
       'n_iter_no_change': ('categorical', [10, 25, 50])
       }

The shipped space tunes the stopping criterion rather than fixing it, so a small dataset can train on the whole fold
instead of giving up 10% of it to a noisy validation split. The ``free`` shape and widths outside 128-1024 are
available but left out, having cost trials without winning any.

``n_hidden_layers`` is the number of hidden layers and ``hidden_layer_width`` the width of the first one.
``layer_shape`` sets the widths of the following layers:

- ``constant`` -- every layer is ``hidden_layer_width`` wide, e.g. ``[512, 512, 512]``;
- ``funnel`` -- each layer is half as wide as the previous one, e.g. ``[512, 256, 128]``;
- ``free`` -- every layer gets its own width, e.g. ``[512, 96, 700]``. The widths of layers 2, 3, ... are sampled as
  ``hidden_layer_width_2``, ``hidden_layer_width_3``, ... from the ``hidden_layer_width`` distribution. These are
  conditional hyperparameters: a trial only samples the widths of the layers it has, and trials with another shape
  sample none.

Omitting ``layer_shape`` restricts the search to ``constant`` networks, and a shape can be excluded by leaving it out
of the list. ``layer_shape`` can only be sampled together with ``n_hidden_layers`` and ``hidden_layer_width``.

The same scalars can be used in ``params``, e.g. ``'n_hidden_layers': 3, 'hidden_layer_width': 512,
'layer_shape': 'funnel'``. ``n_hidden_layers`` and ``hidden_layer_width`` must be given together and cannot be combined
with ``hidden_layer_sizes``. ``layer_shape`` defaults to ``constant``, and the ``free`` shape needs exactly
``hidden_layer_width_2`` to ``hidden_layer_width_<n_hidden_layers>``. In ``hyperparams.yaml``, the architecture is
always saved as a ``hidden_layer_sizes`` list, so ``train_load_hyperparams.gin`` can reuse it.

**Featurizers.** The MLP does not scale its input features itself; the featurizer decides what the predictor
standardizes. Descriptors (``property.gin`` and the descriptor block of ``maplight.gin``) are standardized by default,
with a scaler fitted on the training data and refitted in every cross-validation fold, and bit fingerprints
(``ecfp.gin``, ``maccs.gin``, ``krfp.gin``) are binary. The count fingerprints of ``ecfp_count.gin`` and
``maplight.gin`` are left raw by default, which can slow down or destabilize training; ``minimol.gin`` embeddings are
raw too, but within a narrow range (roughly 0 to 8).

For gradient-trained models, use the ``_scaled`` configs — ``ecfp_scaled.gin``, ``ecfp_count_scaled.gin``,
``minimol_scaled.gin`` and ``maplight_scaled.gin`` — which standardize the rest of the matrix as well, the
Morgan/Avalon/ErG block on its own statistics. They set ``EcfpFeaturizer.scaler``, ``MinimolFeaturizer.scaler`` and
``MapLightFeaturizer.fingerprint_scaler``, and any scikit-learn transformer works. No scaler enters the cache key, so
a scaled and an unscaled run share one feature cache.

**Convergence warnings.** scikit-learn emits a ``ConvergenceWarning`` when training reaches ``max_iter`` before
converging. These warnings are not suppressed, and during hyperparameter optimization they can be expected for some
trials (e.g. with a low ``learning_rate_init``). Frequent warnings with the final hyperparameters suggest raising
``max_iter`` in ``params``.

**Threading.** scikit-learn MLPs have no ``n_jobs`` parameter, so the pipeline treats them as single-threaded models:
during hyperparameter optimization, each trial gets one thread (its BLAS thread pool is limited accordingly) and the
CPUs are used by running more trials concurrently. Outside of optimization, BLAS uses its default number of threads.

Attributed learning (``mlp_attributed.gin``) works as for the other models: the endpoint one-hot vector is appended to
the features.

.. _maplight-featurizer:

MapLight featurizer
-------------------

:class:`~admet_xspec.data.featurizer.MapLightFeaturizer` (``configs/featurizers/maplight.gin``) reproduces the features of
MapLight (`Notwell & Wood, 2023 <https://arxiv.org/abs/2310.00174>`_), a combination of molecular fingerprints and
descriptors evaluated on the Therapeutics Data Commons ADMET benchmark (`reference implementation
<https://github.com/maplightrx/MapLight-TDC/blob/main/maplight.py>`_). Each molecule gets four blocks of features,
concatenated in this order:

.. list-table::
   :header-rows: 1

   * - Block
     - Columns
     - Values
   * - Morgan (ECFP4) counts
     - ``morgan_n_bits`` (1024)
     - integer counts
   * - Avalon counts
     - ``avalon_n_bits`` (1024)
     - integer counts
   * - ErG pharmacophore fingerprint
     - 315
     - non-negative floats
   * - RDKit descriptors
     - 200
     - raw descriptor values

With the defaults, that is 2563 columns. The parameters, set in ``maplight.gin``, are:

.. code-block:: text

   MapLightFeaturizer.morgan_radius = 2
   MapLightFeaturizer.morgan_n_bits = 1024
   MapLightFeaturizer.avalon_n_bits = 1024

The defaults match the original implementation, and the features are tested against it. The 200 descriptors are the
fixed list used by MapLight, so new RDKit releases don't change the columns. ``property.gin`` uses a different,
larger fixed list: every descriptor RDKit 2025.03 provides (217 of them), pinned for the same reason.

.. note::

   Both lists are fixed deliberately. RDKit adds descriptors between releases, and a featurizer that read
   ``Descriptors._descList`` at call time would silently change the width and order of its features, so a model
   would read shifted columns under a different RDKit. Descriptors RDKit adds in future releases are therefore
   ignored until the list is updated, which also means retraining the models that use it. A descriptor RDKit
   *removes* raises on import instead, because that model could no longer reproduce its training features.

**Scaling.** Features are cached on disk unscaled. By default the predictor standardizes only the 200 descriptors,
with a scaler fitted on its training data (and refitted in every cross-validation fold), and passes the fingerprint
blocks through unchanged. This does not matter for tree models, but it does for the MLP and SVM
(see :ref:`mlp-predictors`), which should use ``maplight_scaled.gin``: it sets ``fingerprint_scaler``, giving the
Morgan/Avalon/ErG block its own scaler fitted on its own statistics. The original MapLight trains CatBoost on
unscaled features.

**Invalid molecules.** SMILES that RDKit cannot parse raise an error naming them, instead of being featurized as
zeros. Descriptors that fail or overflow ``float32`` (e.g. ``Ipc`` of very large molecules) are replaced with zeros,
with a warning.

**Not included.** MapLight also standardizes the regression targets (optionally log-transforming them first) and
trains CatBoost models. Neither is part of the featurizer, and neither is done by this pipeline. The MapLight + GNN variant,
which adds pre-trained GIN embeddings, is not implemented either.

.. _minimol-featurizer:

MiniMol featurizer
------------------

:class:`~admet_xspec.data.featurizer.MinimolFeaturizer` (``configs/featurizers/minimol.gin``) represents each molecule
by a 512-dimensional embedding from `MiniMol <https://arxiv.org/abs/2406.14986>`_, a pre-trained graph neural
network. Unlike the fingerprint and descriptor featurizers, it is a learned
representation, so it brings in knowledge from the data MiniMol was pre-trained on.

**Isolated environment.** MiniMol's dependencies conflict with this project's pins, so it is not installed alongside
them. It lives in its own ``uv`` environment under ``external/minimol`` and is driven as a subprocess, which must be
created once before the featurizer can be used:

.. code:: bash

   ./external/minimol/setup.sh

The script creates ``external/minimol/.venv`` from the lockfile and then embeds two test molecules to confirm the
environment works, printing ``MiniMol environment OK: (2, 512)``. If the featurizer is used before this, it raises a
``FileNotFoundError`` naming the setup script.

.. code-block:: text

   MinimolFeaturizer.env_dir = 'external/minimol'
   MinimolFeaturizer.batch_size = 1000

``env_dir`` is stored as given and resolved on each call, so a pickled predictor stays portable between checkouts.
``batch_size`` controls how many molecules the worker embeds at a time and affects memory only — neither it nor the
device changes the embeddings, so neither takes part in the featurizer's cache key. Only the checkpoint
(``minimol_v1``) does.

**Failures are loud.** The worker runs with an isolated interpreter (``python -I``) and a scrubbed environment, so the
main project's ``PYTHONPATH`` and ``VIRTUAL_ENV`` cannot leak into it. If the subprocess fails, the featurizer raises
with its stderr attached; if it returns NaN rows for some molecules, it raises naming them. Nothing is silently
embedded as zeros.

**Scaling.** The embeddings are unscaled by default, but they already sit in a narrow range (roughly 0 to 8), so they
work with the MLP and SVM without the problems the raw count fingerprints cause (see :ref:`mlp-predictors`).
``minimol_scaled.gin`` standardizes them per dimension for gradient-trained models.

.. _applicability-domain:

Applicability domain
--------------------

A model is only reliable for molecules that resemble its training data. The **applicability domain** (AD) measures
that resemblance, so predictions for unfamiliar molecules can be recognized as such. It is configured in
``configs/applicability_domains/`` and implemented in :mod:`admet_xspec.data.applicability_domain`.

**The raw measure.** :class:`~admet_xspec.data.applicability_domain.TanimotoKnnDomain` (``tanimoto_knn.gin``) scores a
molecule by its mean Tanimoto similarity (2048-bit ECFP4) to the ``k`` most similar training molecules (5 by default),
and also reports the most similar training molecule. It does not depend on the model, so it works for every featurizer
and predictor.

**The support score.** The raw similarity is hard to read on its own: what counts as "close" differs widely between
endpoints, so 0.42 means one thing for a congeneric series and another for a diverse screening set. The domain
therefore re-expresses it on a common 0-1 scale. Every training molecule is scored against the rest of the training set
(leave-one-out), and ``ad_support`` is the fraction of those molecules a query is at least as well supported as:

.. code-block:: text

   ad_support = 0.00   as well supported as the least typical training molecule
   ad_support = 0.50   as well supported as the median training molecule
   ad_support = 1.00   as well supported as the most typical training molecule

This is the inverse of ``np.percentile`` over the leave-one-out scores, evaluated on a fixed grid of 1001 percentile
knots (0.1-percentile resolution) and linearly interpolated in between. Because the scale is defined by the training
distribution rather than by the batch being scored, the numbers are comparable across endpoints, models and runs.
Duplicate training SMILES are counted once.

**Deciles.** ``ad_support_decile`` bins the score into tenths: decile :math:`d` holds the molecules whose support falls
in :math:`((d-1)/10,\, d/10]`, so 1 is the least supported tenth of the training distribution and 10 the best. Deciles
are the unit the calibration report and the logs are written in, because they are coarse enough to carry metrics and
still comparable between runs.

.. code-block:: text

   TanimotoKnnDomain.k = 5
   TanimotoKnnDomain.threshold_percentile = 5.0
   TanimotoKnnDomain.reference_sources = None   # e.g. ['AChE_human_pIC50'] to ignore augmenting data

``threshold_percentile`` (5 by default) sets ``threshold_``, the raw similarity at that percentile of the reference
molecules' leave-one-out scores. It is the one knot the support scale is pinned to exactly, so that floating-point
interpolation cannot move a molecule across it. It is **not** a verdict on any molecule: nothing in the pipeline
classifies predictions as in or out of the domain, and no boolean of that kind is written anywhere.

.. note::

   Support measures *support*, not accuracy. It tracks error well in aggregate and only weakly for any individual
   molecule, so a molecule in decile 2 is not necessarily mispredicted — the model is merely extrapolating there. This
   is why the per-decile metrics below, not the score of a single molecule, are what tell you where a given model
   stops being reliable.

**Calibration.** A scale alone does not show that support matters for a given model. Each model therefore gets a
calibration report: its test-set metrics **per decile of the support score**. If the metrics do not deteriorate towards
the low deciles, support is not informative for that model. The report is computed with ``model.pkl``, the model
trained on the train split, and saved as ``calibration.yaml``:

.. code-block:: yaml

   domain: tanimoto_knn_domain_1f43c
   threshold: 0.187                    # raw similarity at `threshold_percentile`
   reference_score_quantiles:          # leave-one-out scores of the training molecules
     p5: 0.187
     p25: 0.241
     p50: 0.303
     p75: 0.388
     p95: 0.561
   n_test: 412
   support_deciles:                    # the headline: metrics per tenth
     - decile: 1
       support_range: [0.0, 0.1]
       n: 54
       metrics: {r2: 0.21, rmse: 0.98, ...}
     - ...
   similarity_bins:                    # quartiles of the raw similarity
     - similarity_range: [0.09, 0.22]
       n: 103
       metrics: {...}

The ``support_deciles`` edges are fixed by the training distribution, which is what makes them comparable across
models. ``similarity_bins`` adds quartiles of the raw similarity for reference, but their edges are quantiles of
*this* test set and so do not transfer. A subset of fewer than two molecules, or one where a metric is undefined
(e.g. ROC-AUC of a single-class subset), gets ``metrics: null`` and a ``note`` saying why.

Random splits leave few test molecules in the low deciles, so scaffold splits give more informative calibrations.

**Storage.** A fitted domain depends only on the training data, so it is saved once per split and shared by every model
trained on it. Each model keeps only its calibration:

.. code-block:: text

   data/cache/splits/<data_cache_key>/applicability_domain/<domain_key>/
       domain.pkl           # fitted on the train split; used with model.pkl
       domain_refit.pkl     # fitted on train + test; used with model_final_refit.pkl
   data/cache/models/<model_cache_key>/<data_cache_key>/applicability_domain/<domain_key>/
       calibration.yaml

**During training.** Set the flag and configure the domain in the experiment config:

.. code-block:: text

   include 'configs/applicability_domains/tanimoto_knn.gin'
   ProcessingPipeline.applicability_domain = %applicability_domain
   ProcessingPipeline.do_fit_applicability_domain = True

The domains are fitted and the model calibrated right after evaluation, before the refit. The domain is saved with the
split, so the split must be cached (``do_dump_train_test = True``).

**For models trained earlier.** Domains need only the cached split, and calibration also needs ``model.pkl``. There are
two ways to add them:

- ``applicability_domain.py`` processes every cached model, or those matching glob patterns of their cache keys:

  .. code-block:: bash

     python applicability_domain.py --models 'AChE_human_pIC50_*' --splits 'scaffold_*'

  Each split's domain is fitted once (both ``domain.pkl`` and ``domain_refit.pkl``), then every model with a
  ``model.pkl`` is calibrated against it.

  .. list-table::
     :header-rows: 1
     :widths: 30 20 50

     * - Option
       - Default
       - Description
     * - ``--cfg`` / ``-c``
       - ``configs/applicability_domains/tanimoto_knn.gin``
       - Gin config of the applicability domain.
     * - ``--data-interface-cfg``
       - ``configs/data_interface/data_interface.gin``
       - Gin config of the data interface, i.e. where the cache lives.
     * - ``--models``
       - ``*``
       - Glob pattern over model cache keys.
     * - ``--splits``
       - ``*``
       - Glob pattern over split (data) cache keys.
     * - ``--no-calibrate``
       - off
       - Only fit the domains; skip calibrating them against saved models.
     * - ``--override-cache``
       - off
       - Refit domains and recalibrate even if they are already saved.
     * - ``--log-level``
       - ``INFO``
       - One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.
- To process a single experiment, swap its processing plan for ``configs/processing_plans/fit_applicability_domain.gin``
  and add the three lines above. The plan neither loads data nor trains; it uses the cache keys of the experiment.

Inference fits a missing domain on first use as well (see :doc:`inference`), but it cannot calibrate it.

Where are the models saved?
---------------------------

.. admonition:: Goals
   :class: tip

   After reading this section, you will understand the contents of a
   successful training run outputted to ``data/cache``.

Models are outputted to ``data/cache/models``. Let's look at an example of
the result of a :class:`~admet_xspec.processing_pipeline.ProcessingPipeline` run that successfully trained a
model:

.. code-block:: text

   AChE_human_pIC50_LightGBM_clf_ecfp_featurizer_4b52a
   └── scaffold_7764c_tanimoto_5p_filter_dfa1b_91da5
       ├── applicability_domain
       │   └── tanimoto_knn_domain_1f43c
       │       └── calibration.yaml
       ├── bootstrap_data.yaml
       ├── hyperparams.yaml
       ├── metrics.yaml
       ├── model_final_refit.pkl
       ├── model_metadata.yaml
       ├── model.pkl
       ├── operative_config.gin
       └── training_log
           └── console.log

Let us now discuss the contents of each of these files:

#. ``applicability_domain/<domain_key>/calibration.yaml`` contains the test metrics of ``model.pkl`` inside and outside
   its applicability domain (only with ``do_fit_applicability_domain = True``; see :ref:`applicability-domain`).

#. ``bootstrap_data.yaml`` contains the value of every metric for every bootstrap resample of the test set
   (only with ``do_get_metrics_confidence_interval = True``).

#. ``hyperparams.yaml`` contains the hyperparameters used to train the model. If
   hyperparameter optimization was performed, this file will contain the
   best hyperparameters found during that process.

#. ``metrics.yaml`` contains the evaluation metrics for the model on the test set and, if enabled,
   the bootstrap-derived confidence intervals for each metric.

#. ``model_final_refit.pkl`` is a binary file containing the model refit on the entire train+test dataset
   (only with ``do_refit_final_model = True`` and ``do_save_trained_model = True``).

#. ``model_metadata.yaml`` contains some useful metadata about the model, including the exact components of
   the :class:`~admet_xspec.processing_pipeline.ProcessingPipeline` config used to train it.

#. ``model.pkl`` is a binary file containing the model trained on the train set only
   (only with ``do_save_trained_model = True``).

#. ``operative_config.gin`` is a copy of the full contents of the general ``gin`` config file used to train the model.

#. ``training_log/console.log`` contains the console output of the training process, including any warnings or errors.

Directory naming convention
---------------------------

The directory name (``AChE_human_pIC50_LightGBM_clf_ecfp_featurizer_4b52a``) for the model is composed of:

- The test-origin dataset's friendly name: ``AChE_human_pIC50``
- The model name: ``LightGBM_clf`` (a classifier, in this case)
- The featurizer name: ``ecfp_featurizer``
- The featurizer's "hash code", a result of MD5 hashing its parameters:
  ``4b52a``

Attributed models get an additional ``attributed_`` prefix. Model hyperparameters are **not** part of the name, so
retraining the same model with different hyperparameters on the same data overwrites the previous results.

The directory name (``scaffold_7764c_tanimoto_5p_filter_dfa1b_91da5``) for the data that resulted in this model being trained
(one model can have multiple such subdirectories) follows suit and is
composed of:

- The splitter key, containing the splitter type and its hashed parameters:
  ``scaffold_7764c``
- The filter key, again with a hash code of the filter's parameters (including its fingerprint):
  ``tanimoto_5p_filter_dfa1b`` (``nofilter`` if no filter was used)
- A hash code of the dataset list, the test-origin dataset and the task setting: ``91da5``

The same key is used for the train-test split saved in ``data/cache/splits``.

.. note::

   All of this hashing is done to aid tracking of models in a more
   organized way than simply appending the date to their name. As shown in
   the example above, there is plenty of metadata to go along with this
   technique, which was covered in :ref:`arriving-at-the-prepared-dataset`.
