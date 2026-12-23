Training and hyperparameter optimization
========================================

A training run is one execution of :class:`~admet_xspec.processing_pipeline.ProcessingPipeline`, described by a single
gin file (:doc:`config`) and driven by a processing plan (:doc:`processing_plans`). This chapter covers what happens
between a prepared dataset and a saved model. The components it uses are described in :doc:`components` and
:doc:`applicability_domain`; where the results land, and how their directories are named, in :doc:`cache`.

Augmenting the train set
------------------------

As the aim of ADMET-XSpec is exploring the usability of non-human ADMET data in the human drug development
process, **the test sets that the ML models are evaluated on are typically human-only data.** The train-test
split is therefore performed on the test-origin (human) dataset only (:ref:`splitters`). If any augmenting datasets
(e.g. rat, mouse) are to be included, only the human train set is augmented by concatenation with the new data.
Every row keeps the friendly name of its dataset in the ``source`` column, which is what makes
:ref:`similarity filtering <similarity-filters>` and :ref:`attributed-learning` possible.

.. _attributed-learning:

Attributed learning
-------------------

When the train set combines several datasets, a model can be told which one each molecule comes from. This lets it
learn the differences between the sources, and may improve its performance on the target one.

Each data point :math:`(\mathbf{x}, y, a)` has, besides its features :math:`\mathbf{x} \in \mathbb{R}^d` and label
:math:`y`, an attribute :math:`a`: the friendly name of its dataset. With :math:`m` datasets, the attribute is encoded
as a one-hot vector :math:`\mathbf{e}_{a} \in \{0,1\}^m`, and the model is trained on the concatenated vectors
:math:`\hat{\mathbf{x}} = [\mathbf{x}, \mathbf{e}_{a}] \in \mathbb{R}^{d+m}`.

To enable it, use one of the ``*_attributed.gin`` predictor configs, which set ``do_attributed_learning = True``.
Attributed models need a ``source`` column at inference time as well (:doc:`inference`).

Hyperparameter optimization
---------------------------

With ``train_optimize.gin``, the pipeline searches for hyperparameters with `Optuna <https://optuna.org/>`_ (TPE
sampler) before training the final model. The search space lives next to the predictor config:

- ``configs/predictors/classifiers/optimization/{model_name}_hyperparams.gin``
- ``configs/predictors/regressors/optimization/{model_name}_hyperparams.gin``

Each predictor config includes its own, so including ``lgbm.gin`` already brings in the space below:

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
distribution to sample from. Each tuple is translated into an Optuna ``suggest_*`` call:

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

Sampled values override the predictor's ``params``; the ones not searched keep their config values (e.g. LightGBM's
``subsample_freq = 1``, without which ``subsample`` has no effect). ``n_optim_iter`` is the number of trials and
``target_metric`` the metric to optimize, maximized or minimized as appropriate. Supported metrics are the evaluation
metrics of the task, listed under `Metrics`_.

Shipped search spaces
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 16 68

   * - Predictor
     - Trials
     - Searched
   * - ``rf``
     - 250
     - ``n_estimators``, ``max_depth``, ``min_samples_split``, ``min_samples_leaf``, ``max_features``; the classifier
       also searches ``criterion``.
   * - ``lgbm``
     - 1000
     - ``n_estimators``, ``learning_rate``, ``num_leaves``, ``min_child_samples``, ``colsample_bytree``,
       ``subsample``, ``reg_lambda``, ``reg_alpha``. ``max_depth`` stays at ``-1`` and ``num_leaves`` controls tree
       size, as LightGBM recommends: searching both would let a shallow depth cap the leaves.
   * - ``svm``
     - 250
     - ``C``, ``gamma``, ``kernel`` (``rbf`` only).
   * - ``mlp``
     - 1000
     - The architecture (see :ref:`mlp-predictors`), plus ``alpha``, ``learning_rate_init``, ``batch_size``, ``activation``,
       ``early_stopping`` and ``n_iter_no_change``.

What the folds are drawn from
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each trial is scored by ``n_optim_cv_folds``-fold cross-validation (5 by default) **over the whole train set, after
augmentation and filtering.** Non-human rows therefore sit in the validation folds as well as the training folds, and
the hyperparameters that win are the ones that fit the mixed-species data best — not necessarily the ones that
predict human data best. The test set takes no part in the search.

To select hyperparameters on human data alone, use ``train_load_hyperparams.gin`` (see
:ref:`reusing-optimized-hyperparams`).

Folds are shuffled with the predictor's ``random_state`` (42). For classification they are stratified: on the
``(source, class)`` pair where every such group has at least ``n_optim_cv_folds`` members, and on the class alone
otherwise, which is logged as a warning. A fold missing the minority class would make ROC-AUC and PR-AUC undefined, so
too few samples of either class raises rather than producing a silent ``nan``.

Scalers are refitted inside every fold, on that fold's training part only (see :ref:`feature-scaling`).

Metrics
-------

The model is trained on the train set and evaluated on the held-out test set. Which metrics are computed follows from
the task setting:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Task
     - Metric
     - Computed from
   * - classification
     - ``roc_auc``, ``pr_auc``
     - the predicted probability of class ``1``
   * - classification
     - ``accuracy``, ``f1``, ``precision``, ``recall``
     - hard labels, thresholding that probability at 0.5
   * - regression
     - ``mse``, ``rmse``, ``mae``, ``r2``
     - the predicted values (scikit-learn)
   * - regression
     - ``spearman``
     - the predicted values (SciPy rank correlation)

With ``do_get_metrics_confidence_interval = True``, each metric also gets a percentile-bootstrap confidence interval:
the test set is resampled with replacement ``ci_n_bootstraps`` times (1000 by default), every metric is recomputed on
each resample, and the bounds are the ``(100 - ci_percentiles) / 2`` and the matching upper percentile of that
distribution — a 95% interval by default. The resampling is seeded from the predictor's ``random_state``, so the
interval is reproducible. Every resample's values are kept in ``bootstrap_data.yaml``, so the distribution can be
re-examined without retraining.

``metrics.yaml`` holds the result:

.. code-block:: yaml

   metrics:
     mse: 0.712
     rmse: 0.844
     mae: 0.641
     r2: 0.583
     spearman: 0.771
   percentile_95_ci:
     mse: [0.602, 0.838]
     rmse: [0.776, 0.915]
     mae: [0.588, 0.698]
     r2: [0.502, 0.655]
     spearman: [0.724, 0.812]

The ``percentile_95_ci`` key is named after ``ci_percentiles``, and is absent when the intervals were not computed.
These are test-set metrics for the whole test set; for metrics broken down by how well the training data supports each
molecule, see :doc:`applicability_domain`.

What a finished run writes
--------------------------

Models are written to ``data/cache/models``. A successful run of
:class:`~admet_xspec.processing_pipeline.ProcessingPipeline` leaves:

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

The two directory names are the model's **cache keys**; :doc:`cache` explains how they are composed and how to use
them to select a model for inference.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - File
     - Contents
   * - ``applicability_domain/<domain_key>/calibration.yaml``
     - Test metrics of ``model.pkl`` per decile of the applicability score (see :doc:`applicability_domain`). Only
       with ``do_fit_applicability_domain = True``.
   * - ``bootstrap_data.yaml``
     - Every metric's value on every bootstrap resample of the test set. Only with
       ``do_get_metrics_confidence_interval = True``.
   * - ``hyperparams.yaml``
     - The hyperparameters the model was trained with — the best ones found, if the run optimized them.
   * - ``metrics.yaml``
     - Test-set metrics and, if enabled, their confidence intervals.
   * - ``model.pkl``
     - The model trained on the train split only. Only with ``do_save_trained_model = True``.
   * - ``model_final_refit.pkl``
     - The model refit on train + test. Only with ``do_refit_final_model = True`` **and**
       ``do_save_trained_model = True``.
   * - ``model_metadata.yaml``
     - Metadata about the model, including the exact components of the
       :class:`~admet_xspec.processing_pipeline.ProcessingPipeline` config it was trained with.
   * - ``operative_config.gin``
     - The full gin configuration the run resolved to, as executed.
   * - ``training_log/console.log``
     - Console output of the run, including warnings and errors.

Both pickles carry their featurizer and their fitted scaler, so inference needs no featurizer config
(see :doc:`inference`).
