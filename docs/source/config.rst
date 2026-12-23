Configuring an experiment
=========================

ADMET-XSpec is configured exclusively through ``gin`` files. If you are unfamiliar with ``gin``,
we encourage you to take a brief look at the official `gin-config user guide`_ for a nice introduction.

.. _`gin-config user guide`: https://github.com/google/gin-config/blob/master/docs/index.md

General run config structure
----------------------------

In ADMET-XSpec, each experimental setup is to be defined using one single ``gin`` file, which we will refer to as the
**general config** file. The config file controls data flow through the pipeline, splitters, featurizers, filters, and ML predictors.

**The general config is composed of several smaller config files,** invoked using the ``include`` command, each defining
a single component of the pipeline.

.. note::
   ``include`` imports another gin file into the current config. This is how small reusable config
   fragments are combined into one experiment definition. The ``gin`` config files were meant to be composed,
   not copied.

**A template for a general config file** (``configs/examples/experiment_template.gin``) **looks like this:**

.. code-block:: text

   #=====================[ADMET-XSpec]=====================#
   #----------------------[pipeline]-----------------------#

   include 'configs/processing_plans/...'
   include 'configs/splitters/...'
   include 'configs/featurizers/...'
   include 'configs/sim_filters/...'
   include 'configs/predictors/...'
   include 'configs/applicability_domains/...'            # required by the `train*` processing plans

   #------------------------[data]-------------------------#

   ProcessingPipeline.datasets = [
      '..._friendly_name_1',
      '..._friendly_name_2'
   ]

   ProcessingPipeline.test_origin_dataset = '..._friendly_name_1'
   ProcessingPipeline.task_setting = '...'

   #========================================================#
   # Advanced gin config settings
   include 'configs/data_interface/data_interface.gin'
   ProcessingPipeline.hyperparams_source_sim_filter = None
   ProcessingPipeline.data_interface = %data_interface
   ProcessingPipeline.splitter = %splitter
   ProcessingPipeline.featurizer = %featurizer
   ProcessingPipeline.sim_filter = %sim_filter
   ProcessingPipeline.predictor = %predictor
   ProcessingPipeline.applicability_domain = %applicability_domain

To fill in the template:

1. Choose an appropriate processing plan for your workflow.

   - ``train.gin`` for a standard training run with fixed hyperparameters.
   - ``train_optimize.gin`` when hyperparameter optimization is part of the run.
   - ``train_load_hyperparams.gin`` when the model should load previously optimized hyperparameters.
   - ``split.gin`` when you only need the dataset splitting stage.
   - ``normalize.gin`` when you only need to prepare (clean, filter and label) the raw datasets.

   If you are unsure, consult the :doc:`processing_plans` section for a description of the available plans.
2. Include gin files representing the chosen splitter type, featurizer, similarity filter, predictor and
   applicability domain. The ``train*`` plans set ``do_fit_applicability_domain = True``, so a domain has to be
   configured or the pipeline refuses to start. To train without one, include
   ``applicability_domains/none.gin`` **and** set ``ProcessingPipeline.do_fit_applicability_domain = False``
   (see :doc:`applicability_domain`).
3. Set the dataset list using the datasets' friendly names. The list of all friendly names identified in the
   ``data/datasets/`` directory can be found in the ``data/datasets/registry.txt`` text file, and the datasets
   shipped with the repository are catalogued in :doc:`datasets`.
   A friendly name usually appears there twice, because the same name is shared by the ``regression`` and the
   ``binary_classification`` variant of a dataset (see :doc:`sourcing_data`).
4. Set ``ProcessingPipeline.test_origin_dataset`` to the friendly name of the dataset that should populate the test set.
   All other datasets in the list are treated as **augmenting** datasets and only ever enter the train set.
5. Set ``ProcessingPipeline.task_setting`` to match the task type (``"binary_classification"`` or ``"regression"``).
   Together with the friendly names, it selects which dataset directories are loaded.

Component config files
----------------------

Each component of the ``ProcessingPipeline`` is represented by a gin file in ``configs/``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Directory
     - Contents
   * - ``processing_plans/``
     - Which pipeline steps to run (:doc:`processing_plans`).
   * - ``splitters/``
     - ``random.gin`` and ``scaffold.gin`` (:ref:`splitters`).
   * - ``featurizers/``
     - Fingerprints, descriptors and embeddings (:ref:`featurizers`). Do not include files from ``proprietary/``
       directly; they are used internally by the similarity filters and applicability domains.
   * - ``sim_filters/``
     - ``none.gin`` and the Tanimoto filters (:ref:`similarity-filters`).
   * - ``predictors/``
     - ``classifiers/`` and ``regressors/``, each with ``lgbm.gin``, ``mlp.gin``, ``rf.gin`` and ``svm.gin``
       (:ref:`predictors`), their ``*_attributed.gin`` variants (:ref:`attributed-learning`), and the search spaces
       in ``optimization/``. The MLP and the SVM need scaled features (:ref:`feature-scaling`).
   * - ``applicability_domains/``
     - ``tanimoto_knn.gin`` and ``none.gin`` (:doc:`applicability_domain`).
   * - ``data_interface/``
     - Locations of the data and cache directories (:doc:`cache`).
   * - ``examples/``
     - Ready-to-run experiments (:doc:`quickstart`) and the template above.

Advanced ``ProcessingPipeline`` settings
----------------------------------------

The following optional parameters can be added to the general config:

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Parameter
     - Default
     - Description
   * - ``override_cache``
     - ``False``
     - Regenerate prepared datasets and train-test splits even if they exist in cache (see :doc:`cache`).
   * - ``manual_train_splits`` / ``manual_test_splits``
     - ``None``
     - Lists of friendly names of previously saved splits (see ``data/cache/splits/registry.txt``). Used instead of
       automatic splitting when ``datasets`` is empty; this requires a processing plan with
       ``do_load_datasets = False``.
   * - ``hyperparams_source_sim_filter``
     - ``None``
     - With ``train_load_hyperparams.gin``, the similarity filter of the run whose hyperparameters should be loaded
       (see :ref:`reusing-optimized-hyperparams`).
   * - ``ci_n_bootstraps``
     - ``1000``
     - Number of bootstrap resamples of the test set used for metric confidence intervals.
   * - ``ci_percentiles``
     - ``95.0``
     - Width of the confidence intervals, in percent.
   * - ``n_cpus``
     - all available
     - CPU budget of the run. If not set, the smallest of ``SLURM_CPUS_PER_TASK``, the CPU affinity mask and
       ``os.cpu_count()``.
   * - ``n_optim_jobs``
     - ``-1``
     - Number of concurrent Optuna trials; ``-1`` lets the pipeline split the CPU budget automatically.
   * - ``n_threads_per_trial``
     - ``None``
     - Threads per model during optimization; ``None`` lets the pipeline decide.
