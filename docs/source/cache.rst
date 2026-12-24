The cache layout
================

Almost everything ADMET-XSpec computes is written to disk and reused: prepared datasets, train-test splits, feature
matrices, models, applicability domains and predictions. The directory names are not incidental — a model is
*selected* for inference by the two cache keys that name its directories (:doc:`inference`), and a bundle is
exported by the same pair (:doc:`bundles`). This page is the reference for where things land, how the names are
built, and what to delete when something changes.

Where everything lives
----------------------

Two roots, both set in ``configs/data_interface/data_interface.gin`` and read by
:class:`~admet_xspec.data.data_interface.DataInterface`:

.. code-block:: text

   DataInterface.dataset_dir = 'data/datasets'
   DataInterface.cache_dir   = 'data/cache'

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Path
     - Contents
   * - ``data/datasets/<your layout>/``
     - One directory per dataset: the raw ``.csv``, its ``params.yaml``, and — once prepared —
       ``prepared_data.csv`` and ``preparation_log`` (:ref:`the-prepared-dataset`).
   * - ``data/datasets/registry.txt``
     - Every friendly name found under ``data/datasets``, regenerated on each run.
   * - ``data/cache/splits/<data_cache_key>/``
     - A train-test split: ``train/`` and ``test/``, each with ``data.csv`` and a ``params.yaml``, plus the
       run's resolved config and log.
   * - ``data/cache/splits/<data_cache_key>/applicability_domain/<domain_key>/``
     - ``domain.pkl`` and ``domain_refit.pkl``, fitted once per split and shared by every model trained on it
       (:doc:`applicability_domain`).
   * - ``data/cache/splits/registry.txt``
     - The friendly names of the cached splits, for ``manual_train_splits`` / ``manual_test_splits``.
   * - ``data/cache/models/<model_cache_key>/<data_cache_key>/``
     - One trained model: the pickles, ``metrics.yaml``, ``hyperparams.yaml`` and the rest
       (:doc:`training`).
   * - ``data/cache/predictions/<input file>/<model_cache_key>/<data_cache_key>/``
     - ``predictions.csv`` and, if evaluated, ``metrics.yaml`` (:doc:`inference`).
   * - ``data/cache/.locks`` and ``data/cache/.staging``
     - File locks, and the staging area results are built in before being moved into place with one atomic
       rename. Nothing to edit; concurrent runs never see a half-written split or bundle.

.. _cache-keys:

How the cache keys are built
----------------------------

A trained model is addressed by two directory names, nested one inside the other.

**The model cache key** — ``AChE_human_pIC50_LightGBM_clf_ecfp_featurizer_4b52a``:

- the test-origin dataset's friendly name: ``AChE_human_pIC50``;
- the model name: ``LightGBM_clf`` (a classifier, in this case);
- the featurizer name: ``ecfp_featurizer``;
- the featurizer's "hash code", an MD5 hash of its parameters: ``4b52a``.

Attributed models get an additional ``attributed_`` prefix. Model hyperparameters are **not** part of the name, so
retraining the same model with different hyperparameters on the same data overwrites the previous results.

**The data cache key** — ``scaffold_7764c_tanimoto_5p_filter_dfa1b_91da5``. One model can have several, one per
split it was trained on:

- the splitter key, its type and a hash of its parameters: ``scaffold_7764c``;
- the filter key, with a hash of the filter's parameters including its fingerprint:
  ``tanimoto_5p_filter_dfa1b`` (``nofilter`` if no filter was used);
- a hash of the dataset list, the test-origin dataset and the task setting: ``91da5``.

The data cache key also names the train-test split in ``data/cache/splits``, which is what lets a split — and the
applicability domain fitted on it — be shared by every model trained from it.

Because the keys are built from parameters, changing a parameter produces a *new* directory instead of overwriting
the old one. Two runs that differ only in ``test_size``, or only in the similarity filter, coexist in the cache and
can be compared.

.. _feature-cache:

The feature cache
-----------------

Feature matrices are cached separately from the rest, keyed by the featurizer's name and a hash of its parameters,
so that two runs sharing a featurizer compute each molecule once. Unlike the other caches, this one does **not**
live under ``data/cache``. :func:`~admet_xspec.data.featurizer.fp_cache_dir` resolves it in order from:

#. gin: ``fp_cache_dir.path = '/some/path'``;
#. the environment: ``$ADMET_FP_CACHE_DIR``;
#. the system temp directory, as ``<tmp>/admet_fp_cache``.

The default is deliberately disposable — deleting it costs only recomputation. Point it at shared storage when the
temp directory is node-local, as it is on SLURM, or the cache will not survive between jobs. No scaler enters the
key, so a scaled and an unscaled run share one feature cache (:ref:`feature-scaling`). Featurizer caching is off
during inference.

Invalidating the cache
----------------------

.. important::

   After changing a dataset's ``params.yaml``, its ``prepared_data.csv`` is **not** regenerated automatically. Delete
   it — along with the splits and models built from it — or run with ``ProcessingPipeline.override_cache = True``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - To invalidate
     - Do
   * - One prepared dataset
     - Delete its ``prepared_data.csv``.
   * - Every prepared dataset
     - ``python -m scripts.clear_prepared_data_cache`` (asks for confirmation first).
   * - Prepared data and splits of one run
     - Set ``ProcessingPipeline.override_cache = True`` for that run.
   * - One split, or one model
     - Delete its directory under ``data/cache/splits`` or ``data/cache/models``.
   * - A fitted applicability domain
     - ``python applicability_domain.py --override-cache`` (:doc:`applicability_domain`), or delete the
       ``applicability_domain/`` directory inside the split.
   * - Cached features
     - Delete the feature cache directory above. It is rebuilt on the next run.

``override_cache`` is accepted by :class:`~admet_xspec.processing_pipeline.ProcessingPipeline`, by
:class:`~admet_xspec.inference_pipeline.InferencePipeline` (where it also refits the applicability domain) and by
``applicability_domain.py``.
