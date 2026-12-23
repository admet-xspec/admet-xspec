Portable model bundles
======================

:doc:`inference` runs models inside this repository. That requires its gin configs, its cache layout and its pinned
dependencies — right for experiments, wrong for a project that only wants predictions and cannot adopt
``numpy==2.3.3`` and ``scikit-learn==1.7.2``.

A **bundle** is the portable form of a trained model: everything needed to predict, and nothing that ties the result
to this repository. This page covers producing one. Reading one is the job of **mini-xspec**, a separate package
documented in :doc:`mini_xspec`.

What a bundle is
----------------

A bundle is a plain directory, not an archive:

.. code-block:: text

   bundles/logd/
       manifest.json      # the model description: task, featurizer, scaler, provenance, versions
       estimator.joblib   # the fitted estimator, pickled on its own
       arrays.npz         # scaler parameters and the applicability-domain reference set
       reference.csv      # molecules with the predictions made at export time

``arrays.npz`` is written only when there is something to put in it, so a model with neither a scaler nor a domain
produces a three-file bundle.

The key property is that **nothing in a bundle refers to this package**. ``estimator.joblib`` holds only the
third-party estimator object — a scikit-learn, LightGBM or XGBoost instance — so unpickling it needs neither
ADMET-XSpec nor its module paths. The feature pipeline, the scaler parameters and the applicability domain are all
written as data: JSON descriptions and plain arrays, with ``arrays.npz`` read back with ``allow_pickle=False``.

``manifest.json`` records the endpoint name (``task``, which is also the prediction column name), the task setting, the
featurizer and scaler specifications, the estimator class, the one-hot endpoint map for attributed models, the
applicability-domain specification, the provenance of the export, and the library versions it was exported with. It
carries ``schema_version: 1``; a bundle with a different schema version, or with manifest fields the reading
mini-xspec does not know, is refused with a message saying so rather than being read approximately.

``reference.csv`` is what makes a bundle self-checking: it holds a couple of dozen molecules with the predictions
this model made for them at export time, which mini-xspec re-predicts on every load
(:ref:`bundle-verification`).

.. _exporting-a-bundle:

Exporting a bundle
------------------

.. code-block:: bash

   python -m scripts.export_bundle \
       --model-key LogD_MoleculeNet_LightGBM_reg_maplight_featurizer_2d9ee \
       --data-key  scaffold_7764c_nofilter_15c7f \
       --name logd --out bundles

   # with its applicability domain, if one is fitted for the split
   python -m scripts.export_bundle --model-key ... --data-key ... \
       --domain-key tanimoto_knn_domain_1f43c --name logd --out bundles

   # or every model in the cache
   python -m scripts.export_bundle --all --out bundles

The two keys are the model's cache keys, as described in :ref:`cache-keys`.

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Option
     - Default
     - Description
   * - ``--model-key``
     - --
     - Model cache key to export. Requires ``--data-key``.
   * - ``--data-key``
     - --
     - Data (split) cache key of that model.
   * - ``--all``
     - off
     - Export every model in the cache. Cannot be combined with ``--name``.
   * - ``--name``
     - ``<model-key>__<data-key>``
     - Name of the bundle directory.
   * - ``--out``
     - ``bundles``
     - Directory to write the bundles into.
   * - ``--domain-key``
     - ``None``
     - Applicability-domain cache key to include, e.g. ``tanimoto_knn_domain_1f43c``.
   * - ``--no-refit``
     - off
     - Export ``model.pkl`` (train split only) instead of ``model_final_refit.pkl``.
   * - ``--compress``
     - ``3``
     - joblib compression level, 0-9.
   * - ``--overwrite``
     - off
     - Replace an existing bundle directory.
   * - ``--cfg``
     - ``configs/data_interface/data_interface.gin``
     - Gin config providing the data interface, i.e. where the cache lives.
   * - ``--log-level``
     - ``INFO``
     - One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.

Each model prints ``OK <path>`` or ``FAIL <name>: <message>``, followed by a count; the exit status is non-zero if any
export failed. Bundles are built in a staging directory and moved into place with an atomic rename, so an interrupted
export never leaves a half-written bundle behind.

From Python, :func:`~admet_xspec.export.export_cached_model` does the same for a model in the cache, and
:func:`~admet_xspec.export.export_bundle` exports a predictor you already hold.

Exporting the applicability domain
----------------------------------

A bundle can carry its applicability domain, so that predictions made elsewhere are scored for distance to the
training data exactly as ``predict.py`` scores them — identical scores, deciles and nearest training molecules. The
bundle carries the domain's own reference fingerprints and support grid, and mini-xspec re-implements the same
scoring over them.

A domain belongs to a *split*, not to a model (see :doc:`applicability_domain`), and it has to be fitted before it
can be exported. Export **fails** with a message naming the domain if it is not fitted, rather than quietly
producing a bundle without one; fit it first with ``applicability_domain.py``
(:ref:`fitting-domains-later`). Without ``--domain-key`` the bundle simply has no domain and no
``<task>_ad_*`` columns.

Two consequences worth weighing before exporting one:

- The reference fingerprints are the largest part of most bundles. A consumer that does not need the domain columns
  can load without them (:doc:`mini_xspec`), but the bytes are still in the directory.
- A reference set is a list of training SMILES. **A model trained on data that cannot be redistributed should not
  have its domain exported either**, because exporting it redistributes those structures.

A bundle exported before the support grid existed carries only ``ad_similarity`` and ``ad_nearest_smiles``; it
reports no ``ad_support`` rather than guessing one, so re-export it to get the full set.

.. _bundle-support-matrix:

What a bundle can carry
-----------------------

Not every trained model can be exported. A model that cannot be represented raises at export time with a message
naming the reason, rather than producing a bundle that predicts differently.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Component
     - Supported
   * - Featurizers
     - MapLight, ECFP (bits or counts), RDKit property descriptors, property+ECFP, MACCS. **Klekota-Roth is not
       exportable**: its SMARTS keys would have to be embedded in the bundle, which the exporter does not do yet.
       MiniMol has no bundle representation either — its embeddings come from a separate environment
       (see :ref:`minimol-featurizer`), which a bundle cannot carry.
   * - Scalers
     - ``StandardScaler``, alone or wrapped in the tail scaler that standardizes only the trailing descriptor columns.
       Exported as ``mean_``/``scale_`` arrays, never pickled.
   * - Applicability domains
     - :class:`~admet_xspec.data.applicability_domain.TanimotoKnnDomain`, and only when fitted.
   * - Estimators
     - Random forest, SVM, LightGBM, XGBoost and MLP, for regression and binary classification. There is no
       multiclass path.
