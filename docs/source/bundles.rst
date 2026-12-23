===================================
Portable model bundles (mini-xspec)
===================================

:doc:`inference` runs models inside this repository. That requires its gin configs, its cache layout and its pinned
dependencies — right for experiments, wrong for a project that only wants predictions and cannot adopt
``numpy==2.3.3`` and ``scikit-learn==1.7.2``.

A **bundle** is the portable form of a trained model: everything needed to predict, and nothing that ties the result
to this repository. **mini-xspec** is the small package that reads one. It declares version *ranges* instead of pins,
has no gin, no Optuna, no pipelines and no caches, and installs next to whatever the consuming project already uses.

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
carries ``schema_version: 1``; a bundle with a different schema version, or with manifest fields this mini-xspec does
not know, is refused with a message saying so rather than being read approximately.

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

Installing mini-xspec
---------------------

mini-xspec is not published to PyPI. Install it from a checkout of this repository, or straight from git:

.. code-block:: bash

   pip install ./admet-xspec/mini-xspec
   pip install "mini-xspec[lightgbm] @ git+https://github.com/admet-xspec/admet-xspec#subdirectory=mini-xspec"

It needs Python 3.10 or newer and depends on ``numpy>=1.26,<3``, ``pandas>=2.0,<3``, ``rdkit>=2023.9``,
``scikit-learn>=1.3,<2`` and ``joblib>=1.3``. The ``lightgbm``, ``xgboost`` and ``all`` extras match the estimator the
bundle holds; random forests, SVMs and MLPs need nothing beyond the base dependencies.

.. note::

   A version *range* is not a promise that the numbers match. scikit-learn does not guarantee pickle compatibility
   across minor versions, and RDKit changes featurization occasionally. The ranges say what is plausible; the
   verification below is what actually checks it, in your environment.

Predicting
----------

.. code-block:: python

   from mini_xspec import Predictor, PredictorSet

   logd = Predictor.from_bundle("bundles/logd", n_threads=1)
   logd.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])

   panel = PredictorSet.from_directory("bundles")   # one row per molecule, all endpoints
   panel.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])

:meth:`Predictor.from_bundle` takes ``n_threads`` (applied to the estimator where it has a thread parameter),
``verify`` (see below) and ``with_domain``. :class:`PredictorSet` loads several bundles at once, from explicit paths
with ``from_bundles`` or from a directory of bundles with ``from_directory``; models sharing a featurizer are
featurized once. Two bundles with the same ``task`` are rejected, because their columns would collide.

SMILES are standardized with the same salt stripping, neutralization and canonicalization the training pipeline
applies, so a molecule is featurized exactly as it was in training. Invalid SMILES never raise: the row is kept with
an ``error`` and empty predictions.

Output columns
~~~~~~~~~~~~~~

One row per input molecule, in input order. Three columns describe the input:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Column
     - Content
   * - ``smiles``
     - The input string, unchanged.
   * - ``smiles_clean``
     - The standardized SMILES the prediction was made from.
   * - ``error``
     - ``None``, or why this molecule got no prediction.

Then one block per model, prefixed with the model's endpoint name, matching ``predictions.csv`` in :doc:`inference`:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Column
     - Content
   * - ``<task>``
     - The regression value, or the predicted probability of class ``1``.
   * - ``<task>_class``
     - Classifiers only: the predicted class, as a nullable boolean.
   * - ``<task>_ad_*``
     - The four applicability-domain columns, if the bundle has a domain (see :doc:`inference`).

For attributed models, pass ``source=`` (or ``sources=`` for a set) to select the one-hot endpoint vector; it may be
omitted only when the model was trained on a single source.

The command line
~~~~~~~~~~~~~~~~

Installing mini-xspec provides a ``mini-xspec`` command:

.. code-block:: bash

   mini-xspec info    bundles/logd      # print the manifest
   mini-xspec verify  bundles/logd      # check it reproduces its reference predictions
   mini-xspec predict -b bundles/logd -i molecules.csv -o predictions.csv
   mini-xspec predict -b bundles/logd -b bundles/herg -i molecules.csv   # several at once
   mini-xspec alerts  -i molecules.csv -o alerts.csv --id-column id      # stability alerts, no bundle

Input is read as comma-separated for ``.csv``, tab-separated for ``.tsv``, and one SMILES per line otherwise. Run
``mini-xspec <command> --help`` for all options.

.. _bundles-stability:

Structural stability alerts
---------------------------

mini-xspec also ships :mod:`admet_xspec.stability` as ``mini_xspec.stability``, so the BRENK triage of :doc:`stability`
runs beside predictions in a project that does not install this repository. It needs only RDKit and pandas — no bundle,
no estimator — and cleans SMILES exactly as featurization does:

.. code-block:: python

   from mini_xspec import BrenkChecker

   checker = BrenkChecker(smiles_col="smiles", id_col="id")
   result = checker.assess(frame)
   checker.assess_to_csv(frame, "alerts.csv")      # + alerts.csv.meta.json

Columns, axes, aggregation, tiers and limitations are as documented in :doc:`stability` — in particular, a ``clean``
result is not a stability claim. YAML severity overrides need the ``yaml`` extra; JSON ones need nothing.

Applicability domains in bundles
--------------------------------

Bundles carry the applicability domain, so predictions made from another project are scored for distance to the
training data exactly as ``predict.py`` scores them. The scores, deciles and nearest training molecules are identical:
the bundle carries the domain's own reference fingerprints and support grid, and mini-xspec re-implements the same
scoring over them.

A domain belongs to a *split*, not to a model (see :ref:`applicability-domain`), and it has to be fitted before it can
be exported. If it is not fitted yet:

.. code-block:: bash

   python applicability_domain.py --models 'LogD_MoleculeNet_*' --splits 'scaffold_*'

Exporting fails with a message naming the domain if it is not fitted, rather than quietly producing a bundle without
one. Without ``--domain-key`` the bundle simply has no domain and no ``<task>_ad_*`` columns.

Three practical notes. The reference fingerprints are the largest part of most bundles, so pass ``with_domain=False``
to :meth:`Predictor.from_bundle` when the domain columns are not needed and memory matters. A reference set is a list
of training SMILES, so a model trained on data that cannot be redistributed should not have its domain exported
either. And a bundle exported before the support grid existed carries only ``ad_similarity`` and ``ad_nearest_smiles``;
it reports no ``ad_support`` rather than guessing one, so re-export it to get the full set.

Why bundles are verified on load
--------------------------------

Different library versions can change predictions without raising anything, so bundles are checked on load.

Every bundle stores the predictions it made at export, in ``reference.csv``. :meth:`Predictor.from_bundle`
re-predicts those molecules on every load — that is what ``verify=True``, the default, does — and refuses to return
numbers it cannot reproduce. It costs one prediction over a couple of dozen molecules. A failure names the packages
whose versions differ:

.. code-block:: text

   Bundle `logd` does not reproduce its reference predictions in this environment:
   18 of 20 molecules differ.

                         smiles  expected    actual  matches
          CC(=O)Oc1ccccc1C(=O)O -0.730579 -0.481726    False
           CN1CCC[C@H]1c1cccnc1  0.432264  0.477897    False

   package       exported with  ->  installed here
   rdkit         2025.03.6      ->  2023.09.6
   scikit-learn  1.7.2          ->  1.5.2

Pass ``verify=False`` only once an environment is known good — for example, after verifying at startup and then
loading per request.

.. note::

   Random forests are not bit-reproducible across thread counts: scikit-learn sums per-tree probabilities across
   threads, and floating-point addition is not associative, giving differences around 5e-17. The default tolerances
   absorb this. Use ``n_threads=1`` for exactly repeatable output.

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
