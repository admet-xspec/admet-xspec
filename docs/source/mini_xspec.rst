mini-xspec: predicting from another project
===========================================

**mini-xspec** is the small package that reads a :doc:`bundle <bundles>`. It declares version *ranges* instead of
pins, has no gin, no Optuna, no pipelines and no caches, and installs next to whatever the consuming project
already uses. This page is written for that project; producing the bundles it reads is covered in :doc:`bundles`.

Installing
----------

mini-xspec is not published to PyPI. Install it from a checkout of this repository, or straight from git:

.. code-block:: bash

   pip install ./admet-xspec/mini-xspec
   pip install "mini-xspec[lightgbm] @ git+https://github.com/admet-xspec/admet-xspec#subdirectory=mini-xspec"

It needs Python 3.10 or newer and depends on ``numpy>=1.26,<3``, ``pandas>=2.0,<3``, ``rdkit>=2023.9``,
``scikit-learn>=1.3,<2`` and ``joblib>=1.3``. The ``lightgbm``, ``xgboost`` and ``all`` extras match the estimator the
bundle holds; random forests, SVMs and MLPs need nothing beyond the base dependencies.

.. note::

   A version *range* is not a promise that the numbers match. scikit-learn does not guarantee pickle compatibility
   across minor versions, and RDKit changes featurization occasionally. The ranges say what is plausible;
   :ref:`verification <bundle-verification>` is what actually checks it, in your environment.

Predicting
----------

.. code-block:: python

   from mini_xspec import Predictor, PredictorSet

   logd = Predictor.from_bundle("bundles/logd", n_threads=1)
   logd.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])

   panel = PredictorSet.from_directory("bundles")   # one row per molecule, all endpoints
   panel.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])

:meth:`~mini_xspec.predictor.Predictor.from_bundle` takes ``n_threads`` (applied to the estimator where it has a
thread parameter), ``verify`` (see below) and ``with_domain``.
:class:`~mini_xspec.predictor.PredictorSet` loads several bundles at once, from explicit paths with
``from_bundles`` or from a directory of bundles with ``from_directory``; models sharing a featurizer are
featurized once. Two bundles with the same ``task`` are rejected, because their columns would collide.

SMILES are standardized with the same salt stripping, neutralization and canonicalization the training pipeline
applies, so a molecule is featurized exactly as it was in training. Invalid SMILES never raise: the row is kept with
an ``error`` and empty predictions.

Pass ``with_domain=False`` to :meth:`~mini_xspec.predictor.Predictor.from_bundle` when the applicability-domain
columns are not needed and memory matters — the domain's reference fingerprints are the largest part of most
bundles.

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

Then one block per model, prefixed with the model's endpoint name. The per-model columns are the same ones
``predict.py`` writes, and are described in full under :ref:`prediction-columns`: ``<task>`` (the value or the
probability of class ``1``), ``<task>_class`` for classifiers, and the four ``<task>_ad_*`` columns if the bundle
has a domain.

For attributed models, pass ``source=`` (or ``sources=`` for a set) to select the one-hot endpoint vector; it may be
omitted only when the model was trained on a single source.

.. _mini-xspec-cli:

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

.. _bundle-verification:

Why bundles are verified on load
--------------------------------

Different library versions can change predictions without raising anything, so bundles are checked on load.

Every bundle stores the predictions it made at export, in ``reference.csv``.
:meth:`~mini_xspec.predictor.Predictor.from_bundle` re-predicts those molecules on every load — that is what
``verify=True``, the default, does — and refuses to return numbers it cannot reproduce. It costs one prediction over
a couple of dozen molecules. A failure names the packages whose versions differ:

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

.. _bundles-stability:

Structural stability alerts
---------------------------

mini-xspec also ships :mod:`admet_xspec.stability` as ``mini_xspec.stability``, so the BRENK triage of
:doc:`stability` runs beside predictions in a project that does not install this repository. It needs only RDKit and
pandas — no bundle, no estimator — and cleans SMILES exactly as featurization does:

.. code-block:: python

   from mini_xspec import BrenkChecker

   checker = BrenkChecker(smiles_col="smiles", id_col="id")
   result = checker.assess(frame)
   checker.assess_to_csv(frame, "alerts.csv")      # + alerts.csv.meta.json

Columns, axes, aggregation, tiers and limitations are as documented in :doc:`stability` — in particular, a ``clean``
result is not a stability claim. YAML severity overrides need the ``yaml`` extra; JSON ones need nothing.

What is in the package
----------------------

The importable names are listed in :doc:`api_mini_xspec`.
