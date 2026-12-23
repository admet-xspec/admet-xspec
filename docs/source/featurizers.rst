==========================
Featurizers and predictors
==========================

This chapter describes what the featurizers and predictors compute. Their configs are in ``configs/featurizers/`` and
``configs/predictors/``, and any parameter below can also be set in an experiment's general config.

Featurizers
-----------

A featurizer turns a list of SMILES into a feature matrix. Features are cached on disk, keyed by the featurizer's name
and a hash of its parameters, so two runs sharing a featurizer compute each molecule once.

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Config
     - Columns
     - Features
   * - ``ecfp.gin``
     - 2048
     - :class:`~admet_xspec.data.featurizer.EcfpFeaturizer` — ECFP4 (Morgan, radius 2) presence bits.
   * - ``ecfp_count.gin``
     - 2048
     - The same fingerprint as integer counts rather than bits.
   * - ``maccs.gin``
     - 167
     - :class:`~admet_xspec.data.featurizer.MaccsFeaturizer` — MACCS structural keys.
   * - ``krfp.gin``
     - 4860
     - :class:`~admet_xspec.data.featurizer.KlekotaRothFeaturizer` — presence bits of the Klekota-Roth
       substructures, read from ``data/featurizers/krfp_keys.txt``.
   * - ``property.gin``
     - 217
     - :class:`~admet_xspec.data.featurizer.PropertyFeaturizer` — RDKit physicochemical descriptors.
   * - ``maplight.gin``
     - 2563
     - :class:`~admet_xspec.data.featurizer.MapLightFeaturizer` — Morgan and Avalon counts, ErG and descriptors
       (see :ref:`maplight-featurizer`).
   * - ``minimol.gin``
     - 512
     - :class:`~admet_xspec.data.featurizer.MinimolFeaturizer` — pre-trained GNN embeddings
       (see :ref:`minimol-featurizer`).
   * - ``none.gin``
     - --
     - No featurizer, for plans that do not train.

:class:`~admet_xspec.data.featurizer.PropertyEcfpFeaturizer` concatenates the descriptors with an ECFP block; it works
but ships no ready-made config.

.. _feature-scaling:

Scaling
~~~~~~~

The predictors do not scale their inputs; the featurizer decides what gets standardized, and the predictor fits that
scaler on its training data — refitted in every cross-validation fold, and pickled with the model so inference applies
the same transformation.

By default, descriptors are standardized (``property.gin``, and the descriptor block of ``maplight.gin``), bit
fingerprints are binary and need nothing, and **count fingerprints and embeddings are left raw**. Raw counts can slow
down or destabilize gradient-trained models. To standardize the rest of the matrix as well, set the featurizer's
scaler parameter in your experiment config:

.. code-block:: text

   EcfpFeaturizer.scaler = @sklearn.StandardScaler()            # the fingerprint block
   MinimolFeaturizer.scaler = @sklearn.StandardScaler()         # the embedding dimensions
   MapLightFeaturizer.fingerprint_scaler = @sklearn.StandardScaler()   # the Morgan/Avalon/ErG block,
                                                                       #   on its own statistics

Any scikit-learn transformer works.

In short: **trees and forests work with any featurizer; the MLP and the SVM want a scaler** wherever the block would
otherwise be raw. MiniMol embeddings are the exception: they already sit in a narrow range (roughly 0 to 8), so they
also work unscaled. No scaler enters the cache key, so a scaled and an unscaled run share one feature cache.

Predictors
----------

Every predictor wraps a third-party estimator, and anything that estimator accepts can be set in ``params``. The names
in the second column are the ones that appear in model cache keys.

.. list-table::
   :header-rows: 1
   :widths: 20 24 56

   * - Config
     - Names
     - Estimator
   * - ``rf.gin``
     - ``RF_clf`` / ``RF_reg``
     - scikit-learn random forest. Multithreaded, scale-invariant, a reasonable default on any featurizer.
   * - ``lgbm.gin``
     - ``LightGBM_clf`` / ``LightGBM_reg``
     - LightGBM gradient boosting. Usually the strongest of the four on fingerprint features, and the fastest to
       train on wide ones.
   * - ``svm.gin``
     - ``SVM_clf`` / ``SVM_reg``
     - scikit-learn SVC/SVR with an RBF kernel. The classifier enables ``probability=True``, so it can report class
       probabilities; this costs an internal cross-validation and makes it the slowest option on large sets. Needs
       scaled features.
   * - ``mlp.gin``
     - ``MLP_clf`` / ``MLP_reg``
     - scikit-learn multi-layer perceptron (see :ref:`mlp-predictors`). Needs scaled features.

Each ``*_attributed.gin`` variant sets ``do_attributed_learning = True``, which appends the one-hot source vector to
the features (see :ref:`attributed-learning`). XGBoost predictors (``XGB_clf``, ``XGB_reg``) exist in the package but are
experimental and have no config files yet.

Shipped search spaces
~~~~~~~~~~~~~~~~~~~~~

Each predictor config includes its own search space from ``optimization/``, used by ``train_optimize.gin``:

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

The tuple syntax of ``params_distribution``, and the data the trials are scored on, are described in :doc:`training`.

.. _mlp-predictors:

MLP predictors
--------------

The MLP takes its hyperparameters in ``params``, and its training schedule as separate gin parameters:

.. code-block:: text

   MlpRegressor.params = {
       'hidden_layer_sizes': [512, 256],
       'activation': 'relu',
       'alpha': 0.001,
       'learning_rate_init': 0.001,
       'batch_size': 64,
       }
   MlpRegressor.early_stopping = True      # stop on a held-out part of the training data, not on the training loss
   MlpRegressor.validation_fraction = 0.1
   MlpRegressor.n_iter_no_change = 10
   MlpRegressor.max_iter = 1000

Values given in ``params`` take precedence. If the final model logs a ``ConvergenceWarning``, raise ``max_iter``.

Optuna cannot sample lists, so the search space replaces ``hidden_layer_sizes`` with ``n_hidden_layers``,
``hidden_layer_width`` (of the first layer) and ``layer_shape``:

- ``constant`` -- every layer is equally wide, e.g. ``[512, 512, 512]``;
- ``funnel`` -- each layer is half as wide as the previous one, e.g. ``[512, 256, 128]``;
- ``free`` -- every layer gets its own width, e.g. ``[512, 96, 700]``. Not searched by default; add it to the
  ``layer_shape`` list to enable it.

``configs/examples/train_mlp_optimize.gin`` is a ready-to-run example.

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

**Scaling.** By default only the 200 descriptors are standardized. Setting
``MapLightFeaturizer.fingerprint_scaler`` standardizes the fingerprint blocks too (see :ref:`feature-scaling`).

**Invalid molecules.** SMILES that RDKit cannot parse raise an error naming them, instead of being featurized as
zeros. Descriptors that fail or overflow ``float32`` (e.g. ``Ipc`` of very large molecules) are replaced with zeros,
with a warning.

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

.. code-block:: bash

   ./external/minimol/setup.sh

The script creates ``external/minimol/.venv`` from the lockfile and then embeds two test molecules to confirm the
environment works, printing ``MiniMol environment OK: (2, 512)``. If the featurizer is used before this, it raises a
``FileNotFoundError`` naming the setup script.

.. code-block:: text

   MinimolFeaturizer.env_dir = 'external/minimol'
   MinimolFeaturizer.batch_size = 1000

``batch_size`` controls how many molecules are embedded at a time, and affects memory only.

.. note::

   MiniMol models cannot be exported as portable bundles, because the embeddings come from a separate environment
   that a bundle cannot carry. See :doc:`bundles`.
