Pipeline components
===================

Four of the five components of a :class:`~admet_xspec.processing_pipeline.ProcessingPipeline` are described here:
the splitter, the similarity filter, the featurizer and the predictor. The fifth, the applicability domain, has its
own chapter (:doc:`applicability_domain`). Each is selected by including one gin file from ``configs/``, and any
parameter below can also be set directly in an experiment's general config (:doc:`config`).

.. contents:: On this page
   :local:
   :depth: 1

.. _splitters:

Splitters
---------

The splitter divides the **test-origin** dataset into a train and a test part. Augmenting datasets are not split:
they are concatenated onto the train part afterwards, so the test set stays human-only (:doc:`overview`). Every row
keeps the friendly name of its dataset in the ``source`` column.

Splitting is implemented by :class:`~admet_xspec.data.split.DataSplitterBase`:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Config
     - Splitter
   * - ``configs/splitters/random.gin``
     - :class:`~admet_xspec.data.split.RandomSplitter` — a random split. ``stratify = True`` keeps the class ratio of
       a classification dataset in both parts.
   * - ``configs/splitters/scaffold.gin``
     - :class:`~admet_xspec.data.split.ScaffoldSplitter` — a split on Bemis-Murcko scaffolds, so no scaffold appears
       in both parts. The harder, more realistic setting, and the one the examples use.

Both default to ``test_size = 0.2`` and ``random_state = 42``. Both parameters enter the splitter's cache key, so
changing either produces a new split directory rather than overwriting the old one (:doc:`cache`).

.. _similarity-filters:

Similarity filters
------------------

A similarity filter removes augmenting (e.g. rat or mouse) molecules that are too similar to the human data, so that
the label noise of near-duplicates does not hurt performance on the human test set. The test set and the human train
rows are never filtered.

A molecule is kept only if its minimum Tanimoto distance to the reference set is **greater than**
``TanimotoFilter.min_distance_to_test_post_filtering``. The reference set is chosen with ``TanimotoFilter.against``:

- ``'test'`` (``*_to_test.gin``) -- the test set only;
- ``'test_origin'`` (``*_to_whole.gin``) -- the whole test-origin dataset (its train and test parts).

The ``5p``, ``10p``, ... in the names of the files in ``configs/sim_filters/`` stand for the minimum distance in
percent, so ``tanimoto_5p_to_whole.gin`` drops every augmenting molecule with a Tanimoto similarity of 0.95 or more to
any human molecule. Distances are always computed on ECFP4 bit fingerprints, regardless of the model's featurizer.
``configs/sim_filters/none.gin`` filters nothing.

.. _featurizers:

Featurizers
-----------

A featurizer turns a list of SMILES into a feature matrix. Features are cached on disk, keyed by the featurizer's name
and a hash of its parameters, so two runs sharing a featurizer compute each molecule once (:ref:`feature-cache`).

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

.. note::

   Do not include files from ``configs/featurizers/proprietary/`` in an experiment config. They configure the
   fingerprints used internally by the similarity filters and the applicability domains.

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

.. _predictors:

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

The classifier configs are in ``configs/predictors/classifiers/`` and the regressors in
``configs/predictors/regressors/``. Each ``*_attributed.gin`` variant sets ``do_attributed_learning = True``, which
appends the one-hot source vector to the features (see :ref:`attributed-learning`). XGBoost predictors (``XGB_clf``,
``XGB_reg``) exist in the package but are experimental and have no config files yet.

Each predictor config also includes its own Optuna search space from ``optimization/``. The spaces, and the data the
trials are scored on, are described in :doc:`training`.