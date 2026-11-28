Inference with trained models
=============================

.. admonition:: Goals
   :class: tip

   After reading this section, you will be able to use a model trained by
   :class:`~admet_xspec.processing_pipeline.ProcessingPipeline` to make predictions for new molecules.

Inference is run with ``predict.py``, configured, like training, by a single ``gin`` file. An example is provided in
``configs/examples/predict.gin``. It uses the model trained by ``configs/examples/train_rf_optimize.gin``
(see :doc:`quickstart`), so run that experiment first:

.. code-block:: text

   include 'configs/data_interface/data_interface.gin'

   InferencePipeline.data_interface = %data_interface

   # Inference input dataset path (CSV with a SMILES column; replace with your own molecules)
   InferencePipeline.dataset_path = 'data/datasets/AChE/human/regression/prepared_data.csv'

   # Cache keys identifying the trained model in data/cache/models/<model_cache_key>/<data_cache_key>/model.pkl
   InferencePipeline.model_cache_key = 'AChE_human_pIC50_RF_reg_ecfp_featurizer_4efda'
   InferencePipeline.data_cache_key = 'scaffold_7764c_nofilter_9a75c'

   # Task/column settings
   InferencePipeline.task_setting = 'regression'
   InferencePipeline.smiles_col = 'smiles'
   InferencePipeline.source_col = 'source'
   InferencePipeline.target_col = 'y'

   # Runtime behavior
   InferencePipeline.do_evaluate = True
   InferencePipeline.override_cache = False

Run it with:

.. code:: bash

   uv run process.py --cfg configs/examples/train_rf_optimize.gin   # trains the model, if not done yet
   uv run predict.py --cfg configs/examples/predict.gin
   # or
   python -m predict --cfg configs/examples/predict.gin

Choosing the model
------------------

A trained model is identified by the two directory names under ``data/cache/models`` described in :doc:`models`:

- ``model_cache_key`` -- the model directory, e.g. ``AChE_human_pIC50_RF_reg_ecfp_featurizer_4efda``;
- ``data_cache_key`` -- its data subdirectory, e.g. ``scaffold_7764c_nofilter_9a75c``.

By default (``use_refit_model = True``), ``model_final_refit.pkl``, refit on train + test, is loaded; with
``use_refit_model = False``, ``model.pkl``, trained on the train set only. The featurizer is stored inside the pickled
model, so it does not have to be configured again.

Input data
----------

``dataset_path`` points to a comma-separated ``.csv`` file with a SMILES column. If the column is not called
``smiles_col``, any of the SMILES column names accepted for datasets (see :doc:`sourcing_data`) is recognized.

The input SMILES are cleaned exactly as the training data is (canonicalization, neutralization and counterion
stripping with :func:`~admet_xspec.utils.get_clean_smiles`), and the model predicts on the cleaned SMILES. The cleaned SMILES
are stored in an additional ``<smiles_col>_clean`` column; the original column is left untouched. Rows whose SMILES
cannot be cleaned are kept, with empty predictions, and their number is reported in the log.

For **attributed models**, every row needs a ``source`` column with one of the friendly names the model was trained on
(e.g. ``AChE_human_pIC50``), so that the right one-hot source vector is appended. If the model was trained on a single
source, that source is used for all rows.

Applicability domain
--------------------

With an applicability domain configured (see :ref:`applicability-domain`), every prediction is also scored for how
close the molecule is to the model's training data:

.. code-block:: text

   include 'configs/applicability_domains/tanimoto_knn.gin'
   InferencePipeline.applicability_domain = %applicability_domain

The fitted domain is loaded from the cached split named by ``data_cache_key``, matching the loaded model:
``domain_refit.pkl`` for the refit model, ``domain.pkl`` for ``model.pkl``. If it is missing, it is fitted on the cached
split and saved. The log reports how many molecules are in the domain and, if the model was calibrated, its test metrics
inside and outside the domain.

The domain is resolved before predicting, so a missing domain never costs the predictions:

- With ``fit_domain_if_missing = False``, a missing domain is treated as required: inference stops with an error before
  predicting, and nothing is written. The error names the ``applicability_domain.py`` command that fits it.
- Otherwise, a domain that cannot be loaded or fitted (e.g. because the model's split is no longer cached) is skipped
  with a warning. The predictions are saved as usual, without the domain columns.

Out-of-domain predictions are flagged, not dropped. Use the ``*_ad_similarity`` column to rank them, and the
``*_ad_nearest_smiles`` column to check what the model's judgement is based on.

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Description
   * - ``task_setting``
     - ``regression``
     - Overridden by the task setting of the loaded model.
   * - ``do_evaluate``
     - ``True``
     - If the input contains a label column (``target_col``, or one of the accepted label column names), compute
       metrics against it. Rows with invalid SMILES or missing labels are left out of the evaluation.
   * - ``do_append_to_input_file``
     - ``False``
     - Also write the predictions back into the input ``.csv`` file.
   * - ``override_cache``
     - ``False``
     - Passed on to :class:`~admet_xspec.data.data_interface.DataInterface`. Also refits the applicability domain.
   * - ``applicability_domain``
     - ``None``
     - Domain config to assess the predictions with (see above).
   * - ``fit_domain_if_missing``
     - ``True``
     - Fit a missing domain on the cached split. If ``False``, a missing domain stops inference before predicting.
   * - ``batch_size``
     - ``50000``
     - Rows read, featurized and predicted at a time, so memory does not grow with the input size. ``None`` reads
       the whole input at once. The output does not depend on it. Featurizer caching is off during inference.

Output
------

The results are written to
``data/cache/predictions/<input file name>/<model_cache_key>/<data_cache_key>/``:

- ``predictions.csv`` -- the input data with the ``<smiles_col>_clean`` column and a prediction column named after
  the model's test-origin dataset (e.g. ``AChE_human_pIC50``). For classifiers, this column holds the predicted
  probability of class ``1``, and an additional ``<name>_class`` column holds the predicted class.
- With an applicability domain, three more columns per model: ``<name>_ad_similarity`` (the domain score),
  ``<name>_ad_in_domain`` (``True`` if the score reaches the domain's threshold) and ``<name>_ad_nearest_smiles`` (the
  most similar training molecule). They are empty for invalid SMILES.
- ``metrics.yaml`` -- only if the metrics were computed (see ``do_evaluate``). With an applicability domain, an
  ``applicability_domain`` section holds the metrics of the molecules inside and outside the domain.
- ``operative_config.gin`` and the console log of the run.

.. _external-inference:

Inference from another project
------------------------------

.. admonition:: Goals
   :class: tip

   After reading this section, you will be able to use a trained model from a project that
   has its own library versions, without installing ADMET-XSpec there.

``predict.py`` needs this repository: its gin configs, its cache layout and its pinned
dependencies. That is right for experiments and wrong for a project that only wants
predictions, especially one that cannot adopt ``numpy==2.3.3`` and ``scikit-learn==1.7.2``.

For that case, export the model as a **bundle** and read it with **mini-xspec**, a small
package containing only the inference path. It declares version ranges rather than pins, so
it installs next to whatever the consuming project already uses.

Exporting a bundle
~~~~~~~~~~~~~~~~~~

.. code:: bash

   python -m scripts.export_bundle \
       --model-key LogD_MoleculeNet_LightGBM_reg_maplight_featurizer_2d9ee \
       --data-key  scaffold_7764c_nofilter_15c7f \
       --name logd --out bundles

   # with its applicability domain, if one is fitted for the split
   python -m scripts.export_bundle --model-key ... --data-key ... \
       --domain-key tanimoto_knn_domain_1f43c --name logd --out bundles

   # or every model in the cache
   python -m scripts.export_bundle --all --out bundles

A bundle is a directory holding the fitted estimator, a JSON description of the feature
pipeline, the scaler's parameters, the applicability domain and a set of reference
predictions. The estimator is written on its own, so the only classes pickled into a bundle
belong to scikit-learn, LightGBM or XGBoost; nothing in it refers to this package.

Using a bundle
~~~~~~~~~~~~~~

In the consuming project. mini-xspec is not published to PyPI, so install it from a
checkout of this repository, or straight from git:

.. code:: bash

   pip install ./admet-xspec/mini-xspec
   pip install "mini-xspec[lightgbm] @ git+https://github.com/admet-xspec/admet-xspec#subdirectory=mini-xspec"

The ``lightgbm`` and ``xgboost`` extras match the estimator the bundle holds; random
forests, SVMs and MLPs need nothing beyond the base dependencies.

.. code-block:: python

   from mini_xspec import Predictor, PredictorSet

   logd = Predictor.from_bundle("bundles/logd", n_threads=1)
   logd.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])

   panel = PredictorSet.from_directory("bundles")   # one row per molecule, all endpoints
   panel.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])

SMILES are standardized with the same salt stripping, neutralization and canonicalization
the training pipeline applies, invalid SMILES get empty predictions and a reason, and the
output columns match ``predictions.csv`` above.

Applicability domains in bundles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bundles carry the applicability domain, so predictions made from another project are scored
for distance to the training data exactly as ``predict.py`` scores them.

A domain belongs to a *split*, not to a model (see :ref:`applicability-domain`), and it has
to be fitted before it can be exported. If it is not fitted yet:

.. code:: bash

   python applicability_domain.py --models 'LogD_MoleculeNet_*' --splits 'scaffold_*'

Then pass its cache key to the exporter:

.. code:: bash

   python -m scripts.export_bundle --model-key ... --data-key ... \
       --domain-key tanimoto_knn_domain_1f43c --name logd --out bundles

Exporting fails with a message naming the domain if it is not fitted, rather than quietly
producing a bundle without one. Without ``--domain-key`` the bundle simply has no domain
and the columns below are absent.

What ends up in the bundle is the reference set itself: the training fingerprints packed
bit-wise, their popcounts, the reference SMILES and the fitted threshold, in ``arrays.npz``.
No pickled domain object, and nothing that needs this package to read. For a 4200-molecule
2048-bit reference set that is about 370 kB.

``predict`` then adds three columns per model, named as in ``predictions.csv`` above:

.. code-block:: python

   from mini_xspec import Predictor

   logd = Predictor.from_bundle("bundles/logd")
   logd.predict(["CC(=O)Oc1ccccc1C(=O)O", "[Si](C)(C)(C)O[Si](C)(C)C"])

.. code-block:: text

                      smiles  LogD_MoleculeNet  ..._ad_similarity  ..._ad_in_domain  ..._ad_nearest_smiles
       CC(=O)Oc1ccccc1C(=O)O         -0.730579           0.386325              True        O=C(O)c1ccccc1O
   [Si](C)(C)(C)O[Si](C)(C)C          2.411247           0.118308             False   CN(C)c1nc(N(C)C)nc...

The scores, the in-domain flags and the nearest training molecule are identical to what
this repository produces for the same model: the bundle carries the domain's own reference
fingerprints and threshold, and mini-xspec re-implements the same scoring over them.

Two practical notes. The reference fingerprints are the largest part of most bundles, so
pass ``with_domain=False`` to :meth:`Predictor.from_bundle` when the domain columns are not
needed and the memory matters. And a reference set is a list of training SMILES: if a model
was trained on data that cannot be redistributed, its domain should not be exported either.

Per-model calibration (test metrics inside and outside the domain) is *not* part of a
bundle. It describes how a model behaved on its test split, which is a property of the
experiment rather than something needed to predict, and it stays in the model directory.

Why bundles are verified on load
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Library versions change predictions without raising anything. RDKit 2025.03, for instance,
re-ordered the columns of the ErG fingerprint that :class:`~admet_xspec.data.featurizer.MapLightFeaturizer`
uses, so a MapLight model reads permuted features under an older RDKit and returns wrong
numbers silently. :class:`~admet_xspec.data.featurizer.PropertyFeaturizer` had a related
hazard until its descriptor list was pinned: it read every descriptor the installed RDKit
offered, and that list grows between releases.

Bundles handle both. Both descriptor featurizers are pinned to a fixed list of names, the
bundle records that list, and mini-xspec computes those descriptors by name, so a mismatch
raises instead of shifting columns. And every bundle stores the predictions it
made at export, which ``mini-xspec`` re-checks on load, refusing to return numbers it
cannot reproduce. See ``mini-xspec/README.md`` for the full format and the version ranges
that have been verified.

Keeping the two in step
~~~~~~~~~~~~~~~~~~~~~~~

mini-xspec carries its own copy of the feature pipeline rather than importing this package,
which is what lets it stay dependency-light. The cost is that a featurizer, the SMILES
standardization or the prediction path cannot be changed on one side alone: both
implementations have to be changed together.

Nothing currently checks that automatically -- the repository has no cross-package parity
suite -- so the safeguard is the one each bundle carries. ``reference.csv`` is written with
the predictions this repository made at export time, and :meth:`Predictor.from_bundle`
re-predicts those molecules on every load, so a divergence surfaces as a refused load rather
than as wrong numbers. It catches a drift when the bundle is used, not when the code is
changed, which is why a change to either side is worth exporting a bundle and loading it.
