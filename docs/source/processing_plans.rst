Choosing your processing plan
=============================

A **processing plan** is a gin file that decides which steps of
:class:`~admet_xspec.processing_pipeline.ProcessingPipeline` are run. The ready-made plans are in
``configs/processing_plans/``:

- ``normalize.gin`` only prepares the raw datasets (see :ref:`the-prepared-dataset`).
- ``split.gin`` also creates the train-test split, adds and filters the augmenting data, and saves the result to
  ``data/cache/splits``.
- ``train.gin`` trains a model with the fixed hyperparameters of the predictor config.
- ``train_optimize.gin`` searches for hyperparameters first, then trains with the best ones found.
- ``train_load_hyperparams.gin`` trains with hyperparameters found in an earlier run
  (see :ref:`reusing-optimized-hyperparams`).
- ``fit_applicability_domain.gin`` adds an applicability domain to an already trained model, using the cached split and
  ``model.pkl`` (see :doc:`applicability_domain`).

Steps of each plan
------------------

Each of the ten steps is switched on or off by one ``ProcessingPipeline.do_*`` flag:

.. csv-table::
   :header: "Step", "Flag", "normalize", "split", "train", "train_optimize", "train_load_hyperparams", "fit_applicability_domain"

   "1. Load and prepare the datasets", "``do_load_datasets``", ✓, ✓, ✓, ✓, ✓, ""
   "2. Create the train-test split, or load it from cache", "``do_load_train_test``", "", ✓, ✓, ✓, ✓, ""
   "3. Save the split to cache", "``do_dump_train_test``", "", ✓, ✓, ✓, ✓, ""
   "4. Load previously optimized hyperparameters", "``do_load_optimized_hyperparams``", "", "", "", "", ✓, ""
   "5. Optimize hyperparameters with Optuna", "``do_optimize_hyperparams``", "", "", "", ✓, "", ""
   "6. Train and evaluate the model", "``do_train_model``", "", "", ✓, ✓, ✓, ""
   "7. Bootstrap confidence intervals for the metrics", "``do_get_metrics_confidence_interval``", "", "", ✓, ✓, ✓, ""
   "8. Save the trained model to cache", "``do_save_trained_model``", "", "", ✓, ✓, ✓, ""
   "9. Fit and calibrate the applicability domain", "``do_fit_applicability_domain``", "", "", ✓, ✓, ✓, ✓
   "10. Refit the model on train + test", "``do_refit_final_model``", "", "", ✓, ✓, ✓, ""

If ``do_train_model`` is ``False``, steps 7, 8 and 10 are skipped regardless of their flags. The refit model is only
saved if ``do_save_trained_model`` is also ``True``.

To build your own plan, copy an existing one and change its flags. ``configs/processing_plans/_possible_plans.gin``
lists the ten flags with their types, as a reference while writing one.

.. _reusing-optimized-hyperparams:

Reusing optimized hyperparameters
---------------------------------

``train_load_hyperparams.gin`` loads hyperparameters that were previously optimized on the
**test-origin dataset alone**, for the same predictor / featurizer combination, and uses them to train a model on
the current (possibly augmented) train set. The typical workflow is:

#. run ``train_optimize.gin`` with ``ProcessingPipeline.datasets = ['AChE_human_pIC50']``;
#. run ``train_load_hyperparams.gin`` with the human, rat and mouse datasets and the same
   ``test_origin_dataset``, splitter, featurizer and predictor.

The hyperparameters are looked up in the cache directory of that earlier run. If the earlier run used a similarity
filter, set ``ProcessingPipeline.hyperparams_source_sim_filter`` to the same filter. Attributed predictors load the
hyperparameters of their non-attributed counterpart. Loaded hyperparameters override those in the predictor config.

This plan exists because ``train_optimize.gin`` cross-validates over the augmented train set, so its
hyperparameters are chosen on mixed-species data; optimizing on the human dataset alone and loading the result
keeps an augmented run comparable to its human-only baseline (see :doc:`training`).
