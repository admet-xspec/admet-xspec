How ADMET-XSpec works
=====================

This page is the mental model the rest of the documentation assumes: what the tool is for, what a run does from end
to end, and the handful of terms that recur on every page. Nothing here needs to be configured — it is the map, not
the instructions.

What the tool is for
--------------------

ADMET-XSpec exists to let researchers investigate the viability of integrating non-human ADMET data into the human
drug development process. Several design decisions only make sense in that light, and are worth keeping in mind while
reading the rest of these pages:

- augmenting datasets only ever enter the **train** set, so the test set stays human (:doc:`training`);
- augmenting molecules can be filtered by Tanimoto distance to the human data (:ref:`similarity-filters`);
- a binary classification threshold may be "arbitrary" — the median of the human regression values, say — because the
  question is whether added data helps, not where the true activity cut-off lies (:doc:`sourcing_data`).

The cross-species question
--------------------------

The experiment the tool is built around compares two models that differ in exactly one respect:

- a **baseline** trained on human data alone;
- an **augmented** model trained on the same human data plus data of the same endpoint measured in another species.

Both are evaluated on the *same* human test set. If the augmented model scores better, the non-human assay carried
information that transferred; if it scores worse, it added noise. Everything the pipeline does to keep that
comparison honest — the human-only test set, the similarity filter, the option to reuse hyperparameters optimized on
the human data alone — follows from this one design.

One dataset in a run is therefore distinguished: the **test-origin dataset**, which is split into train and test. All
other datasets in the run are **augmenting datasets**, and are concatenated onto the train side only.

A run, end to end
-----------------

.. code-block:: text

   data/datasets/<...>/params.yaml  +  the raw .csv
            │
            │  clean the SMILES, apply filters, transform labels, apply the threshold
            ▼
       prepared_data.csv  ····································  normalize.gin stops here
            │
            │  split the test-origin (human) dataset
            ▼
     ┌───────────────┐                        ┌──────────────┐
     │  train split  │                        │  test split  │   human only, never augmented
     └───────┬───────┘                        └───────┬──────┘
             │  + augmenting datasets (rat, mouse …)  │
             │  − similarity filter                   │
             ▼                                        │
      augmented train set  ·························· │ ······  split.gin stops here
             │                                        │
             │  featurizer (+ scaler)                 │
             ▼                                        ▼
     ┌────────────────────────────────────────────────────────┐
     │  predictor: optional Optuna search → fit → evaluate     │
     └───────────────────────────┬────────────────────────────┘
                                 │
         model.pkl · metrics.yaml · applicability domain · model_final_refit.pkl
                                 │
                 ┌───────────────┴────────────────┐
                 ▼                                ▼
          predict.py, in this repo         export a bundle, read it
          (:doc:`inference`)               with mini-xspec elsewhere
                                           (:doc:`bundles`)

Which of those stages actually run is decided by the **processing plan** (:doc:`processing_plans`); which components
fill them in is decided by the rest of the experiment's gin config (:doc:`config`).

The pieces, and where they are documented
-----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Piece
     - What it decides
   * - :doc:`Dataset <sourcing_data>`
     - Which molecules and labels exist at all, after cleaning, filtering and thresholding. Shipped data is
       catalogued in :doc:`datasets`.
   * - :doc:`Processing plan <processing_plans>`
     - Which of the ten pipeline steps run.
   * - :ref:`Splitter <splitters>`
     - How the test-origin dataset is divided into train and test.
   * - :ref:`Similarity filter <similarity-filters>`
     - Which augmenting molecules are dropped for being too close to the human data.
   * - :ref:`Featurizer <featurizers>`
     - How a molecule becomes a feature vector, and what is scaled.
   * - :ref:`Predictor <predictors>`
     - Which estimator is fitted, and what its hyperparameter search space is.
   * - :doc:`Applicability domain <applicability_domain>`
     - How far each prediction is from the training data, and whether that distance tracks error.

Three things worth knowing early
--------------------------------

**Almost everything is cached, and the cache keys are user-facing.** Prepared datasets, splits, features and models
are all written under ``data/datasets`` and ``data/cache`` and reused on the next run. The directory names are
content-addressed: you type them into ``predict.gin`` to choose a model. :doc:`cache` explains the layout, and what
to delete when something changes.

**Configuration is gin, and only gin.** There are no command-line knobs for the pipeline itself; an experiment is one
``.gin`` file that includes smaller component files. :doc:`config` covers the composition rules.

**Outputs are plain files.** Metrics, hyperparameters, bootstrap samples, the resolved configuration and the console
log all land next to the model as YAML, CSV and text, so a finished run can be inspected without loading anything.

The terms used throughout — *friendly name*, *test-origin dataset*, *processing plan*, *cache key*, *support score*,
*bundle* — are collected in the :doc:`glossary`.
