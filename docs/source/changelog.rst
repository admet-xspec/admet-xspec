Release notes
=============

ADMET-XSpec follows semantic versioning. The version in force is shown in the sidebar, and recorded in
``pyproject.toml``; **mini-xspec** is versioned separately, in ``mini-xspec/pyproject.toml``.

1.0.0 — 2026-12-09
------------------

First public release, accompanying the article in *Chemical Research in Toxicology* (:doc:`citing`). It provides:

- **Dataset preparation** from ChEMBL exports and arbitrary CSVs: SMILES cleaning, column filters, label
  transformations, and thresholds that can be shared between datasets of different species
  (:doc:`sourcing_data`).
- **Cross-species training**: a human-only test set, augmenting datasets that enter the train set only, Tanimoto
  similarity filtering of the augmenting data, and attributed learning (:doc:`training`).
- **Components**: random and scaffold splitters; ECFP, ECFP counts, MACCS, Klekota-Roth, RDKit property, MapLight
  and MiniMol featurizers; random forest, LightGBM, SVM and MLP predictors for both tasks (:doc:`components`).
- **Hyperparameter optimization** with Optuna, with shipped search spaces per predictor, and the option to reuse
  hyperparameters optimized on the human dataset alone (:ref:`reusing-optimized-hyperparams`).
- **Evaluation** with bootstrap confidence intervals on every metric (:doc:`training`).
- **An applicability domain** that scores each prediction against the training data and calibrates every model
  against that score, per decile (:doc:`applicability_domain`).
- **Inference** on new molecules from the cache (:doc:`inference`), and **portable bundles** readable from another
  project with mini-xspec 0.2.0, without adopting this project's pinned dependencies (:doc:`bundles`).
- **Chemical stability triage** against RDKit's BRENK alerts, available both here and inside mini-xspec
  (:doc:`stability`).

.. note::

   This project is under active development; interfaces may still change between minor versions. A cache written
   by one version is not guaranteed to be readable by another — when upgrading, regenerate rather than reuse
   (:doc:`cache`).
