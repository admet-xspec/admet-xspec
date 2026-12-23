Welcome to ADMET-XSpec's documentation
======================================

**ADMET-XSpec** is an open-source tool that facilitates systematic cross-species data integration for training ADMET
(Absorption, Distribution, Metabolism, Excretion, and Toxicity) prediction models.

**The tool is designed to help
researchers understand the translatability of ADMET parameters measured in non-human assays in the context
of human drug development.**

ADMET-XSpec implements:
   - Pre-processing and curation of molecular datasets for ADMET ML tasks.
   - A selection of train-test splitting strategies, molecular featurizers, ML algorithms, and
     hyperparameter optimization methods for building diverse data pipelines.
   - Both single-task and **attributed learning** modes for training on heterogeneous datasets.
   - A purely ``gin-config``-based interface for easy preparation of large experiments.
   - Model & data interface for facile inference on new molecules using previously trained models.
   - An **applicability domain** that scores every prediction for how well the training data supports it,
     and calibrates each model against that score.
   - Export of trained models as **portable bundles**, readable from another project without installing
     ADMET-XSpec or adopting its pinned dependencies.
   - **Chemical stability triage** of molecules, to flag compounds unlikely to survive an assay intact.

For the installation instructions refer to the :doc:`quickstart` section.

What the tool is for
--------------------

ADMET-XSpec exists to let researchers investigate the viability of integrating non-human ADMET data into the human
drug development process. Several design decisions only make sense in that light, and are worth keeping in mind while
reading the rest of these pages:

- augmenting datasets only ever enter the **train** set, so the test set stays human (:doc:`training`);
- augmenting molecules can be filtered by Tanimoto distance to the human data (:doc:`training`);
- a binary classification threshold may be "arbitrary" — the median of the human regression values, say — because the
  question is whether added data helps, not where the true activity cut-off lies (:doc:`sourcing_data`).

.. note::

   This project is under active development.

.. toctree::
   :caption: Getting started

   quickstart
   sourcing_data
   config

.. toctree::
   :caption: Training and prediction

   processing_plans
   training
   featurizers
   inference

.. toctree::
   :caption: Additional tools

   applicability_domain
   bundles
   stability

.. toctree::
   :caption: Reference

   api
