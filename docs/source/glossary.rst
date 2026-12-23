Glossary
========

.. glossary::
   :sorted:

   applicability domain
      A measure of how well a model's training data supports a given prediction. ADMET-XSpec ships a Tanimoto
      k-nearest-neighbour domain, which reports a raw similarity, a :term:`support score` and a decile.
      See :doc:`applicability_domain`.

   attributed learning
      Training mode in which each molecule's :term:`friendly name` is appended to its feature vector as a one-hot
      source indicator, so the model can learn how the sources differ. Enabled by the ``*_attributed.gin``
      predictor configs. See :ref:`attributed-learning`.

   augmenting dataset
      Any dataset in a run other than the :term:`test-origin dataset`. Augmenting data only ever enters the train
      set, never the test set.

   bundle
      The portable form of a trained model: a directory holding the fitted estimator, a declarative description of
      the feature pipeline, the applicability domain and a set of reference predictions. Readable with
      :term:`mini-xspec` and nothing else. See :doc:`bundles`.

   cache key
      The content-addressed directory name under which a split or a model is stored. A model is addressed by a
      pair: the **model cache key** (dataset, estimator, featurizer) and the **data cache key** (splitter, filter,
      dataset list). See :ref:`cache-keys`.

   data cache key
      See :term:`cache key`.

   featurizer
      The component that turns SMILES into a feature matrix. Pickled with the model, so inference needs no
      featurizer config. See :ref:`featurizers`.

   friendly name
      The short, descriptive name a dataset is given in its ``params.yaml`` and referred to by in experiment
      configs, e.g. ``AChE_human_pIC50``. A dataset is identified by the pair (friendly name,
      :term:`task setting`). See :doc:`sourcing_data`.

   general config
      The single gin file that defines one experiment, assembled from smaller component configs with ``include``.
      See :doc:`config`.

   mini-xspec
      The small, loosely pinned package that reads a :term:`bundle` from a project that does not install
      ADMET-XSpec. See :doc:`mini_xspec`.

   model cache key
      See :term:`cache key`.

   prepared dataset
      The cleaned, filtered, label-transformed and thresholded form of a raw dataset, written as
      ``prepared_data.csv`` next to the raw file and reused on later runs. See :ref:`the-prepared-dataset`.

   processing plan
      The gin file that decides which of the pipeline's ten steps run, e.g. ``train_optimize.gin``.
      See :doc:`processing_plans`.

   similarity filter
      A filter that drops :term:`augmenting dataset` molecules lying within a given Tanimoto distance of the human
      data, so that near-duplicates with different labels do not corrupt the comparison.
      See :ref:`similarity-filters`.

   support score
      ``ad_support``: the fraction of training molecules that a query molecule is at least as well supported as, on
      a 0-1 scale. Its tenth is the ``ad_support_decile``. See :doc:`applicability_domain`.

   task setting
      Either ``regression`` or ``binary_classification``. Together with the :term:`friendly name` it selects which
      dataset directory is loaded.

   test-origin dataset
      The dataset that is split into train and test, and therefore the one the reported metrics describe. Usually
      the human dataset. Set with ``ProcessingPipeline.test_origin_dataset``.

   tier
      The ``clean`` / ``watch`` / ``labile`` / ``avoid`` label the stability triage assigns from a molecule's total
      alert score. See :doc:`stability`.
