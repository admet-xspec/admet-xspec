Applicability domain
====================

A model is only reliable for molecules that resemble its training data. The **applicability domain** (AD) measures
that resemblance, so predictions for unfamiliar molecules can be recognized as such. It is configured in
``configs/applicability_domains/`` and implemented in :mod:`admet_xspec.data.applicability_domain`.

The raw measure
---------------

:class:`~admet_xspec.data.applicability_domain.TanimotoKnnDomain` (``tanimoto_knn.gin``) scores a
molecule by its mean Tanimoto similarity (2048-bit ECFP4) to the ``k`` most similar training molecules (5 by default),
and also reports the most similar training molecule. It does not depend on the model, so it works for every featurizer
and predictor.

The support score
-----------------

The raw similarity is hard to read on its own: what counts as "close" differs widely between
endpoints, so 0.42 means one thing for a congeneric series and another for a diverse screening set. The domain
therefore re-expresses it on a common 0-1 scale. Every training molecule is scored against the rest of the training set
(leave-one-out), and ``ad_support`` is the fraction of those molecules a query is at least as well supported as:

.. code-block:: text

   ad_support = 0.00   as well supported as the least typical training molecule
   ad_support = 0.50   as well supported as the median training molecule
   ad_support = 1.00   as well supported as the most typical training molecule

Deciles
-------

``ad_support_decile`` bins the score into tenths: decile :math:`d` holds the molecules whose support falls
in :math:`((d-1)/10,\, d/10]`, so 1 is the least supported tenth of the training distribution and 10 the best. Deciles
are the unit the calibration report and the logs are written in, because they are coarse enough to carry metrics and
still comparable between runs.

.. code-block:: text

   TanimotoKnnDomain.k = 5
   TanimotoKnnDomain.threshold_percentile = 5.0
   TanimotoKnnDomain.reference_sources = None   # e.g. ['AChE_human_pIC50'] to ignore augmenting data

``threshold_percentile`` only sets the raw similarity reported as ``threshold`` in the calibration report below. No
prediction is dropped or labelled as out of domain.

.. note::

   Support measures *support*, not accuracy. It tracks error well in aggregate and only weakly for any individual
   molecule, so a molecule in decile 2 is not necessarily mispredicted — the model is merely extrapolating there. This
   is why the per-decile metrics below, not the score of a single molecule, are what tell you where a given model
   stops being reliable.

Calibration
-----------

A scale alone does not show that support matters for a given model. Each model therefore gets a
calibration report: its test-set metrics **per decile of the support score**. If the metrics do not deteriorate towards
the low deciles, support is not informative for that model. The report is computed with ``model.pkl``, the model
trained on the train split, and saved as ``calibration.yaml``:

.. code-block:: yaml

   domain: tanimoto_knn_domain_1f43c
   threshold: 0.187                    # raw similarity at `threshold_percentile`
   reference_score_quantiles:          # leave-one-out scores of the training molecules
     p5: 0.187
     p25: 0.241
     p50: 0.303
     p75: 0.388
     p95: 0.561
   n_test: 412
   support_deciles:                    # the headline: metrics per tenth
     - decile: 1
       support_range: [0.0, 0.1]
       n: 54
       metrics: {r2: 0.21, rmse: 0.98, ...}
     - ...
   similarity_bins:                    # quartiles of the raw similarity
     - similarity_range: [0.09, 0.22]
       n: 103
       metrics: {...}

The ``support_deciles`` edges are fixed by the training distribution, which is what makes them comparable across
models. ``similarity_bins`` adds quartiles of the raw similarity for reference, but their edges are quantiles of
*this* test set and so do not transfer. A subset of fewer than two molecules, or one where a metric is undefined
(e.g. ROC-AUC of a single-class subset), gets ``metrics: null`` and a ``note`` saying why.

Random splits leave few test molecules in the low deciles, so scaffold splits give more informative calibrations
(:ref:`splitters`).

Storage
-------

A fitted domain depends only on the training data, so it is saved once per split and shared by every model
trained on it. Each model keeps only its calibration:

.. code-block:: text

   data/cache/splits/<data_cache_key>/applicability_domain/<domain_key>/
       domain.pkl           # fitted on the train split; used with model.pkl
       domain_refit.pkl     # fitted on train + test; used with model_final_refit.pkl
   data/cache/models/<model_cache_key>/<data_cache_key>/applicability_domain/<domain_key>/
       calibration.yaml

Fitting during training
-----------------------

Set the flag and configure the domain in the experiment config:

.. code-block:: text

   include 'configs/applicability_domains/tanimoto_knn.gin'
   ProcessingPipeline.applicability_domain = %applicability_domain
   ProcessingPipeline.do_fit_applicability_domain = True

The domains are fitted and the model calibrated right after evaluation, before the refit. The domain is saved with the
split, so the split must be cached (``do_dump_train_test = True``); see :doc:`cache` for where it lands.

The ``train*`` plans already set the flag. To train without a domain, see :doc:`config`.

.. _fitting-domains-later:

Fitting for models trained earlier
----------------------------------

Domains need only the cached split, and calibration also needs ``model.pkl``. There are two ways to add them.

``applicability_domain.py`` processes every cached model, or those matching glob patterns of their cache keys:

.. code-block:: bash

   python applicability_domain.py --models 'AChE_human_pIC50_*' --splits 'scaffold_*'

Each split's domain is fitted once (both ``domain.pkl`` and ``domain_refit.pkl``), then every model with a
``model.pkl`` is calibrated against it.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Option
     - Default
     - Description
   * - ``--cfg`` / ``-c``
     - ``configs/applicability_domains/tanimoto_knn.gin``
     - Gin config of the applicability domain.
   * - ``--data-interface-cfg``
     - ``configs/data_interface/data_interface.gin``
     - Gin config of the data interface, i.e. where the cache lives.
   * - ``--models``
     - ``*``
     - Glob pattern over model cache keys.
   * - ``--splits``
     - ``*``
     - Glob pattern over split (data) cache keys.
   * - ``--no-calibrate``
     - off
     - Only fit the domains; skip calibrating them against saved models.
   * - ``--override-cache``
     - off
     - Refit domains and recalibrate even if they are already saved.
   * - ``--log-level``
     - ``INFO``
     - One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.

To process a single experiment instead, swap its processing plan for
``configs/processing_plans/fit_applicability_domain.gin`` and add the three lines above. The plan neither loads data
nor trains; it uses the cache keys of the experiment.

Inference fits a missing domain on first use as well (see :doc:`inference`), but it cannot calibrate it.
A fitted domain can also be exported with its model, so that predictions made from another project are scored the
same way (:doc:`bundles`).
