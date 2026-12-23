API reference
=============

Pipelines
---------

.. automodule:: admet_xspec.processing_pipeline

.. automodule:: admet_xspec.inference_pipeline

Data handling
-------------

See :doc:`sourcing_data` for dataset preparation and :doc:`featurizers` for what each featurizer computes.

.. automodule:: admet_xspec.data.data_interface

.. automodule:: admet_xspec.data.split

.. automodule:: admet_xspec.data.featurizer

.. automodule:: admet_xspec.data.sim_filter

Applicability domain
--------------------

See :doc:`applicability_domain` for how these are used.

.. automodule:: admet_xspec.data.applicability_domain

Predictors
----------

.. automodule:: admet_xspec.predictor.predictor_base

.. automodule:: admet_xspec.predictor.scikit_base

.. automodule:: admet_xspec.predictor.scikit_predictors

Model export
------------

See :doc:`bundles` for the bundle format and for ``mini_xspec``, the package that reads one.

.. automodule:: admet_xspec.export

Chemical stability
------------------

See :doc:`stability` for how these are used.

.. automodule:: admet_xspec.stability.checker

.. automodule:: admet_xspec.stability.scoring

.. automodule:: admet_xspec.stability.catalog

.. automodule:: admet_xspec.stability.config

.. automodule:: admet_xspec.stability.io

Utilities
---------

.. automodule:: admet_xspec.utils
   :members: get_clean_smiles
