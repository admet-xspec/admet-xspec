Command reference
=================

Every command-line entry point, in one place. The pipeline itself is configured through gin, not through flags, so
most of these take little more than a path to a config file; the chapter linked in the last column is where the
configuration is described.

Run the commands from the repository root. With ``uv``, prefix them with ``uv run``; inside a conda environment,
run ``python -m <module>`` instead of ``uv run <script>.py``.

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Command
     - Does
     - Documented in
   * - ``process.py``
     - Runs a training experiment: prepares data, splits, trains, evaluates, fits the applicability domain.
     - :doc:`training`
   * - ``predict.py``
     - Predicts on new molecules with a model from the cache.
     - :doc:`inference`
   * - ``applicability_domain.py``
     - Fits applicability domains for cached splits and calibrates saved models against them.
     - :doc:`applicability_domain`
   * - ``stability.py``
     - Runs the BRENK structural-alert triage over a CSV of molecules.
     - :doc:`stability`
   * - ``python -m scripts.export_bundle``
     - Exports a cached model as a portable bundle.
     - :doc:`bundles`
   * - ``python -m scripts.clear_prepared_data_cache``
     - Deletes every ``prepared_data.csv``, after confirmation.
     - :doc:`cache`
   * - ``mini-xspec``
     - Reads bundles from a project that does not install ADMET-XSpec. Installed with mini-xspec, not here.
     - :doc:`mini_xspec`

Training and inference
----------------------

``process.py`` and ``predict.py`` take the same two options:

.. list-table::
   :header-rows: 1
   :widths: 25 30 45

   * - Option
     - Default
     - Description
   * - ``--cfg`` / ``-c``
     - ``configs/examples/train_lgbm.gin`` (``process.py``)
     - The experiment's general config. Everything else is set inside it.
   * - ``--log-level``
     - ``INFO``
     - One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.

.. code-block:: bash

   uv run process.py --cfg configs/examples/train_lgbm.gin
   uv run predict.py --cfg configs/examples/predict.gin --log-level DEBUG

   # the conda equivalents
   python -m process --cfg configs/examples/train_lgbm.gin
   python -m predict --cfg configs/examples/predict.gin

The console output of a run is also written next to its results, as ``training_log/console.log``
(:doc:`training`).

Everything else
---------------

The remaining commands have options of their own, listed with the feature they belong to:

- ``applicability_domain.py`` — :ref:`fitting domains for models trained earlier <fitting-domains-later>`;
- ``stability.py`` — :ref:`running the stability triage <running-stability>`;
- ``python -m scripts.export_bundle`` — :ref:`exporting a bundle <exporting-a-bundle>`;
- ``mini-xspec info`` / ``verify`` / ``predict`` / ``alerts`` — :ref:`the mini-xspec command line <mini-xspec-cli>`.

``python -m scripts.clear_prepared_data_cache`` takes no options; it lists the ``prepared_data.csv`` files it found
and asks before deleting them.
