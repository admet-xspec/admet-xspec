Quick start
===========

ADMET-XSpec can be set up with both ``uv`` and ``conda``. Clone the repository and navigate to its directory. Then,
you can choose one of the two installation methods described below.

.. code-block:: bash

   git clone https://github.com/admet-xspec/admet-xspec.git
   cd admet-xspec

UV installation
---------------

.. _`official uv docs`: https://docs.astral.sh/uv/getting-started/

Follow the guide at the `official uv docs`_ to set up ``uv``.
Then, have ``uv`` create a ``.venv`` within the current directory and install packages from the lockfile
(``uv`` will download Python 3.11.8 if it is not available on your system):

.. code-block:: bash

   uv sync

Run a demo experiment with uv to test your installation:

.. code-block:: bash

   uv run process.py --cfg configs/examples/train_lgbm.gin

Conda installation
------------------

.. _miniconda: https://www.anaconda.com/download/success?reg=skipped

Install miniconda_ following the instructions for your operating system. The dependencies are declared in
``pyproject.toml``, which ``pip`` cannot install from directly in this repository, so we use ``uv pip`` inside
the conda environment:

.. code-block:: bash

   conda create -n xspec python=3.11.8
   conda activate xspec

   pip install uv
   uv pip install -r pyproject.toml

Run a demo experiment with Conda to test your installation:

.. code-block:: bash

   conda activate xspec # if you haven't already

   python -m process --cfg configs/examples/train_lgbm.gin

Four experiments to run right now
---------------------------------

These example configs run immediately after the installation, on the data shipped with the repository
(:doc:`datasets`). With conda, replace ``uv run process.py`` with ``python -m process``. The next chapters explain
how to build your own.

1. **Add rat and mouse data to a human dataset.** Trains a LightGBM classifier of acetylcholinesterase (AChE)
   inhibition on ECFP4 fingerprints with fixed hyperparameters, and evaluates it on human data from a scaffold split.

   .. code-block:: bash

      uv run process.py --cfg configs/examples/train_lgbm.gin

2. **Optimize hyperparameters.** Searches for the best random forest regressor of human AChE IC50 on ECFP counts,
   then trains, evaluates and saves it.

   .. code-block:: bash

      uv run process.py --cfg configs/examples/train_rf_optimize.gin

3. **Train on mixed human and rat data with attributed learning.** Trains a random forest regressor of monoamine
   oxidase A (MAO-A) inhibition that is told which dataset each molecule comes from (see :ref:`attributed-learning`).
   Rat molecules too similar to the human data are dropped first.

   .. code-block:: bash

      uv run process.py --cfg configs/examples/train_rf_attributed.gin

4. **Optimize a neural network.** Searches the architecture and training hyperparameters of a multi-layer
   perceptron regressor of human AChE IC50 on ECFP4 bits, then trains the best one found
   (see :ref:`mlp-predictors`). The slowest of the four.

   .. code-block:: bash

      uv run process.py --cfg configs/examples/train_mlp_optimize.gin

Once a model is trained, use it on new molecules with ``predict.py`` (:doc:`inference`). Both scripts accept
``--log-level`` (e.g. ``DEBUG``) to change how much is logged; :doc:`commands` lists every entry point.

Where to go next
----------------

- :doc:`overview` — how the pieces fit together, if you have not read it yet.
- :doc:`config` — write your own experiment config.
- :doc:`sourcing_data` — bring in your own molecules and labels.
