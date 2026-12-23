Datasets shipped with the repository
====================================

The repository ships 28 dataset directories under ``data/datasets``, carrying 19 distinct friendly names across
seven endpoints. They are what the example experiments run on, and they are usable as augmenting data for your own
work. :doc:`sourcing_data` explains how to add more.

Every name below is a **friendly name**: the string you put in ``ProcessingPipeline.datasets`` and
``ProcessingPipeline.test_origin_dataset``. A name shared by two rows of the *Task* column exists as two directories,
one per task setting, and ``ProcessingPipeline.task_setting`` picks between them.

.. note::

   The molecule counts are the raw rows of the shipped file, before SMILES cleaning, filtering and deduplication.
   The prepared dataset is usually smaller; the exact number is reported in the ``preparation_log``
   (:ref:`the-prepared-dataset`).

Cross-species endpoints
-----------------------

These are the sets the tool was built for: the same endpoint measured in human and in at least one other species,
with the non-human thresholds tied to the human one through ``threshold_source`` (see
:ref:`sharing-a-threshold`).

.. list-table::
   :header-rows: 1
   :widths: 26 12 12 12 38

   * - Friendly name
     - Species
     - Task
     - Rows
     - Notes
   * - ``AChE_human_pIC50``
     - human
     - reg, clf
     - 9731
     - Acetylcholinesterase IC50, ChEMBL. Classification threshold ``-3`` (IC50 = 1 µM).
   * - ``AChE_rat_pIC50``
     - rat
     - reg, clf
     - 1920
     - Threshold from ``AChE_human_pIC50``.
   * - ``AChE_mouse_pIC50``
     - mouse
     - reg, clf
     - 692
     - Threshold from ``AChE_human_pIC50``.
   * - ``MAOA_human_pIC50``
     - human
     - reg, clf
     - 5391
     - Monoamine oxidase A IC50, ChEMBL. Classification threshold ``-3``.
   * - ``MAOA_rat_pIC50``
     - rat
     - reg, clf
     - 1228
     - Threshold from ``MAOA_human_pIC50``.
   * - ``MAOA_human_inhibition``
     - human
     - --
     - 2421
     - Percent inhibition, ChEMBL. No ``task_setting``, so it is not selectable as a pipeline dataset as shipped.
   * - ``MAOA_rat_inhibition``
     - rat
     - --
     - 435
     - As above.
   * - ``liver_human_pT12``
     - human
     - reg, clf
     - 5644
     - Liver microsomal half-life (``T1/2``, hours), ChEMBL. Classification threshold ``0.3``.
   * - ``liver_rat_pT12``
     - rat
     - reg, clf
     - 2932
     - Threshold from ``liver_human_pT12``.
   * - ``liver_mouse_pT12``
     - mouse
     - reg, clf
     - 1778
     - Threshold from ``liver_human_pT12``.

Single-species endpoints
------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 12 12 50

   * - Friendly name
     - Task
     - Rows
     - Endpoint and source
   * - ``hERG_IC50``
     - reg, clf
     - 18588
     - hERG channel IC50, ChEMBL. Classification threshold ``"median"``.
   * - ``hlm``
     - clf
     - 6013
     - Human liver microsomal stability, from the
       `DILI Predictor datasets <https://srijitseal.com/DILI_Predictor/datasets.html>`_.
   * - ``iDILI-MT``
     - clf
     - 1919
     - Drug-induced liver injury.
   * - ``LogD_MoleculeNet``
     - reg
     - 4200
     - Lipophilicity (logD 7.4), from `MoleculeNet <https://moleculenet.org/datasets-1>`_.
   * - ``LogD_74``
     - reg
     - 1130
     - Lipophilicity (logD 7.4), from `logd74 <https://github.com/nanxstats/logd74>`_.
   * - ``AqSolDB``
     - reg
     - 9982
     - Aqueous solubility, from `AqSolDB <https://github.com/mcsorkun/AqSolDB>`_.
   * - ``ESOL``
     - reg
     - 1128
     - Aqueous solubility (Delaney).
   * - ``permeability_bioassay``
     - clf
     - 7807
     - Blood-brain barrier permeability, from B3DB.
   * - ``permeability_pampa``
     - clf
     - 2177
     - PAMPA permeability.

Using one as augmenting data
----------------------------

An augmented run lists the human dataset and its non-human counterparts, and names the human one as the test
origin:

.. code-block:: text

   ProcessingPipeline.datasets = [
      'AChE_human_pIC50',
      'AChE_rat_pIC50',
      'AChE_mouse_pIC50'
   ]
   ProcessingPipeline.test_origin_dataset = 'AChE_human_pIC50'
   ProcessingPipeline.task_setting = 'binary_classification'

``configs/examples/train_lgbm.gin`` is exactly this experiment, ready to run (:doc:`quickstart`).

.. warning::

   The shipped data is provided for reproducing and extending the published experiments. Check the licence of the
   original source before redistributing any of it, including indirectly: an exported applicability domain carries
   the training SMILES with it (:doc:`bundles`).
