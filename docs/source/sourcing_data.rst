Data sourcing & setup
=====================

Each dataset lives in its own subdirectory somewhere in ``data/datasets``; how you organize the directories is up to
you. A dataset directory contains two files:

- **One** ``.csv`` **file with the molecules and labels.** ChEMBL exports can be dropped in unchanged. Any other
  dataset needs at least these two columns (the delimiter is detected automatically):

  - a **SMILES** column, named ``smiles``, ``SMILES``, ``Smiles`` or ``molecule``;
  - a **label** column with continuous or binary labels, named ``y``, ``Y``, ``label``, ``Label``, ``LABEL``
    or ``Standard Value``.

- ``params.yaml``, which tells the software how to interpret the data.

In ``params.yaml`` you give the dataset a short, descriptive **friendly name**, used to refer to it in experiment
configs. All known friendly names are listed in ``data/datasets/registry.txt``; the datasets that ship with the
repository are catalogued in :doc:`datasets`.

A dataset is identified by the pair **(friendly name, task setting)**. The regression and the binary classification
variant of the same data can therefore share a friendly name, while two directories with the same friendly name *and*
the same ``task_setting`` are an error.

Regression dataset setup
------------------------

As an example, we set up human acetylcholinesterase (AChE) IC50 data from ChEMBL. The data file goes to::

   data/datasets/AChE/human/regression/DOWNLOAD.csv

and is described by a ``params.yaml`` next to it.

``data/datasets/AChE/human/regression/params.yaml``:

.. code-block:: yaml
   :linenos:

   friendly_name: "AChE_human_pIC50"
   is_chembl: true
   task_setting: "regression"
   filter_criteria:
       Standard Units:
         - "nM"
       Standard Relation:
         - "'='"
       Standard Type:
         - "IC50"
   label_transformations:
     - "log10"
     - "negate"

**Line 1** provides the dataset's ``friendly_name``, which you will use
to refer to it in your experiment's ``.gin`` configs.

**Line 2** notes whether the dataset was downloaded from ChEMBL. ChEMBL exports are read as semicolon-separated files,
and their ``Standard Relation`` column is used when converting continuous labels to classes (see below). Set it to
``false`` for datasets from other sources.

**Line 3** sets the task: ``regression`` or ``binary_classification``.

**Lines 4–10** define the filter criteria. For a data point to remain in the set, it must have ``nM`` in
the ``Standard Units`` column, ``'='`` in the ``Standard Relation``
column, and ``IC50`` in the ``Standard Type`` column. The values of
units, relation, and type may change depending on what kind of
phenomenon you are trying to model and what kind of assay was used to
gather the data uploaded to ChEMBL.

.. note::

   Filter criteria are applied to any column that is present in the data file; criteria for missing
   columns (e.g. in non-ChEMBL datasets) are skipped with a warning.

**Lines 11–13** provide the label transformations to be used before
training, applied in the listed order. Two transformations are available: ``log10`` (rows with non-positive labels are
dropped) and ``negate``. In this example, we are transforming IC50 values into their
negated logarithms and using the transformed values as the new labels in training.

.. note::

   As ChEMBL reports IC50 in nM, ``-log10(IC50 [nM])`` equals pIC50 - 9. For example, an IC50 of 1 µM
   (1000 nM) becomes ``-3``.

Some of the shipped ``params.yaml`` files carry further keys — ``raw_or_derived``, ``category`` and
``dataset_params`` — which are bookkeeping left by the authors. The pipeline does not read them, and a new dataset
does not need them.

Binary classification dataset setup
-----------------------------------

Now the continuous AChE IC50 dataset can be easily used to train binary
classifiers in ADMET-XSpec. All you have to do is decide on a threshold
value that will allow the software to automatically assign all
samples to one of two AChE activity classes (``0`` or ``1``).

Let's create a separate subdirectory for the binary classification AChE
dataset — for example, ``data/datasets/AChE/human/binary_classification``.
Next, we copy the whole ChEMBL-sourced ``DOWNLOAD.csv`` from the
regression directory into our new classification directory. As the raw
data file is the same, changes will have to be made in ``params.yaml``
to enable ADMET-XSpec to parse this dataset for training binary
classifiers.

``data/datasets/AChE/human/binary_classification/params.yaml``:

.. code-block:: yaml
   :linenos:

   friendly_name: "AChE_human_pIC50"
   is_chembl: true
   task_setting: "binary_classification"
   filter_criteria:
       Standard Units:
         - "nM"
       Standard Type:
         - "IC50"
   threshold: -3
   label_transformations:
     - "log10"
     - "negate"

**Lines 1–2** are the same as in ``data/datasets/AChE/human/regression/params.yaml``. The friendly name can stay the
same, because **Line 3** sets a different task setting.

**Lines 4–8** keep the unit and type filters but drop the ``Standard Relation`` filter, so that censored
values (``<``, ``>``) can still be used where their class is unambiguous.

**Line 9** sets the threshold value used to map continuous labels onto binary classes.
**The threshold is applied after the label transformations** (lines 10–12), so it must be expressed in the
transformed units: ``-3`` corresponds to an IC50 of 1 µM. Values of :math:`y` greater than
or equal to the threshold are assigned class ``1`` (active), while all other data
points are assigned class ``0`` (inactive). For ChEMBL datasets, a data point whose ``Standard Relation`` does not
allow an unambiguous assignment is dropped.

.. tip::

   Apart from numbers, the ``threshold`` setting also accepts ``"median"``, which
   sets the threshold at the median of the (transformed) labels :math:`y` of this dataset and results in an
   approximately balanced dataset.

.. _sharing-a-threshold:

Sharing a threshold between datasets
------------------------------------

The rat and mouse AChE datasets should be split into classes in a way that is consistent with the human data.
This is done with ``threshold_source``, as in
``data/datasets/AChE/rat/binary_classification/params.yaml``:

.. code-block:: yaml
   :lineno-start: 9

   threshold: null
   threshold_source: "AChE_human_pIC50"

When ``threshold_source`` is set, it takes precedence over ``threshold``, and the dataset uses **the same threshold as
the** ``threshold_source`` **dataset**. Here, the rat data is classified with the human threshold of ``-3``
(IC50 = 1 µM). Note that:

- the ``threshold_source`` dataset is looked up with the same task setting, so it must be another
  ``binary_classification`` dataset;
- if the source's threshold is ``"median"``, it resolves to the median of the **source's** transformed labels (the value
  used to classify the source itself), not of the current dataset;
- the source may itself have a ``threshold_source``; such chains are followed, but a dataset must not refer back to
  itself, directly or through a cycle;
- the threshold is applied to the transformed labels of the current dataset, so both datasets should use the same
  ``label_transformations``.

.. _the-prepared-dataset:

The prepared dataset
--------------------

On first use, the SMILES are cleaned (canonicalized, neutralized and stripped of counterions), and the filters, label
transformations and threshold are applied. The result is saved as ``prepared_data.csv`` in the dataset's directory,
together with a ``preparation_log``. For classification, the continuous label is kept in the ``y_cont`` column.

To inspect the result before training, run the ``normalize.gin`` plan, which stops after this stage
(see :doc:`processing_plans`).

.. important::

   Prepared datasets are cached. After changing ``params.yaml``, delete the dataset's ``prepared_data.csv`` (and the
   train-test splits and models built from it in ``data/cache``) or run with
   ``ProcessingPipeline.override_cache = True``. ``python -m scripts.clear_prepared_data_cache`` deletes every
   ``prepared_data.csv`` at once, after confirmation. :doc:`cache` lists what to invalidate when.
