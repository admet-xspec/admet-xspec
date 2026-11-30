===========================
Chemical stability triage
===========================

.. admonition:: Goals
   :class: tip

   After reading this section, you will be able to:

   #. Flag molecules that are likely to decompose or react covalently under assay conditions.
   #. Read the alert columns, the severity scores and the tier a molecule lands in.
   #. Re-weight the alerts for your own assay, and know what the tool cannot tell you.

Before trusting an ADMET measurement — or a model prediction — for a compound, it is worth asking whether the molecule
survives the assay at all. A compound that hydrolyses in buffer, oxidises in medium or alkylates the first nucleophile
it meets produces a number, but not a number about the property you set out to measure.

:mod:`admet_xspec.stability` is a **triage** tool for that question. It matches molecules against RDKit's BRENK
structural-alert catalog (105 alerts) and aggregates the hits into severity scores on three chemically-motivated axes.
It is deliberately cheap: substructure matching only, no quantum chemistry, no kinetics.

.. note::

   The same triage ships inside **mini-xspec** as ``mini_xspec.stability``, so it can be run from a project that does
   not install this repository — see :ref:`bundles-stability`. Everything on this page applies to it unchanged; only
   the import path and the entry point differ.

.. danger::

   **A clean result is not a stability claim.** BRENK is a lead-unsuitability and toxicophore filter, not a stability
   filter, and it is silent on a number of genuinely labile motifs. Use a non-zero score as a reason to look closer;
   never use a zero as evidence that a compound is fine. See :ref:`stability-limitations`.

The assay regime it is tuned for
--------------------------------

The severity weights assume the conditions an ADMET assay actually runs in, not shelf storage:

- aqueous buffer at pH 7.0-7.4, 37 °C, over hours to days;
- glutathione present in cell-based assays;
- serum hydrolases in plasma-based assays;
- DMSO stock solutions going through freeze-thaw cycles.

That choice changes the weights. Azides, for instance, score only moderately — they are a safety problem, but kinetically
inert in buffer — while catechols score high, because they autoxidise in culture medium within hours.

The three axes
--------------

Every alert is assigned a severity of 1 (minor), 2 (material) or 3 (severe) on one or more axes. An alert weighted ``0``
or ``[]`` is still reported in its own column, but contributes nothing to the scores; 21 of the 105 alerts ship that way,
because they flag lead-likeness or toxicity rather than instability.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Axis
     - Decomposition route
   * - ``electrophile``
     - Reacts covalently with nucleophiles — glutathione, lysine and cysteine residues, buffer amines.
   * - ``hydrolytic``
     - Breaks down on contact with water, catalysed by acid, base or serum hydrolases.
   * - ``redox_thermal``
     - Autoxidises in medium, or decomposes on light or heat.

How the scores are aggregated
-----------------------------

Scores are **not** sums. Within an axis:

.. math::

   \text{score}_{\text{axis}} = \min\!\big(\max(\text{severities}) + 0.5 \cdot (n_{\text{hits}} - 1),\; 4.0\big)

that is, the worst hit, plus 0.5 for each additional distinct hit, capped at 4. ``score_total`` applies the same formula
across the non-zero axis scores, again with a 0.5 increment and a cap of 4.

Summing would be wrong in both directions. It would rank four mild flags above one acyl chloride, and it would
triple-count a single functional group: benzyl azide trips ``Azido_group``, ``diazo_group`` and
``quaternary_nitrogen_3`` for one azide.

Note that ``score_total`` can exceed every individual axis score, because trouble on two independent routes is worse
than trouble on one:

.. code-block:: text

   acetyl chloride   CC(=O)Cl      electrophile 3.0, hydrolytic 3.0  ->  total 3.5  (avoid)
   catechol          Oc1ccccc1O    redox_thermal 3.0                 ->  total 3.0  (avoid)
   ethyl benzoate    CCOC(=O)...   no alerts                         ->  total 0.0  (clean)

``tier`` is the label of the highest threshold the total reaches:

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Tier
     - ``score_total``
     - Reading
   * - ``clean``
     - exactly 0
     - No alert fired. **Not** a statement that the molecule is stable.
   * - ``watch``
     - 0.01 to <2
     - Minor flags; usually fine, worth knowing about.
   * - ``labile``
     - 2 to <3
     - Expect measurable decomposition under assay conditions.
   * - ``avoid``
     - 3 and above
     - Treat measurements on this compound as suspect unless stability was checked.

Running it
----------

The repository script ``stability.py`` is the usual entry point. It keeps every column of the input file and appends
the generated ones:

.. code:: bash

   python stability.py -i compounds.csv -o compounds_stability.csv --smiles-col smiles

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Option
     - Default
     - Description
   * - ``-i`` / ``--input``
     - required
     - Input ``.csv``.
   * - ``-o`` / ``--output``
     - ``<input stem>_stability.csv``
     - Output ``.csv``.
   * - ``--in-place``
     - off
     - **Overwrites the input file.** Combine with ``-o`` to write both.
   * - ``--smiles-col``
     - ``smiles``
     - Auto-detected from the usual SMILES column names (see :doc:`sourcing_data`) if absent.
   * - ``--alert-config``
     - ``None``
     - YAML or JSON file re-weighting the alerts (see below).
   * - ``--alert-prefix``
     - ``brenk_``
     - Prefix of the per-alert columns.
   * - ``--no-salt-removal``
     - off
     - Keep counterions instead of stripping them.
   * - ``--n-jobs``
     - ``1``
     - Worker processes. **No effect below 20 000 unique SMILES**, where the serial path is faster anyway.
   * - ``--no-metadata``
     - off
     - Skip the ``.meta.json`` sidecar.
   * - ``--log-level``
     - ``INFO``
     - One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.

Re-running the same file is safe: stability columns left by an earlier run are dropped before the new ones are added.
The log reports the tier counts and the ten most frequent alerts.

A lighter, project-independent CLI lives in the subpackage itself. It emits only the generated columns, so an
identifier has to be named explicitly with ``--id-col``, and it also reads whitespace-separated ``.smi`` files:

.. code:: bash

   python -m admet_xspec.stability.cli compounds.csv -o stability.csv --id-col id --quiet-rdkit
   python -m admet_xspec.stability.cli screen.smi -o screen_stability.csv --n-jobs 8 -v

Its flags are spelled differently: ``--config`` and ``--prefix`` rather than ``--alert-config`` and ``--alert-prefix``,
``-o`` is required, and it has ``--id-col`` and ``--quiet-rdkit`` but no ``--in-place``.

.. note::

   Neither CLI is installed as a console script, so there is no ``stability`` command on your ``PATH`` — despite what
   ``python -m admet_xspec.stability.cli --help`` prints in its usage line. ``python -m admet_xspec.stability`` does
   not work either; the module path above is required.

From Python
-----------

.. code-block:: python

   from admet_xspec.stability.checker import BrenkChecker
   from admet_xspec.stability.io import read_results

   checker = BrenkChecker(smiles_col="smiles", id_col="id")
   result = checker.assess(df)              # same index as df; df is not mutated
   combined = df.join(result.drop(columns=["id", "input_smiles"]))

   checker.assess_to_csv(df, "stability.csv")   # also writes stability.csv.meta.json
   back = read_results("stability.csv")         # restores the nullable dtypes

.. important::

   ``admet_xspec.stability`` has no package-level re-exports, so import from the submodule:
   ``from admet_xspec.stability.checker import BrenkChecker``, not
   ``from admet_xspec.stability import BrenkChecker``.

Read results back with :func:`~admet_xspec.stability.io.read_results`, not with a plain ``pd.read_csv``. The alert
columns are nullable ``Int8``, and ``read_csv`` turns their missing values into ``NaN``, silently promoting every
alert column to ``float64``. ``read_results`` reapplies the dtype map from the sidecar.

The schema is available before any data is read — ``checker.alert_columns``, ``checker.output_columns``,
``checker.dtypes`` and ``checker.schema`` — which is convenient for allocating an output table up front.

:class:`~admet_xspec.stability.checker.BrenkChecker` also accepts ``clean_fn`` to replace the SMILES cleaner,
``strict_config`` to downgrade unknown config keys from an error to a warning, and ``quiet_rdkit`` to silence RDKit's
parse logging.

Output columns
--------------

116 columns with an identifier, 115 without, in this order:

.. list-table::
   :header-rows: 1
   :widths: 32 18 50

   * - Column
     - dtype
     - Content
   * - ``<id_col>``
     - as input
     - Only if ``id_col`` was given.
   * - ``input_smiles``
     - ``object``
     - The SMILES as supplied.
   * - ``clean_smiles``
     - ``object``
     - After salt stripping, neutralization and canonicalization.
   * - ``valid``
     - ``boolean``
     - Whether the molecule could be cleaned and parsed.
   * - ``n_alerts``
     - ``Int16``
     - Number of distinct alerts that fired.
   * - ``score_electrophile``, ``score_hydrolytic``, ``score_redox_thermal``, ``score_total``
     - ``Float32``
     - The aggregated severities.
   * - ``tier``
     - ``object``
     - ``clean``, ``watch``, ``labile`` or ``avoid``.
   * - ``alerts``
     - ``object``
     - Semicolon-joined BRENK descriptions that fired, e.g. ``Azido_group;diazo_group;quaternary_nitrogen_3``.
   * - ``brenk_*``
     - ``Int8``
     - 105 binary columns, alphabetical. Always all 105, so batches concatenate cleanly.

**Missing values mean "not examined".** When the cleaner cannot produce a molecule — a non-string input, an
unparseable SMILES, or nothing left after salt stripping — the row is kept with ``valid = False`` and ``pd.NA`` in
every alert, score, tier and summary column. A ``0`` in an alert column therefore always means "examined and did not
match", never "not examined".

One consequence: the ``alerts`` cell is an empty string for a valid molecule with no hits, which round-trips through
CSV as ``NaN`` — the same as an invalid row. Distinguish them with ``valid`` or ``n_alerts``, not with ``alerts``.

Duplicate SMILES are assessed once and expanded back over all rows, which matters for screening files that typically
carry 10-30% duplicates.

The metadata sidecar
--------------------

Unless disabled, each output CSV gets a ``<output>.meta.json`` next to it — note the suffix is appended, so
``stability.csv`` yields ``stability.csv.meta.json``. It records ``generated_utc``, ``rdkit_version``,
``pandas_version``, ``catalog`` (always ``BRENK``), ``catalog_n_entries``, ``catalog_fingerprint``,
``column_to_brenk_description``, ``dtypes``, ``smiles_col``, ``id_col``, ``remove_salt``, the full ``config`` used, and
the ``rows`` and ``tier_counts`` summaries.

.. code-block:: json

   {"catalog": "BRENK", "catalog_n_entries": 105, "catalog_fingerprint": "fc009fd009466480",
    "rows": {"total": 5, "valid": 4, "invalid": 1},
    "tier_counts": {"avoid": 3, "clean": 1}}

Nothing pins the catalog version: the alerts come from whichever RDKit is installed. ``catalog_n_entries`` and
``catalog_fingerprint`` (a short hash of the sorted alert descriptions) are what let you tell whether two result files
are comparable. Compare them before pooling results produced in different environments.

Re-weighting the alerts
-----------------------

The substructure definitions belong to RDKit and cannot be extended from here — **you can re-weight the existing 105
alerts, but you cannot add new ones** without patching RDKit. What this package owns is the weighting and the column
schema.

Pass a YAML or JSON file (the format is chosen by suffix) to ``--alert-config`` or ``BrenkChecker(config_path=...)``:

.. code-block:: yaml

   severities:
     aldehyde: [[electrophile, 3]]     # keyed by the BRENK description, not the column name
   aggregation:
     total_cap: 5.0
   tiers:
     - [0.0, "ok"]
     - [1.0, "risky"]

The three keys merge differently: ``severities`` and ``aggregation`` are merged into the defaults, so you can override
one alert or one knob and keep the rest, while ``tiers`` is **replaced wholesale**.

Keys are the original BRENK descriptions — ``acid_halide``, ``">_2_ester_groups"``, ``"Carbo_cation/anion"`` — not the
slugified column names. A key that matches no alert raises rather than silently weighting nothing; pass
``strict_config=False`` to downgrade that to a warning. An unknown axis name always raises.

The defaults are in :mod:`admet_xspec.stability.config`: ``AXES``, ``DEFAULT_SEVERITIES``, ``AGGREGATION``
(``extra_hit_increment`` 0.5, ``axis_cap`` 4.0, ``cross_axis_increment`` 0.5, ``total_cap`` 4.0) and
``TIER_THRESHOLDS``.

.. warning::

   If you replace ``tiers`` with labels other than ``clean``, ``watch``, ``labile`` and ``avoid``, the per-tier counts
   printed by both CLIs disappear: that summary iterates over the default labels. The ``tier`` column in the output
   is correct regardless; only the printed summary is affected.

.. _stability-limitations:

What it does not cover
----------------------

BRENK was assembled to flag compounds unsuitable as leads, which overlaps with instability without being the same
thing. Motifs that are genuinely labile under assay conditions and that **no alert matches**:

- plain alkyl esters, and therefore most ester prodrugs — ethyl benzoate and enalapril both come back ``clean``;
- β-lactams, including penicillin G;
- sulfonyl fluorides and vinyl sulfones;
- carbamates, carbonates, acetals as a class, boronic esters, silyl ethers, diazonium salts, and lactones larger than
  four atoms.

Sulfonate esters do match an alert, but one weighted zero.

Some alert names also mean something other than they appear to, which matters when reading the ``alerts`` column:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Alert
     - Also, or actually, matches
   * - ``heavy_metal``
     - Boronic acids.
   * - ``phthalimide``
     - Maleimides and NHS esters.
   * - ``diazo_group``
     - Organic azides.
   * - ``imine_1`` / ``imine_2``
     - Guanidines — which is why metformin scores ``avoid``.
   * - ``hydroquinone``
     - *para*-aminophenols, so paracetamol flags.
   * - ``aniline``
     - Primary aryl amines only.
   * - ``crown_ether``
     - Not 18-crown-6 or 12-crown-4.
   * - ``Michael_acceptor_1``
     - The whole class at once; it cannot rank within it.

``admet_xspec/stability/ALERTS.md`` is the per-alert reference: what each alert matches, its severities and why it is
weighted that way.

.. note::

   This subpackage is outside the repository's test suite, and unlike the rest of the pipeline it is configured with
   plain YAML or JSON rather than ``gin``. Treat its scores as triage, and confirm anything that matters
   experimentally.
