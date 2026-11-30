# Chemical stability triage from RDKit's BRENK catalog

Takes a pandas DataFrame of SMILES, standardises each structure with your
`admet_xspec.utils.get_clean_smiles`, matches it against RDKit's BRENK alert catalog,
and writes a CSV where every one of the 105 BRENK criteria is a binary column
alongside three per-axis stability scores.

mini-xspec ships the same module as `mini_xspec.stability`, cleaning with
`mini_xspec.standardize` instead. Keep the two in step — see
[`mini-xspec/README.md`](../../mini-xspec/README.md).

## Install

```
pip install rdkit pandas
# pyyaml only if you want YAML config overrides
```

Run from the project root so `admet_xspec.utils` is importable, or pass
`clean_fn=` explicitly.

## Use

```python
import pandas as pd
from admet_xspec.stability.checker import BrenkChecker

df = pd.read_csv("compounds.csv")          # has `smiles` and `id`
checker = BrenkChecker(smiles_col="smiles", id_col="id")

result = checker.assess(df)               # same index as df, df untouched
combined = df.join(result.drop(columns=["id", "input_smiles"]))

checker.assess_to_csv(df, "stability.csv")  # + stability.csv.meta.json
```

```
python -m admet_xspec.stability.cli compounds.csv -o stability.csv --smiles-col smiles --id-col id
```

The full column schema is available before any data is read, via
`checker.alert_columns` and `checker.output_columns`. Every run emits every
BRENK column, mostly zeros, so batches concatenate safely.

## Output

| group | columns |
|---|---|
| identity | `id` (optional), `input_smiles`, `clean_smiles` |
| status | `valid` |
| summary | `n_alerts`, `score_electrophile`, `score_hydrolytic`, `score_redox_thermal`, `score_total`, `tier`, `alerts` |
| alerts | 105 × `brenk_*`, alphabetical, `Int8` |

`alerts` is the semicolon-joined list of original BRENK descriptions that fired.
Redundant with the binary columns, but it is the column a chemist actually reads
in a spreadsheet 112 columns wide.

### Missing values

When `get_clean_smiles` returns `None` — non-string input, unparseable SMILES, or
nothing left after salt stripping — the row is emitted with `valid=False` and
**`pd.NA` in every alert, score, tier and summary column**. A `0` in an alert
column therefore always means "examined and not matched", never "not examined".

`pd.NA` writes to CSV as an empty cell and reads back as `float64` unless you
restore dtypes. Use the provided reader:

```python
from admet_xspec.stability.io import read_results
df = read_results("stability.csv")   # applies the dtype map from the sidecar
```

### Metadata sidecar

`stability.csv.meta.json` records the RDKit version, catalog entry count,
a fingerprint of the catalog contents, the column-to-BRENK-description map, the
dtype map, and the config used. The fingerprint is the only way to notice after
the fact that an RDKit upgrade changed your feature schema.

## Scoring

Three axes, weighted for **assay and physiological conditions**: aqueous buffer
at pH 7.4 and 37 °C, assay windows of hours to days, millimolar glutathione in
cell systems, serum hydrolases in plasma media, DMSO stocks with freeze-thaw and
air exposure.

- `score_electrophile` — covalent reactivity toward thiols and amines
- `score_hydrolytic` — solvolysis in buffer or cleavage by serum hydrolases
- `score_redox_thermal` — autoxidation, redox cycling, photolability

That target changes the weighting relative to a storage-safety view. Azides and
nitro groups dominate a shelf-safety ranking but are unremarkable in buffer over
48 hours, so they are weighted low here. Catechols and hydroquinones are
perfectly safe on a shelf but autoxidise readily in bicarbonate-buffered media,
generating H₂O₂ and quinones, so they are weighted high.

Within an axis, score = worst severity hit + 0.5 per additional distinct hit,
capped at 4. **Not a sum** — a plain sum ranks four mild flags above one acyl
chloride, which inverts the chemistry. This also absorbs the catalog's
overlapping entries: benzyl azide trips `Azido_group`, `diazo_group` and
`quaternary_nitrogen_3` for one functional group, and a sum would triple-count it.

`tier` from `score_total`: `clean` (0) / `watch` (<2) / `labile` (<3) / `avoid` (≥3).

Severities live in `admet_xspec/stability/config.py` and are overridable per-run:

```python
BrenkChecker(config_path="my_weights.yaml")
```

A config key that does not match a real catalog entry raises rather than
silently weighting nothing.

## Limitations — read this before trusting a clean result

**BRENK is a lead-unsuitability and toxicophore filter, not a stability filter.**
This tool derives a stability signal from it. The two overlap substantially but
not completely, and the gaps are not edge cases.

### Confirmed blind spots

Verified against this RDKit build (RDKit 2025.03.6, 105 catalog entries):

| molecule | why it matters | BRENK hits |
|---|---|---|
| ethyl benzoate | plain esters are the commonest hydrolytic liability in med chem | none |
| enalapril | ester prodrug, cleaved by plasma esterases | none |
| penicillin G | β-lactam; the catalog has `four_member_lactones` but no lactam entry | none |
| benzenesulfonyl fluoride | potent covalent warhead | none |
| phenyl vinyl sulfone | potent covalent warhead | none |

Nothing in the catalog covers carbamates, carbonates, acetals, ketals,
anhydrides as a distinct class, boronic esters, silyl ethers, diazonium salts,
sulfonate esters, or lactones above four atoms. **A zero score is not a
stability claim.**

### Entries that do not mean what their name suggests

- `Michael_acceptor_1` is the entire class. It fires identically on an
  acrylamide warhead, cinnamic acid, and a deactivated β-amino enone. There is
  no way to rank within the class from this catalog.
- `phthalimide` also matches maleimides and NHS esters, both potent
  electrophiles, alongside inert phthalimides. Weighted for the reactive members.
- `heavy_metal` fires on boronic acids.
- `Oxygen-nitrogen_single_bond` fires on every nitro group and every peroxide, so
  it is largely redundant. Deliberately weighted 1 so nitroaromatics are not
  penalised twice for a group that is stable at pH 7.4.
- `diazo_group` fires on organic azides.
- `crown_ether` does not match 18-crown-6 or 12-crown-4.
- `imine_1` and `imine_2` fire on biguanides, so metformin — stable indefinitely
  at pH 7.4 — scores as hydrolytically labile.

### Structural

Substructure alerts are context-blind: the same epoxide is a reagent in one
molecule and an inert natural-product motif in another. Reactivity depends on
pH, solvent, temperature and concentration, none of which are in a SMILES. There
is no continuous descriptor layer, so two molecules hitting the same alert set
receive byte-identical scores — there is no electrophilicity index, no
HOMO/LUMO, no "borderline".

Treat a high score as a prompt to look at the structure, and the `alerts` column
as the actual product.

## Catalog drift

The column schema comes from RDKit's catalog, so an RDKit upgrade can change it.
Nothing pins the catalog at import time; instead every run records
`catalog_n_entries` and `catalog_fingerprint` (a hash of the entry descriptions)
in the `.meta.json` sidecar, so two result files made under different RDKit
versions are distinguishable after the fact. Compare those fields before pooling
results from different environments.
