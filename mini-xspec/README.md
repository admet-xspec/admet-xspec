# mini-xspec

Run models trained with [ADMET-XSpec](../README.md) from a project that has its own
library versions.

ADMET-XSpec pins `numpy==2.3.3`, `scikit-learn==1.7.2`, `pandas==2.3.3` and more, because
training needs to be reproducible. Inference does not need those pins, and a project that
only wants predictions should not have to adopt them. mini-xspec is the inference half on
its own: no gin, no Optuna, no pipelines, no caches, and version *ranges* instead of pins.
It also carries the structural stability alerts, which need no bundle at all.

```python
from mini_xspec import Predictor

logd = Predictor.from_bundle("bundles/logd")
logd.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])
```

```
                 smiles           smiles_clean error  LogD_MoleculeNet
                    CCO                    CCO  None         -0.524316
  CC(=O)Oc1ccccc1C(=O)O  CC(=O)Oc1ccccc1C(=O)O  None         -0.730579
```

## Install

mini-xspec is not on PyPI. Install it from a checkout of the ADMET-XSpec repository, or
straight from git:

```bash
pip install ./mini-xspec
pip install "mini-xspec[lightgbm] @ git+https://github.com/admet-xspec/admet-xspec#subdirectory=mini-xspec"
```

Extras match the estimator the bundle holds: `lightgbm`, `xgboost`, or `all`. Random
forests, SVMs and MLPs need nothing beyond the base dependencies.

## Bundles

A bundle is a directory, produced from the training repository:

```bash
python -m scripts.export_bundle \
    --model-key LogD_MoleculeNet_LightGBM_reg_maplight_featurizer_2d9ee \
    --data-key  scaffold_7764c_nofilter_15c7f \
    --name logd --out bundles
```

```
bundles/logd/
  manifest.json      what the model is, how to featurize, provenance, versions
  estimator.joblib   the fitted estimator, and nothing else
  arrays.npz         scaler parameters, applicability-domain reference set
  reference.csv      molecules with the predictions this model made at export
```

Two properties matter.

**No first-party classes are pickled.** `estimator.joblib` contains only a scikit-learn,
LightGBM or XGBoost object. The feature pipeline is described in JSON, and the scaler is
stored as its `mean_`/`scale_` arrays rather than as a pickled transformer. So loading a
bundle never requires ADMET-XSpec to be installed, or to still use the module paths it
used at training time. The exporter writes the estimator on its own and everything around
it as data, so there is no first-party class in a bundle to import.

**Every bundle can prove it still works.** `reference.csv` holds the predictions the model
made when it was exported. `Predictor.from_bundle` re-predicts those molecules and refuses
to load if the numbers moved:

```
Bundle `logd` does not reproduce its reference predictions in this environment:
18 of 20 molecules differ.

                      smiles  expected    actual  matches
       CC(=O)Oc1ccccc1C(=O)O -0.730579 -0.481726    False
        CN1CCC[C@H]1c1cccnc1  0.432264  0.477897    False

package       exported with  ->  installed here
rdkit         2025.03.6      ->  2023.09.6
scikit-learn  1.7.2          ->  1.5.2
```

This is not hypothetical. RDKit 2025.03 re-ordered the columns of the ErG fingerprint,
which every MapLight model uses: under an older RDKit those features are permuted and the
model returns confidently wrong numbers, with no error anywhere. Verification is on by
default for that reason. Pass `verify=False` once an environment is known good.

Descriptor columns are handled before it gets that far. Both descriptor featurizers are
pinned to a fixed list of names on the training side, the bundle records that list, and
mini-xspec computes those descriptors by name. An RDKit that cannot provide one raises on
load, naming it, rather than quietly producing a narrower feature matrix.

## Usage

### One model

```python
from mini_xspec import Predictor

predictor = Predictor.from_bundle("bundles/logd", n_threads=1)
result = predictor.predict(["CCO", "not a molecule", "c1ccccc1O"])
```

Returns one row per input, in input order:

| column | meaning |
| --- | --- |
| `smiles` | the input, unchanged |
| `smiles_clean` | after salt stripping, neutralization and canonicalization |
| `<task>` | the prediction: a value, or a positive-class probability |
| `<task>_class` | classifiers only: the hard label at the model's threshold |
| `<task>_ad_support` | 0-1 applicability score, if the bundle has a domain |
| `<task>_ad_support_decile` | its tenth, 1-10, where 10 is the best supported |
| `<task>_ad_similarity` | the raw mean Tanimoto similarity the score comes from |
| `<task>_ad_nearest_smiles` | nearest training molecule |
| `error` | why a row has no prediction, or `None` |

Molecules RDKit cannot parse never raise: they get an empty prediction and a reason. The
same is true of a batch where nothing is parseable.

### Several endpoints

```python
from mini_xspec import PredictorSet

panel = PredictorSet.from_directory("bundles", n_threads=1)
panel.predict(["CCO", "CC(=O)Oc1ccccc1C(=O)O"])
```

Featurization dominates the cost of a prediction, so models sharing a featurizer are fed
one matrix instead of recomputing it each. The same is done for applicability-domain
fingerprints. Results are identical to running the models one at a time, which is tested.

### Command line

```bash
mini-xspec info    bundles/logd
mini-xspec verify  bundles/logd
mini-xspec predict -b bundles/logd -i molecules.csv -o predictions.csv
mini-xspec predict -b bundles/logd -b bundles/herg -i molecules.csv   # several at once
mini-xspec alerts  -i molecules.csv -o alerts.csv --id-column id      # no bundle needed
```

## Structural stability alerts

A prediction is about a property; it says nothing about whether the compound
survives the assay. `mini_xspec.stability` is the BRENK triage from ADMET-XSpec,
ported so it runs beside predictions without the training repository. No bundle,
no estimator, nothing beyond RDKit and pandas, and SMILES are cleaned exactly as
they are before featurization.

```python
import pandas as pd
from mini_xspec import BrenkChecker

frame = pd.read_csv("compounds.csv")            # has `smiles` and `id`
checker = BrenkChecker(smiles_col="smiles", id_col="id")

result = checker.assess(frame)                  # same index as frame, frame untouched
checker.assess_to_csv(frame, "alerts.csv")      # + alerts.csv.meta.json
```

```
             id clean_smiles  n_alerts  score_electrophile  score_redox_thermal  score_total   tier       alerts
        ethanol          CCO         0                 0.0                  0.0          0.0  clean
acetyl_chloride     CC(=O)Cl         1                 3.0                  0.0          3.5  avoid  acid_halide
       catechol   Oc1ccccc1O         1                 0.0                  3.0          3.0  avoid     catechol
```

Each of the 105 BRENK criteria gets a `brenk_*` column, every run emits every
column, and `checker.output_columns` gives the schema before any data is read, so
batches concatenate. Hits are scored on three axes — `electrophile`, `hydrolytic`,
`redox_thermal` — weighted for assay conditions: buffer at pH 7.4 and 37 °C,
glutathione, serum hydrolases, DMSO freeze-thaw. The score is the worst hit plus
0.5 per extra hit, capped at 4; `tier` bins the total into `clean` / `watch` /
`labile` / `avoid`. Pass `config_path=` a JSON file, or YAML with the `yaml`
extra, to re-weight any alert.

**A clean result is not a stability claim.** BRENK is a lead-unsuitability and
toxicophore filter: alkyl esters, beta-lactams, sulfonyl fluorides and vinyl
sulfones all pass it untouched. A non-zero score is a reason to look closer; a
zero is not evidence a compound is fine.

Rows the cleaner rejects come back with `valid=False` and `pd.NA` in every alert,
score and summary column, so a `0` always means "examined and not matched". NA
reads back from CSV as `float64`, so restore dtypes from the sidecar:

```python
from mini_xspec.stability import read_results
frame = read_results("alerts.csv")
```

The sidecar also records the RDKit version, the catalog size, a fingerprint of its
contents and the config used — the fingerprint being the only way to notice later
that an RDKit upgrade changed the schema. The ADMET-XSpec documentation covers the
weights and their limitations in full.

## Things worth knowing

**Standardization is not optional.** Models were trained on standardized SMILES, so
`predict` applies `standardize_smiles` — the same salt stripping, neutralization and
canonicalization the training pipeline uses — before featurizing. Skipping it silently
shifts every prediction. `mini_xspec.standardize` is a copy of
`admet_xspec.utils.get_clean_smiles` and has to stay byte-identical to it; a bundle's
reference predictions are what catches it if the two ever drift apart.

One consequence to be aware of: a compound that is *entirely* a salt on RDKit's default
list — acetic acid, maleic acid, HCl — is stripped to nothing and gets no prediction.
This matches training, where such rows were dropped.

**Random forests are not bit-reproducible across thread counts.** scikit-learn sums
per-tree probabilities across threads, and float addition is not associative, so the last
bit depends on scheduling (around 5e-17). Verification's default tolerance absorbs this.
Pass `n_threads=1` if you need exactly repeatable output.

**Threading.** `n_threads` sets the estimator's own thread budget where it has one. Inside
a request handler or a worker pool, pass `n_threads=1`.

### The continuous applicability score

`ad_similarity` is a raw mean Tanimoto. It is already bounded 0-1, but it is **not
comparable between endpoints**: its distribution depends on how diverse each training
set happens to be. A raw 0.55 is the 76th percentile of the iDILI training set and the
22nd of hERG's. The same number, meaning opposite things.

`ad_support` fixes that. It is the fraction of training molecules a query is at least as
well supported as, so it reads the same way everywhere:

```
                       raw similarity      ad_support
iDILI-MT                        0.428           0.506
hERG_IC50                       0.456           0.136
hlm                             0.289           0.025
LogD_MoleculeNet                0.478           0.383
```

That is one molecule (nicotine). The raw numbers look interchangeable; the support
scores say it is a median iDILI training molecule, far outside hlm, and marginal for
hERG.

`ad_support_decile` bins the same score into tenths of the training distribution, so
decile 1 is the least supported tenth and 10 the best. Its edges do not depend on the
batch being scored, which makes deciles comparable across endpoints and runs.

**It measures support, not accuracy.** Pooled over the eleven models in the training
repository's cache, with each model's loss scaled to its own median:

```
ad_support decile    0.0   0.2   0.4   0.6   0.8   0.9
relative loss       3.68  2.41  1.44  1.28  0.96  0.76
```

Monotone, about a 5x spread. But the per-molecule rank correlation with error is only
about -0.2 (range -0.08 to -0.52), so it is dependable across a batch and weak on any
single compound. Treat a low score as "check this one", not as an error bar. Note also
that converting to percentiles cannot improve how well the number tracks error --
Spearman is rank-based, so raw and support correlate with error identically. What the
transform buys is a number that means the same thing on every endpoint.

Bundles exported before the score existed carry no grid and report no `ad_support`
column rather than a guessed one; re-export them to get it.

**Memory.** The applicability domain carries the training set's fingerprints. Pass
`with_domain=False` if you do not need domain columns.

## Supported versions

Ranges are declared in `pyproject.toml` and start from `numpy>=1.26`,
`scikit-learn>=1.3`, `pandas>=2.0`, `rdkit>=2023.9`. A range is not a promise that the
numbers match: scikit-learn does not guarantee pickle compatibility across minor versions,
and RDKit changes featurization occasionally. `verify()` is the promise. Run it in the
environment you will actually use.

Verified in practice: bundles exported under Python 3.11 with numpy 2.3.3 /
scikit-learn 1.7.2 / pandas 2.3.3 / LightGBM 4.6.0 / RDKit 2025.03.6 reproduce exactly
under Python 3.12 with numpy 2.1.3 / scikit-learn 1.6.1 / pandas 2.2.3 / LightGBM 4.5.0 /
RDKit 2025.03.6.

## Development

```bash
pip install -e ".[all]" pytest
pytest                                   # mini-xspec's own tests, no ADMET-XSpec needed
```

The same suite runs from the ADMET-XSpec checkout, which needs no install because the
package is on the path there:

```bash
cd .. && pytest
```

mini-xspec carries its own copy of the feature pipeline, the SMILES standardization, the
prediction path and the stability alerts instead of importing ADMET-XSpec, which keeps it
light on dependencies. A change to any of them has to be made on both sides.

`mini_xspec.stability` is a copy of `admet_xspec.stability` with its cleaner rewired to
`mini_xspec.standardize`; change the two together, or the same molecule gets different
alerts on either side.

These cover mini-xspec on its own. Nothing checks it against the training pipeline
automatically, so after changing a featurizer or the standardization on either side,
export a bundle and load it: `Predictor.from_bundle` verifies the reference predictions
and fails loudly if the two have drifted apart.
