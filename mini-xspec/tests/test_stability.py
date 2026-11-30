"""Structural stability alerts, as mini-xspec ships them.

These check the port rather than the chemistry: that the catalog schema is fixed
and complete, that unparseable rows are NA rather than zero, that the CSV round
trips through its sidecar, and that the checker standardizes with mini-xspec's
own cleaner instead of needing ADMET-XSpec installed.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from mini_xspec import BrenkChecker
from mini_xspec.stability import build_schema, read_results, slugify
from mini_xspec.stability.config import AXES
from mini_xspec.standardize import standardize_smiles

FRAME = pd.DataFrame(
    {
        "id": ["ethanol", "acetyl_chloride", "catechol", "junk", "missing"],
        "smiles": ["CCO", "CC(=O)Cl", "Oc1ccccc1O", "not_a_molecule", None],
    }
)


@pytest.fixture(scope="module")
def result() -> pd.DataFrame:
    return BrenkChecker(smiles_col="smiles", id_col="id").assess(FRAME)


def test_slugify_keeps_comparison_words():
    assert slugify(">_2_ester_groups") == "gt_2_ester_groups"
    assert slugify("cyanate_/aminonitrile_/thiocyanate") == (
        "cyanate_aminonitrile_thiocyanate"
    )


def test_schema_is_fixed_and_collision_free():
    schema = build_schema()
    assert len(schema.columns) == len(set(schema.columns)) == len(schema.descriptions)
    assert list(schema.columns) == sorted(schema.columns)
    assert all(c.startswith("brenk_") for c in schema.columns)
    assert len(schema.fingerprint) == 16


def test_every_catalog_column_is_emitted(result):
    checker = BrenkChecker(smiles_col="smiles", id_col="id")
    assert list(result.columns) == checker.output_columns
    assert len(result) == len(FRAME)
    assert result.index.equals(FRAME.index)


def test_known_alerts_fire(result):
    rows = result.set_index("id")
    assert rows.loc["acetyl_chloride", "alerts"] == "acid_halide"
    assert rows.loc["acetyl_chloride", "brenk_acid_halide"] == 1
    assert rows.loc["catechol", "alerts"] == "catechol"
    assert rows.loc["ethanol", "n_alerts"] == 0
    assert rows.loc["ethanol", "tier"] == "clean"


def test_axes_separate_electrophile_from_redox(result):
    rows = result.set_index("id")
    assert rows.loc["acetyl_chloride", "score_electrophile"] > 0
    assert rows.loc["acetyl_chloride", "score_redox_thermal"] == 0
    assert rows.loc["catechol", "score_redox_thermal"] > 0
    assert rows.loc["catechol", "score_electrophile"] == 0
    for axis in AXES:
        assert f"score_{axis}" in result.columns


def test_unparseable_rows_are_na_not_zero(result):
    rows = result.set_index("id")
    for bad in ("junk", "missing"):
        assert rows.loc[bad, "valid"] is False or not rows.loc[bad, "valid"]
        assert pd.isna(rows.loc[bad, "clean_smiles"])
        assert pd.isna(rows.loc[bad, "n_alerts"])
        assert pd.isna(rows.loc[bad, "score_total"])
        assert pd.isna(rows.loc[bad, "brenk_acid_halide"])


def test_cleaning_matches_mini_xspec_standardization():
    frame = pd.DataFrame({"smiles": ["CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"]})
    result = BrenkChecker(smiles_col="smiles").assess(frame)
    assert result.loc[0, "clean_smiles"] == standardize_smiles(frame.loc[0, "smiles"])


def test_csv_round_trip_restores_dtypes(tmp_path):
    checker = BrenkChecker(smiles_col="smiles", id_col="id")
    path = checker.assess_to_csv(FRAME, tmp_path / "alerts.csv")
    meta = json.loads((tmp_path / "alerts.csv.meta.json").read_text())

    assert meta["catalog"] == "BRENK"
    assert meta["catalog_n_entries"] == len(checker.schema)
    assert meta["rows"] == {"total": 5, "valid": 3, "invalid": 2}

    back = read_results(path)
    assert str(back["brenk_acid_halide"].dtype) == "Int8"
    assert pd.isna(back.set_index("id").loc["junk", "brenk_acid_halide"])


def test_assess_refuses_to_overwrite_input_columns():
    frame = FRAME.assign(tier="mine")
    with pytest.raises(ValueError, match="already contains columns"):
        BrenkChecker(smiles_col="smiles").assess(frame)


def test_empty_frame_keeps_the_schema():
    result = BrenkChecker(smiles_col="smiles").assess(
        pd.DataFrame({"smiles": pd.Series([], dtype=object)})
    )
    assert len(result) == 0
    assert "brenk_acid_halide" in result.columns


def test_cli_writes_alerts(tmp_path, capsys):
    from mini_xspec.cli import main

    source = tmp_path / "in.csv"
    FRAME.to_csv(source, index=False)
    out = tmp_path / "out.csv"
    assert main(["alerts", "-i", str(source), "--id-column", "id", "-o", str(out)]) == 0

    written = read_results(out)
    assert len(written) == len(FRAME)
    assert written.set_index("id").loc["acetyl_chloride", "tier"] == "avoid"
    assert "avoid" in capsys.readouterr().err
