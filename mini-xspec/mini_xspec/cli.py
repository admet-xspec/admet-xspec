"""Command line entry point: `mini-xspec {info,verify,predict,alerts}`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .bundle import read_manifest
from .predictor import Predictor, PredictorSet, VerificationError


def _read_smiles(path: Path, column: Optional[str]) -> List[str]:
    """Read SMILES from a CSV column, or from a plain one-per-line text file."""
    if path.suffix.lower() in {".csv", ".tsv"}:
        frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
        if column is None:
            for candidate in ("smiles", "SMILES", "Smiles", "molecule"):
                if candidate in frame.columns:
                    column = candidate
                    break
        if column is None or column not in frame.columns:
            raise SystemExit(
                f"No SMILES column in `{path}`. Columns: {list(frame.columns)}. "
                "Name one with --smiles-column."
            )
        return frame[column].astype(str).tolist()
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _cmd_info(args: argparse.Namespace) -> int:
    manifest = read_manifest(Path(args.bundle))
    print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    # Verifying on load would raise before the guarded call below, so a failing
    # bundle would print a traceback instead of the message, and `--rtol`/`--atol`
    # would never reach the comparison this subcommand exists to make.
    predictor = Predictor.from_bundle(args.bundle, verify=False)
    try:
        report = predictor.verify(rtol=args.rtol, atol=args.atol)
    except VerificationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"{predictor.name}: {len(report)} reference molecules reproduced.")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    smiles = _read_smiles(Path(args.input), args.smiles_column)
    bundles = [Path(b) for b in args.bundle]
    if len(bundles) == 1:
        predictor = Predictor.from_bundle(
            bundles[0], n_threads=args.threads, verify=args.verify
        )
        result = predictor.predict(smiles, source=args.source)
    else:
        predictors = PredictorSet.from_bundles(bundles, n_threads=args.threads)
        if args.verify:
            predictors.verify()
        result = predictors.predict(smiles)

    if args.output:
        result.to_csv(args.output, index=False)
        print(f"Wrote {len(result)} rows to `{args.output}`.")
    else:
        result.to_csv(sys.stdout, index=False)
    return 0


def _read_frame(path: Path, smiles_column: Optional[str]) -> "pd.DataFrame":
    """Read a table of molecules, or a plain one-per-line file, into a frame."""
    if path.suffix.lower() in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    column = smiles_column or "smiles"
    return pd.DataFrame({column: _read_smiles(path, smiles_column)})


def _resolve_smiles_column(frame: "pd.DataFrame", requested: Optional[str]) -> str:
    """Return the SMILES column, guessing only when none was named."""
    if requested is not None:
        if requested not in frame.columns:
            raise SystemExit(
                f"No column `{requested}`. Columns: {list(frame.columns)}."
            )
        return requested
    for candidate in ("smiles", "SMILES", "Smiles", "molecule"):
        if candidate in frame.columns:
            return candidate
    raise SystemExit(
        f"No SMILES column found. Columns: {list(frame.columns)}. "
        "Name one with --smiles-column."
    )


def _cmd_alerts(args: argparse.Namespace) -> int:
    from .stability import BrenkChecker

    path = Path(args.input)
    frame = _read_frame(path, args.smiles_column)
    smiles_column = _resolve_smiles_column(frame, args.smiles_column)
    checker = BrenkChecker(
        smiles_col=smiles_column,
        id_col=args.id_column,
        remove_salt=not args.no_salt_removal,
        config_path=args.config,
        n_jobs=args.jobs,
        quiet_rdkit=True,
    )
    result = checker.assess(frame)

    if args.output:
        # From the result in hand; `assess_to_csv` would assess again.
        from .stability.io import write_metadata

        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(out, index=False)
        if not args.no_metadata:
            write_metadata(checker, result, out)
        print(f"Wrote {len(result)} rows to `{out}`.")
    else:
        result.to_csv(sys.stdout, index=False)

    counts = result["tier"].value_counts().to_dict()
    invalid = int((~result["valid"].fillna(False)).sum())
    summary = "  ".join(
        f"{tier}: {counts[tier]}"
        for tier in ("clean", "watch", "labile", "avoid")
        if tier in counts
    )
    print(f"{summary}  ({invalid} unparseable)", file=sys.stderr)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mini-xspec", description="Run ADMET-XSpec model bundles."
    )
    parser.add_argument(
        "--log-level", default="WARNING", help="DEBUG, INFO, WARNING, ERROR"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="print a bundle's manifest")
    info.add_argument("bundle")
    info.set_defaults(func=_cmd_info)

    verify = sub.add_parser(
        "verify", help="check a bundle reproduces its reference predictions"
    )
    verify.add_argument("bundle")
    verify.add_argument("--rtol", type=float, default=1e-5)
    verify.add_argument("--atol", type=float, default=1e-6)
    verify.set_defaults(func=_cmd_verify)

    predict = sub.add_parser("predict", help="predict for a file of SMILES")
    predict.add_argument("--bundle", "-b", action="append", required=True)
    predict.add_argument("--input", "-i", required=True)
    predict.add_argument("--output", "-o")
    predict.add_argument("--smiles-column")
    predict.add_argument("--source", help="source label for an attributed model")
    predict.add_argument("--threads", type=int)
    predict.add_argument(
        "--verify", action="store_true", help="verify the bundle(s) before predicting"
    )
    predict.set_defaults(func=_cmd_predict)

    alerts = sub.add_parser(
        "alerts",
        help="flag structural stability alerts (BRENK) for a file of SMILES",
        description=(
            "Match molecules against RDKit's BRENK catalog and score them on "
            "three stability axes. Triage only: a clean result is not a "
            "stability claim."
        ),
    )
    alerts.add_argument("--input", "-i", required=True)
    alerts.add_argument("--output", "-o")
    alerts.add_argument("--smiles-column")
    alerts.add_argument("--id-column", help="identifier column to copy through")
    alerts.add_argument("--config", help="YAML/JSON severity overrides")
    alerts.add_argument("--jobs", type=int, default=1, help="worker processes")
    alerts.add_argument("--no-salt-removal", action="store_true")
    alerts.add_argument(
        "--no-metadata", action="store_true", help="skip the .meta.json sidecar"
    )
    alerts.set_defaults(func=_cmd_alerts)

    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
