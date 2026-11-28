"""Export trained models from the cache as mini-xspec bundles.

A bundle runs under `mini-xspec`, which has none of this repository's pinned
dependencies, so models can be used from a project with its own library
versions. See `mini-xspec/README.md`.

Examples:
    # One model, with its applicability domain
    python -m scripts.export_bundle \\
        --model-key LogD_MoleculeNet_LightGBM_reg_maplight_featurizer_2d9ee \\
        --data-key scaffold_7764c_nofilter_15c7f \\
        --name logd \\
        --domain-key tanimoto_knn_domain_1f43c \\
        --out bundles

    # Every cached model
    python -m scripts.export_bundle --all --out bundles
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import gin

from admet_xspec.data.data_interface import DataInterface
from admet_xspec.export import ExportError, export_cached_model

DEFAULT_CONFIG = "configs/data_interface/data_interface.gin"


def _discover_models(
    data_interface: DataInterface, refit: bool
) -> List[Tuple[str, str]]:
    """Return every (model_cache_key, data_cache_key) with a saved model file."""
    filename = (
        data_interface.model_refit_filename if refit else data_interface.model_filename
    )
    found = []
    for path in sorted(data_interface.models_dir.glob(f"*/*/{filename}")):
        found.append((path.parent.parent.name, path.parent.name))
    return found


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cfg",
        default=DEFAULT_CONFIG,
        help=f"gin config providing the DataInterface (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument("--model-key", help="model cache key to export")
    parser.add_argument("--data-key", help="data cache key (split) of that model")
    parser.add_argument(
        "--all", action="store_true", help="export every model found in the cache"
    )
    parser.add_argument(
        "--name",
        help="bundle directory name; defaults to `<model-key>__<data-key>`",
    )
    parser.add_argument(
        "--out", default="bundles", help="directory to write bundles to"
    )
    parser.add_argument(
        "--domain-key",
        help="applicability domain cache key to include, e.g. tanimoto_knn_domain_1f43c",
    )
    parser.add_argument(
        "--no-refit",
        action="store_true",
        help="export model.pkl (train split only) instead of model_final_refit.pkl",
    )
    parser.add_argument(
        "--compress", type=int, default=3, help="joblib compression level (0-9)"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(levelname)s: %(message)s")

    if not args.all and not (args.model_key and args.data_key):
        parser.error("pass --model-key with --data-key, or --all")
    if args.all and args.name:
        parser.error("--name cannot be combined with --all")

    if not Path(args.cfg).is_file():
        parser.error(f"config file `{args.cfg}` not found")
    gin.parse_config_file(args.cfg)
    data_interface = DataInterface()

    refit = not args.no_refit
    if args.all:
        targets = _discover_models(data_interface, refit)
        if not targets:
            print(f"No models found in `{data_interface.models_dir}`.", file=sys.stderr)
            return 1
    else:
        targets = [(args.model_key, args.data_key)]

    out_root = Path(args.out)
    exported, failed = 0, 0
    for model_key, data_key in targets:
        name = args.name or f"{model_key}__{data_key}"
        try:
            path = export_cached_model(
                data_interface=data_interface,
                model_cache_key=model_key,
                data_cache_key=data_key,
                out_dir=out_root / name,
                name=name,
                refit=refit,
                domain_cache_key=args.domain_key,
                compress=args.compress,
                overwrite=args.overwrite,
            )
            print(f"OK   {path}")
            exported += 1
        except (ExportError, FileExistsError, FileNotFoundError) as exc:
            print(f"FAIL {name}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n{exported} bundle(s) exported, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
