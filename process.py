"""Run the training/processing pipeline from a gin configuration."""

from admet_xspec.processing_pipeline import ProcessingPipeline
import logging
import time
import tempfile
import argparse
import gin
import pathlib

import warnings

warnings.filterwarnings("ignore", category=UserWarning)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        "-c",
        type=str,
        help="Path to the config file",
        default="configs/examples/train_lgbm.gin",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        help="Can be one of: DEBUG, INFO, WARNING, ERROR, CRITICAL",
        default="INFO",
    )

    args = parser.parse_args()

    temp_log = tempfile.NamedTemporaryFile(delete=False)
    logging.basicConfig(
        level=args.log_level,
        format="%(message)s",
        handlers=[
            logging.FileHandler(temp_log.name),
            logging.StreamHandler(),
        ],
    )

    time_start = time.time()

    if not pathlib.Path(args.cfg).exists():
        raise FileNotFoundError(f"Config file {args.cfg} not found.")
    gin.parse_config_file(args.cfg)

    pipeline = ProcessingPipeline(logfile=temp_log.name)
    pipeline.run()

    time_elapsed = time.time() - time_start
    logging.info(
        f"ProcessingPipeline finished in {round(time_elapsed, 2)} seconds."
        if time_elapsed < 60
        else f"ProcessingPipeline finished in {round(time_elapsed / 60, 2)} minutes."
    )
