"""Run the full data pipeline.

Usage:
    python run_pipeline.py                 # uses config.yaml
    python run_pipeline.py --download      # download the data from Kaggle first if it is missing
    python run_pipeline.py --config other.yaml
"""

import argparse
import time

from pipeline import check_imbalance, clean, get_logger, ingest, load, load_config, transform, validate


def main():
    parser = argparse.ArgumentParser(description="Olist data pipeline")
    parser.add_argument("--config", default="config.yaml", help="path to the config file")
    parser.add_argument("--download", action="store_true", help="download raw data from Kaggle if missing")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.download:
        cfg["ingest"]["download_if_missing"] = True
    logger = get_logger(cfg["paths"]["log_file"])

    logger.info("=" * 70)
    logger.info("pipeline started")
    start = time.time()

    def step(name, func, *func_args):
        t0 = time.time()
        logger.info(f"---- {name} ----")
        result = func(*func_args)
        logger.info(f"---- {name} done in {time.time() - t0:.1f}s ----")
        return result

    raw = step("1. ingest", ingest, cfg, logger)
    step("2. validate", validate, raw, cfg, logger)
    cleaned = step("3. clean", clean, raw, cfg, logger)
    tables = step("4. transform", transform, cleaned, cfg, logger)
    tables = step("5. imbalance check", check_imbalance, tables, cfg, logger)
    step("6. load", load, tables, cfg, logger)

    logger.info(f"pipeline finished in {time.time() - start:.1f}s")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
