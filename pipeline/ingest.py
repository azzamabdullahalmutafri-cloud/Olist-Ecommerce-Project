"""Step 1 - Ingest: read the raw Kaggle CSV files from data/raw without changing them."""

import pandas as pd

# Columns that must be read as text. Zip codes have leading zeros (e.g. "01310")
# that would be lost if pandas read them as numbers.
STRING_COLUMNS = {
    "customers": {"customer_zip_code_prefix": str},
    "sellers": {"seller_zip_code_prefix": str},
    "geolocation": {"geolocation_zip_code_prefix": str},
}


def download_from_kaggle(dataset, raw_dir, logger):
    """Download and unzip the dataset with the Kaggle API (needs ~/.kaggle/kaggle.json)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise ImportError("The 'kaggle' package is not installed. Run: pip install kaggle") from exc

    logger.info(f"ingest | downloading {dataset} from Kaggle into {raw_dir}")
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=str(raw_dir), unzip=True)


def ingest(cfg, logger):
    """Return a dict {table_name: DataFrame} with the raw data."""
    raw_dir = cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    missing = [f for f in cfg["raw_files"].values() if not (raw_dir / f).exists()]
    if missing:
        if cfg["ingest"]["download_if_missing"]:
            download_from_kaggle(cfg["ingest"]["kaggle_dataset"], raw_dir, logger)
        else:
            raise FileNotFoundError(
                f"Missing raw files in {raw_dir}: {missing}\n"
                "Download the dataset from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
                "and extract the CSV files into data/raw, or run: python run_pipeline.py --download"
            )

    tables = {}
    for name, filename in cfg["raw_files"].items():
        # utf-8-sig removes the BOM that some of the Olist files start with.
        df = pd.read_csv(raw_dir / filename, dtype=STRING_COLUMNS.get(name), encoding="utf-8-sig")
        logger.info(f"ingest   | {name:<20} | {len(df):>9,} rows | {df.shape[1]:>2} cols")
        tables[name] = df
    return tables
