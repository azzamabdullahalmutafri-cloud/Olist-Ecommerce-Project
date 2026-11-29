"""Step 3 - Clean: fix types, keys, text and missing values. Returns a new dict of tables."""

import pandas as pd

from pipeline.validate import ORDER_DATE_COLUMNS

DIMENSION_COLUMNS = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]


def normalize_text(s):
    """Lowercase, remove accents and extra spaces: 'São  Paulo ' -> 'sao paulo'."""
    return (
        s.astype("string")
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def normalize_zip(s):
    """Zip prefixes as 5-character strings with leading zeros."""
    return s.astype("string").str.strip().str.zfill(5)


def clean_orders(df, logger):
    df = df.drop_duplicates(subset=["order_id"]).copy()
    df["order_status"] = df["order_status"].str.strip().str.lower()
    for col in ORDER_DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def clean_order_items(df, logger):
    df = df.drop_duplicates(subset=["order_id", "order_item_id"]).copy()
    df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"], errors="coerce")
    return df


def clean_customers(df, logger):
    df = df.drop_duplicates(subset=["customer_id"]).copy()
    df["customer_zip_code_prefix"] = normalize_zip(df["customer_zip_code_prefix"])
    df["customer_city"] = normalize_text(df["customer_city"])
    df["customer_state"] = df["customer_state"].str.strip().str.upper()
    return df


def clean_sellers(df, logger):
    df = df.drop_duplicates(subset=["seller_id"]).copy()
    df["seller_zip_code_prefix"] = normalize_zip(df["seller_zip_code_prefix"])
    df["seller_city"] = normalize_text(df["seller_city"])
    df["seller_state"] = df["seller_state"].str.strip().str.upper()
    return df


def clean_geolocation(df, bounds, logger):
    """Drop points outside Brazil, then average to ONE row per zip prefix.

    Without this step, joining geolocation to customers/sellers multiplies the rows.
    """
    df = df.copy()
    df["geolocation_zip_code_prefix"] = normalize_zip(df["geolocation_zip_code_prefix"])
    inside = (
        df["geolocation_lat"].between(bounds["lat_min"], bounds["lat_max"])
        & df["geolocation_lng"].between(bounds["lng_min"], bounds["lng_max"])
    )
    logger.info(f"clean    | geolocation: dropped {(~inside).sum():,} points outside Brazil")

    geo = (
        df[inside]
        .groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(lat=("geolocation_lat", "mean"), lng=("geolocation_lng", "mean"))
        .rename(columns={"geolocation_zip_code_prefix": "zip_code_prefix"})
    )
    logger.info(f"clean    | geolocation: {len(df):,} points -> {len(geo):,} zip prefixes")
    return geo


def clean_products(df, translation, cfg, logger):
    df = df.drop_duplicates(subset=["product_id"]).copy()

    # The original file misspells "length" as "lenght".
    df = df.rename(columns={
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length",
    })

    # Translate categories to English.
    mapping = dict(zip(translation["product_category_name"], translation["product_category_name_english"]))
    mapping.update(cfg["clean"]["extra_translations"] or {})
    untranslated = set(df["product_category_name"].dropna()) - set(mapping)
    if untranslated:
        logger.warning(f"clean    | products: no English name for {sorted(untranslated)}, keeping Portuguese")

    df["product_category"] = df["product_category_name"].map(mapping).fillna(df["product_category_name"])
    n_missing = df["product_category"].isna().sum()
    df["product_category"] = df["product_category"].fillna(cfg["clean"]["missing_category_label"])
    logger.info(f"clean    | products: {n_missing:,} products without category -> "
                f"'{cfg['clean']['missing_category_label']}'")

    # Weight / dimensions: zero or negative is treated as missing, then imputed with the
    # category median (fallback: overall median).
    for col in DIMENSION_COLUMNS:
        df.loc[df[col] <= 0, col] = pd.NA
    df["dims_imputed"] = df[DIMENSION_COLUMNS].isna().any(axis=1)
    for col in DIMENSION_COLUMNS:
        category_median = df.groupby("product_category")[col].transform("median")
        df[col] = df[col].fillna(category_median).fillna(df[col].median())
    logger.info(f"clean    | products: imputed weight/dimensions for {df['dims_imputed'].sum():,} products")

    df["product_volume_cm3"] = df["product_length_cm"] * df["product_height_cm"] * df["product_width_cm"]
    return df


def clean_payments(df, logger):
    df = df.drop_duplicates(subset=["order_id", "payment_sequential"]).copy()
    df["payment_type"] = df["payment_type"].str.strip().str.lower()
    n_fixed = (df["payment_installments"] < 1).sum()
    df.loc[df["payment_installments"] < 1, "payment_installments"] = 1
    logger.info(f"clean    | payments: set installments to 1 for {n_fixed:,} rows with 0")
    return df


def clean_reviews(df, logger):
    """Keep the most recent review for each order."""
    df = df.copy()
    df["review_creation_date"] = pd.to_datetime(df["review_creation_date"], errors="coerce")
    df["review_answer_timestamp"] = pd.to_datetime(df["review_answer_timestamp"], errors="coerce")
    before = len(df)
    df = (
        df.sort_values(["order_id", "review_answer_timestamp"])
        .drop_duplicates(subset=["order_id"], keep="last")
    )
    logger.info(f"clean    | reviews: kept latest review per order, {before:,} -> {len(df):,} rows")
    return df


def clean(tables, cfg, logger):
    out = {
        "orders": clean_orders(tables["orders"], logger),
        "order_items": clean_order_items(tables["order_items"], logger),
        "customers": clean_customers(tables["customers"], logger),
        "sellers": clean_sellers(tables["sellers"], logger),
        "geolocation": clean_geolocation(tables["geolocation"], cfg["clean"]["brazil_bounds"], logger),
        "products": clean_products(tables["products"], tables["category_translation"], cfg, logger),
        "payments": clean_payments(tables["payments"], logger),
        "reviews": clean_reviews(tables["reviews"], logger),
    }
    for name, df in out.items():
        before = len(tables[name])
        logger.info(f"clean    | {name:<20} | {before:>9,} -> {len(df):>9,} rows")
    return out
