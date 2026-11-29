"""Step 6 - Load: write all tables to SQLite (olist.db) and to Parquet (for ML)."""

import sqlite3

INDEXES = {
    "fact_orders": [["order_id"], ["customer_id"], ["seller_id"], ["purchase_date"], ["customer_state"]],
    "fact_order_items": [["order_id"], ["product_id"], ["seller_id"], ["purchase_date"]],
    "fact_payments": [["order_id"]],
    "fact_reviews": [["order_id"]],
    "dim_customer": [["customer_id"]],
    "dim_seller": [["seller_id"]],
    "dim_product": [["product_id"]],
    "dim_date": [["date"]],
    "sales_weekly": [["level", "key", "week_start"]],
}


def load(tables, cfg, logger):
    db_path = cfg["paths"]["db_path"]
    parquet_dir = cfg["paths"]["processed_dir"] / "parquet"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(db_path)
    try:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False, chunksize=20_000)
            for cols in INDEXES.get(name, []):
                idx = f"idx_{name}_{'_'.join(cols)}"
                con.execute(f"CREATE INDEX IF NOT EXISTS {idx} ON {name} ({', '.join(cols)})")
            df.to_parquet(parquet_dir / f"{name}.parquet", index=False)
            logger.info(f"load     | {name:<20} | {len(df):>9,} rows -> olist.db + parquet")
        con.commit()
        # Replacing tables leaves empty pages behind. VACUUM shrinks the file after re-runs.
        con.execute("VACUUM")
    finally:
        con.close()

    size_mb = db_path.stat().st_size / 1e6
    logger.info(f"load     | database saved: {db_path} ({size_mb:.1f} MB)")
