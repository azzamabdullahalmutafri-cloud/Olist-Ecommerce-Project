"""Step 2 - Validate: data quality checks on the raw data, written to reports/validation_report.csv.

Every check returns rows with the same shape:
    table | check | column | n_failed | n_total | pct_failed | severity | detail

severity:
    error   -> should never happen (broken keys, negative prices, ...)
    warning -> a real data problem we must handle in Clean
    info    -> worth knowing, not necessarily a problem
    ok      -> the check passed
"""

import pandas as pd

PRIMARY_KEYS = {
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "customers": ["customer_id"],
    "sellers": ["seller_id"],
    "products": ["product_id"],
    "payments": ["order_id", "payment_sequential"],
    "reviews": ["review_id", "order_id"],
    "category_translation": ["product_category_name"],
}

# (child table, child column, parent table, parent column, severity)
FOREIGN_KEYS = [
    ("order_items", "order_id", "orders", "order_id", "error"),
    ("order_items", "product_id", "products", "product_id", "error"),
    ("order_items", "seller_id", "sellers", "seller_id", "error"),
    ("orders", "customer_id", "customers", "customer_id", "error"),
    ("payments", "order_id", "orders", "order_id", "error"),
    ("reviews", "order_id", "orders", "order_id", "error"),
    ("customers", "customer_zip_code_prefix", "geolocation", "geolocation_zip_code_prefix", "warning"),
    ("sellers", "seller_zip_code_prefix", "geolocation", "geolocation_zip_code_prefix", "warning"),
    ("products", "product_category_name", "category_translation", "product_category_name", "warning"),
]

ORDER_DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

# (earlier column, later column, severity): the later date must not be before the earlier one.
DATE_ORDER_RULES = [
    ("order_purchase_timestamp", "order_approved_at", "warning"),
    ("order_purchase_timestamp", "order_delivered_carrier_date", "warning"),
    ("order_purchase_timestamp", "order_delivered_customer_date", "error"),
    ("order_purchase_timestamp", "order_estimated_delivery_date", "error"),
    ("order_delivered_carrier_date", "order_delivered_customer_date", "warning"),
]

# (table, column, rule, severity)
VALUE_RULES = [
    ("order_items", "price", "<= 0", "error"),
    ("order_items", "freight_value", "< 0", "error"),
    ("payments", "payment_value", "< 0", "error"),
    ("payments", "payment_installments", "< 1", "warning"),
    ("products", "product_weight_g", "<= 0", "warning"),
    ("products", "product_length_cm", "<= 0", "warning"),
    ("products", "product_height_cm", "<= 0", "warning"),
    ("products", "product_width_cm", "<= 0", "warning"),
]

EXTREME_VALUE_COLUMNS = [
    ("order_items", "price"),
    ("order_items", "freight_value"),
    ("payments", "payment_value"),
    ("products", "product_weight_g"),
]


def _row(table, check, column, n_failed, n_total, severity, detail=""):
    n_failed, n_total = int(n_failed), int(n_total)
    return {
        "table": table,
        "check": check,
        "column": column,
        "n_failed": n_failed,
        "n_total": n_total,
        "pct_failed": round(100 * n_failed / n_total, 3) if n_total else 0.0,
        "severity": severity if n_failed else "ok",
        "detail": detail,
    }


def check_missing(tables):
    rows = []
    for name, df in tables.items():
        for col in df.columns:
            rows.append(_row(name, "missing_values", col, df[col].isna().sum(), len(df), "warning"))
    return rows


def check_duplicate_keys(tables):
    rows = []
    for name, keys in PRIMARY_KEYS.items():
        df = tables[name]
        n_dup = df.duplicated(subset=keys).sum()
        rows.append(_row(name, "duplicate_key", "+".join(keys), n_dup, len(df), "error"))

    # Expected duplicates: worth reporting because they cause row explosions in joins.
    geo = tables["geolocation"]
    n_dup = geo.duplicated(subset=["geolocation_zip_code_prefix"]).sum()
    rows.append(_row("geolocation", "duplicate_key", "geolocation_zip_code_prefix", n_dup, len(geo), "info",
                     "Many points per zip code. Aggregate to one row per zip before joining."))

    reviews = tables["reviews"]
    n_multi = reviews.duplicated(subset=["order_id"]).sum()
    rows.append(_row("reviews", "multiple_reviews_per_order", "order_id", n_multi, len(reviews), "info",
                     "Keep one review per order before joining."))
    return rows


def check_foreign_keys(tables):
    rows = []
    for child, child_col, parent, parent_col, severity in FOREIGN_KEYS:
        values = tables[child][child_col].dropna()
        parent_values = tables[parent][parent_col].dropna()
        if child_col.endswith("zip_code_prefix"):
            # Compare zips as 5-digit strings, so "1310" and "01310" match.
            values = values.astype(str).str.strip().str.zfill(5)
            parent_values = parent_values.astype(str).str.strip().str.zfill(5)
        parent_values = set(parent_values)
        n_orphan = (~values.isin(parent_values)).sum()
        rows.append(_row(child, "foreign_key", child_col, n_orphan, len(values), severity,
                         f"{child}.{child_col} not found in {parent}.{parent_col}"))
    return rows


def check_dates(tables):
    rows = []
    orders = tables["orders"]
    n = len(orders)
    parsed = {}

    for col in ORDER_DATE_COLUMNS:
        parsed[col] = pd.to_datetime(orders[col], errors="coerce")
        n_bad = (orders[col].notna() & parsed[col].isna()).sum()
        rows.append(_row("orders", "unparseable_date", col, n_bad, n, "error"))

    for earlier, later, severity in DATE_ORDER_RULES:
        n_bad = (parsed[later] < parsed[earlier]).sum()
        rows.append(_row("orders", "date_order", f"{later} < {earlier}", n_bad, n, severity))

    status = orders["order_status"].str.lower()
    delivered_date = parsed["order_delivered_customer_date"]
    n_bad = ((status == "delivered") & delivered_date.isna()).sum()
    rows.append(_row("orders", "status_consistency", "delivered status without delivery date", n_bad, n, "warning"))
    n_bad = ((status != "delivered") & delivered_date.notna()).sum()
    rows.append(_row("orders", "status_consistency", "delivery date but status is not delivered", n_bad, n, "info"))
    return rows


def check_values(tables, iqr_k=3.0):
    rows = []
    for table, col, rule, severity in VALUE_RULES:
        values = tables[table][col].dropna()
        op, threshold = rule.split()
        threshold = float(threshold)
        mask = values <= threshold if op == "<=" else values < threshold
        rows.append(_row(table, "invalid_value", f"{col} {rule}", mask.sum(), len(values), severity))

    scores = tables["reviews"]["review_score"].dropna()
    rows.append(_row("reviews", "invalid_value", "review_score not in 1..5",
                     (~scores.between(1, 5)).sum(), len(scores), "error"))

    for table, col in EXTREME_VALUE_COLUMNS:
        values = tables[table][col].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        upper = q3 + iqr_k * (q3 - q1)
        rows.append(_row(table, "extreme_value", col, (values > upper).sum(), len(values), "info",
                         f"value > {upper:,.2f} (Q3 + {iqr_k} x IQR), max = {values.max():,.2f}"))
    return rows


def check_coverage(tables):
    rows = []
    orders = tables["orders"]
    n = len(orders)
    no_items = ~orders["order_id"].isin(tables["order_items"]["order_id"])
    rows.append(_row("orders", "coverage", "orders without items", no_items.sum(), n, "info",
                     "Mostly canceled / unavailable orders."))
    no_payment = ~orders["order_id"].isin(tables["payments"]["order_id"])
    rows.append(_row("orders", "coverage", "orders without payment", no_payment.sum(), n, "warning"))
    no_review = ~orders["order_id"].isin(tables["reviews"]["order_id"])
    rows.append(_row("orders", "coverage", "orders without review", no_review.sum(), n, "info"))
    return rows


def validate(tables, cfg, logger):
    """Run all checks, save the report and log a summary. Returns the report DataFrame."""
    rows = (
        check_missing(tables)
        + check_duplicate_keys(tables)
        + check_foreign_keys(tables)
        + check_dates(tables)
        + check_values(tables, cfg["validate"]["iqr_k"])
        + check_coverage(tables)
    )
    report = pd.DataFrame(rows)

    reports_dir = cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "validation_report.csv"
    report.to_csv(out_path, index=False)

    counts = report["severity"].value_counts()
    logger.info("validate | " + " | ".join(f"{s}: {counts.get(s, 0)}" for s in ["ok", "info", "warning", "error"]))
    for _, r in report[report["severity"].isin(["error", "warning"])].iterrows():
        logger.warning(f"validate | {r['severity']:<7} | {r['table']}.{r['column']} | {r['check']} | "
                       f"{r['n_failed']:,} rows ({r['pct_failed']}%)")
    logger.info(f"validate | report saved to {out_path}")

    if cfg["validate"]["fail_on_error"] and counts.get("error", 0) > 0:
        raise ValueError("Validation failed: checks with severity 'error'. See validation_report.csv")
    return report
