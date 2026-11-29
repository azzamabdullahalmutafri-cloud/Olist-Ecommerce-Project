"""Step 4 - Transform: build the star schema, engineered features and target tables.

Tables produced:
    dim_customer, dim_seller, dim_product, dim_date
    fact_order_items   one row per item (used for sales by category)
    fact_orders        one row per order, with features and the delay targets
    sales_weekly       one row per (week, level, key) - target for the sales forecast
"""

import pandas as pd

from pipeline.utils import haversine_km


# ---------------------------------------------------------------- dimensions

def build_dim_customer(customers, geo):
    g = geo.rename(columns={"zip_code_prefix": "customer_zip_code_prefix",
                            "lat": "customer_lat", "lng": "customer_lng"})
    return customers.merge(g, on="customer_zip_code_prefix", how="left", validate="many_to_one")


def build_dim_seller(sellers, geo):
    g = geo.rename(columns={"zip_code_prefix": "seller_zip_code_prefix",
                            "lat": "seller_lat", "lng": "seller_lng"})
    return sellers.merge(g, on="seller_zip_code_prefix", how="left", validate="many_to_one")


def build_dim_product(products):
    cols = [
        "product_id", "product_category", "product_category_name",
        "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
        "product_volume_cm3", "product_photos_qty", "product_name_length",
        "product_description_length", "dims_imputed",
    ]
    return products[cols].rename(columns={"product_category_name": "product_category_pt"})


def black_friday(year):
    """Black Friday = the day after the 4th Thursday of November."""
    nov_first = pd.Timestamp(year=year, month=11, day=1)
    first_thursday = nov_first + pd.Timedelta(days=(3 - nov_first.day_of_week) % 7)
    return first_thursday + pd.Timedelta(days=22)


def build_dim_date(start, end, week_rule, logger):
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    d = pd.DataFrame({"date": dates})
    d["year"] = d["date"].dt.year
    d["quarter"] = d["date"].dt.quarter
    d["month"] = d["date"].dt.month
    d["month_name"] = d["date"].dt.month_name()
    d["day"] = d["date"].dt.day
    d["day_of_week"] = d["date"].dt.day_of_week          # 0 = Monday
    d["day_name"] = d["date"].dt.day_name()
    d["is_weekend"] = d["day_of_week"] >= 5
    d["week_start"] = d["date"].dt.to_period(week_rule).dt.start_time
    d["year_month"] = d["date"].dt.strftime("%Y-%m")

    try:
        import holidays
        br = holidays.country_holidays("BR", years=range(d["year"].min(), d["year"].max() + 1), language="en_US")
        d["holiday_name"] = d["date"].dt.date.map(br.get)
    except ImportError:
        logger.warning("transform | 'holidays' package not installed, holiday flags will be empty")
        d["holiday_name"] = None
    d["is_holiday"] = d["holiday_name"].notna()

    bf_days = [black_friday(y) for y in d["year"].unique()]
    d["is_black_friday"] = d["date"].isin(bf_days)
    return d


# ---------------------------------------------------------------- facts

def build_fact_order_items(order_items, orders, dim_product, dim_customer, dim_seller):
    f = (
        order_items
        .merge(dim_product[["product_id", "product_category", "product_weight_g", "product_volume_cm3"]],
               on="product_id", how="left", validate="many_to_one")
        .merge(orders[["order_id", "customer_id", "order_status", "order_purchase_timestamp"]],
               on="order_id", how="left", validate="many_to_one")
        .merge(dim_customer[["customer_id", "customer_state"]],
               on="customer_id", how="left", validate="many_to_one")
        .merge(dim_seller[["seller_id", "seller_state"]],
               on="seller_id", how="left", validate="many_to_one")
    )
    f["item_revenue"] = f["price"] + f["freight_value"]
    f["purchase_date"] = f["order_purchase_timestamp"].dt.normalize()
    return f


def build_fact_orders(orders, fact_items, payments, reviews, dim_customer, dim_seller, excluded_statuses):
    # Item-level aggregates per order.
    items_agg = fact_items.groupby("order_id").agg(
        n_items=("order_item_id", "size"),
        n_products=("product_id", "nunique"),
        n_sellers=("seller_id", "nunique"),
        items_price=("price", "sum"),
        freight_value=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        total_volume_cm3=("product_volume_cm3", "sum"),
    ).reset_index()

    # Main item = most expensive item. Its seller and category represent the order.
    main_item = (
        fact_items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates(subset=["order_id"])
        [["order_id", "product_id", "seller_id", "product_category"]]
        .rename(columns={"product_id": "main_product_id"})
    )

    # Payments: total value, max installments, and the type that paid the most.
    pay_agg = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
        n_payments=("payment_sequential", "size"),
    ).reset_index()
    main_payment = (
        payments.groupby(["order_id", "payment_type"], as_index=False)["payment_value"].sum()
        .sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates(subset=["order_id"])
        [["order_id", "payment_type"]]
    )

    f = (
        orders
        .merge(items_agg, on="order_id", how="left", validate="one_to_one")
        .merge(main_item, on="order_id", how="left", validate="one_to_one")
        .merge(pay_agg, on="order_id", how="left", validate="one_to_one")
        .merge(main_payment, on="order_id", how="left", validate="one_to_one")
        .merge(reviews[["order_id", "review_score"]], on="order_id", how="left", validate="one_to_one")
        .merge(dim_customer[["customer_id", "customer_unique_id", "customer_state", "customer_city",
                             "customer_lat", "customer_lng"]],
               on="customer_id", how="left", validate="many_to_one")
        .merge(dim_seller[["seller_id", "seller_state", "seller_city", "seller_lat", "seller_lng"]],
               on="seller_id", how="left", validate="many_to_one")
    )

    f["n_items"] = f["n_items"].fillna(0).astype(int)
    f["order_value"] = f["items_price"] + f["freight_value"]

    # Features known at purchase time.
    f["distance_km"] = haversine_km(f["customer_lat"], f["customer_lng"], f["seller_lat"], f["seller_lng"]).round(1)
    f["same_state"] = (f["customer_state"] == f["seller_state"]).where(f["seller_state"].notna())
    f["purchase_date"] = f["order_purchase_timestamp"].dt.normalize()
    f["purchase_year"] = f["order_purchase_timestamp"].dt.year
    f["purchase_month"] = f["order_purchase_timestamp"].dt.month
    f["purchase_dow"] = f["order_purchase_timestamp"].dt.day_of_week
    f["purchase_hour"] = f["order_purchase_timestamp"].dt.hour

    # Targets. Compare DATES only: the estimated date is stored at 00:00:00, so comparing
    # timestamps would mark an order that arrived on the promised day as late.
    purchase = f["order_purchase_timestamp"].dt.normalize()
    estimated = f["order_estimated_delivery_date"].dt.normalize()
    delivered = f["order_delivered_customer_date"].dt.normalize()

    f["promised_days"] = (estimated - purchase).dt.days.astype("Int64")
    f["delivery_days"] = (delivered - purchase).dt.days.astype("Int64")
    f["delay_days"] = (delivered - estimated).dt.days.astype("Int64")
    f["approval_hours"] = ((f["order_approved_at"] - f["order_purchase_timestamp"]).dt.total_seconds() / 3600).round(2)

    f["is_delivered"] = (f["order_status"] == "delivered") & f["order_delivered_customer_date"].notna()
    f["is_late"] = (f["delay_days"] > 0).astype("Int8").where(f["is_delivered"])

    # Rows usable for training the delay model.
    f["in_delay_training"] = (
        f["is_delivered"]
        & ~f["order_status"].isin(excluded_statuses)
        & (f["n_items"] > 0)
        & (f["delivery_days"] >= 0).fillna(False)
        & f["promised_days"].notna()
    )
    return f


def build_sales_weekly(fact_items, dim_date, cfg):
    """Weekly revenue and orders at three levels: total, state and category.

    Small states / categories are merged into "Other". Weeks with no sales are kept as zero.
    """
    s_cfg = cfg["sales"]
    s = fact_items[~fact_items["order_status"].isin(cfg["targets"]["excluded_statuses"])].copy()
    s["week_start"] = s["order_purchase_timestamp"].dt.to_period(s_cfg["week_rule"]).dt.start_time
    all_weeks = pd.date_range(s["week_start"].min(), s["week_start"].max(), freq="7D")

    frames = []
    for level, col in [("total", None), ("state", "customer_state"), ("category", "product_category")]:
        if col is None:
            s["key"] = "ALL"
        else:
            values = s[col].fillna("Unknown")
            orders_per_key = s.groupby(values)["order_id"].nunique()
            keep = orders_per_key[orders_per_key >= s_cfg["min_orders_per_key"]].index
            s["key"] = values.where(values.isin(keep), "Other")

        g = s.groupby(["week_start", "key"]).agg(
            revenue=("item_revenue", "sum"),
            n_orders=("order_id", "nunique"),
            n_items=("order_item_id", "size"),
        )
        full_index = pd.MultiIndex.from_product([all_weeks, g.index.get_level_values("key").unique()],
                                                names=["week_start", "key"])
        g = g.reindex(full_index, fill_value=0).reset_index()
        g.insert(1, "level", level)
        frames.append(g)

    sw = pd.concat(frames, ignore_index=True)
    sw["revenue"] = sw["revenue"].round(2)
    sw["avg_order_value"] = (sw["revenue"] / sw["n_orders"].where(sw["n_orders"] > 0)).fillna(0).round(2)
    sw["week_end"] = sw["week_start"] + pd.Timedelta(days=6)

    week_flags = dim_date.groupby("week_start").agg(
        n_holidays=("is_holiday", "sum"),
        is_black_friday_week=("is_black_friday", "any"),
    ).reset_index()
    sw = sw.merge(week_flags, on="week_start", how="left", validate="many_to_one")

    sw["use_for_training"] = sw["week_start"].between(pd.Timestamp(s_cfg["train_start"]),
                                                      pd.Timestamp(s_cfg["train_end"]))
    return sw.sort_values(["level", "key", "week_start"]).reset_index(drop=True)


# ---------------------------------------------------------------- main step

def transform(cleaned, cfg, logger):
    orders = cleaned["orders"]
    excluded = cfg["targets"]["excluded_statuses"]

    dim_customer = build_dim_customer(cleaned["customers"], cleaned["geolocation"])
    dim_seller = build_dim_seller(cleaned["sellers"], cleaned["geolocation"])
    dim_product = build_dim_product(cleaned["products"])

    date_start = orders["order_purchase_timestamp"].min()
    date_end = orders[["order_purchase_timestamp", "order_estimated_delivery_date",
                       "order_delivered_customer_date"]].max().max()
    dim_date = build_dim_date(date_start, date_end, cfg["sales"]["week_rule"], logger)

    fact_items = build_fact_order_items(cleaned["order_items"], orders, dim_product, dim_customer, dim_seller)
    fact_orders = build_fact_orders(orders, fact_items, cleaned["payments"], cleaned["reviews"],
                                    dim_customer, dim_seller, excluded)
    sales_weekly = build_sales_weekly(fact_items, dim_date, cfg)

    # Guard against row explosion from bad joins.
    assert len(fact_orders) == len(orders), "fact_orders row count changed - check the joins"
    assert fact_orders["order_id"].is_unique, "fact_orders has duplicate order_id"
    assert len(fact_items) == len(cleaned["order_items"]), "fact_order_items row count changed"

    n_geo_missing = fact_orders["distance_km"].isna().sum()
    train = fact_orders[fact_orders["in_delay_training"]]
    logger.info(f"transform | distance_km missing for {n_geo_missing:,} orders (zip not in geolocation)")
    logger.info(f"transform | delay training rows: {len(train):,} | late rate: {train['is_late'].mean():.1%} | "
                f"mean delay_days: {train['delay_days'].mean():.2f}")
    logger.info(f"transform | sales_weekly: {sales_weekly['week_start'].nunique()} weeks, "
                f"{sales_weekly.groupby('level')['key'].nunique().to_dict()} keys per level")

    tables = {
        "dim_customer": dim_customer,
        "dim_seller": dim_seller,
        "dim_product": dim_product,
        "dim_date": dim_date,
        "fact_order_items": fact_items,
        "fact_orders": fact_orders,
        "sales_weekly": sales_weekly,
        "fact_payments": cleaned["payments"],
        "fact_reviews": cleaned["reviews"],
    }
    for name, df in tables.items():
        logger.info(f"transform | {name:<20} | {len(df):>9,} rows | {df.shape[1]:>2} cols")
    return tables
