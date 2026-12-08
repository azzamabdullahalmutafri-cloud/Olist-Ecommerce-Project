"""Build dashboard-ready tables for Power BI from olist.db.

Power BI reads the Parquet files in powerbi/data (no database driver needed). Every table comes from
data/processed_v2/olist.db, so the dashboard, the models and the Agent share one source of truth.

Run after the pipeline and the model notebooks:
    python powerbi/prepare_powerbi_data.py
Then in Power BI: Home > Refresh.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed_v2" / "olist.db"
OUT = ROOT / "powerbi" / "data"
EXCLUDED_STATUSES = ["canceled", "unavailable"]
MIN_SELLER_ORDERS = 30
MIN_GROUP_ROWS, MIN_GROUP_LATE = 2000, 100   # rarer values are grouped as "Other" in the *_grp columns
STATE_NAMES = {   # full names so Power BI maps can place the states
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
    "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina", "SP": "São Paulo",
    "SE": "Sergipe", "TO": "Tocantins",
}


def as_date(s):
    """Date without time (Power BI 'Date' type)."""
    return pd.to_datetime(s).dt.date


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"{name:<26} {len(df):>8,} rows | {df.shape[1]:>2} cols")


def delay_bucket(d):
    bins = [-np.inf, -15, -8, -1, 0, 3, 7, 14, np.inf]
    labels = ["1 Early 15+ d", "2 Early 8-14 d", "3 Early 1-7 d", "4 On the day",
              "5 Late 1-3 d", "6 Late 4-7 d", "7 Late 8-14 d", "8 Late 15+ d"]
    return pd.cut(d, bins=bins, labels=labels).astype("string")


def main():
    con = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    read = lambda q: pd.read_sql(q, con)

    # ---------------------------------------------------------------- dates
    dates = read("SELECT date, year, quarter, month, month_name, day_of_week, day_name, is_weekend, "
                 "week_start, year_month, holiday_name, is_holiday, is_black_friday FROM dim_date")
    dates["date"], dates["week_start"] = as_date(dates["date"]), as_date(dates["week_start"])
    save(dates, "dates")

    # ---------------------------------------------------------------- orders (one row per order)
    o = read("SELECT * FROM fact_orders")
    orders = pd.DataFrame({
        "order_id": o["order_id"],
        "purchase_date": as_date(o["purchase_date"]),
        "order_status": o["order_status"],
        "customer_state": o["customer_state"],
        "customer_state_name": o["customer_state"].map(STATE_NAMES),
        "customer_city": o["customer_city"],
        "customer_lat": o["customer_lat"], "customer_lng": o["customer_lng"],
        "seller_id": o["seller_id"], "seller_state": o["seller_state"],
        "product_category": o["product_category"],
        "payment_type": o["payment_type"],
        "n_items": o["n_items"],
        "items_price": o["items_price"], "freight_value": o["freight_value"], "order_value": o["order_value"],
        "revenue_counted": (~o["order_status"].isin(EXCLUDED_STATUSES) & o["order_value"].notna()).astype(int),
        "review_score": o["review_score"],
        "promised_days": o["promised_days"], "delivery_days": o["delivery_days"], "delay_days": o["delay_days"],
        "is_late": o["is_late"],
        "delivered": o["in_delay_training"].astype(int),        # delivered with valid dates
        "distance_km": o["distance_km"],
        "same_state": o["same_state"].map({1: "Same state", 0: "Different state"}),
    })
    orders["delay_bucket"] = delay_bucket(orders["delay_days"]).where(orders["delivered"] == 1)
    orders["distance_bucket"] = pd.cut(orders["distance_km"], [0, 100, 300, 600, 1000, 2000, np.inf],
                                       labels=["1 0-100", "2 100-300", "3 300-600", "4 600-1000", "5 1000-2000",
                                               "6 2000+"], include_lowest=True).astype("string")
    # extra fields for the Sales and Delivery dashboards
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    orders["customer_unique_id"] = o["customer_unique_id"]
    orders["purchase_hour"] = o["purchase_hour"]
    orders["purchase_weekday"] = o["purchase_dow"].map(lambda d: f"{int(d) + 1} {days[int(d)]}")
    orders["approval_hours"] = o["approval_hours"]
    orders["payment_installments"] = o["payment_installments"]
    # Rare values -> "Other": fewer than 2,000 delivered orders or fewer than 100 late ones (the same rule as the
    # imbalance check of the pipeline; the v2 pipeline no longer stores these columns in fact_orders).
    trained = o[o["in_delay_training"] == 1]
    for col in ["customer_state", "seller_state", "product_category", "payment_type"]:
        stats = trained.groupby(col)["is_late"].agg(["size", "sum"])
        keep = stats[(stats["size"] >= MIN_GROUP_ROWS) & (stats["sum"] >= MIN_GROUP_LATE)].index
        orders[f"{col}_grp"] = o[col].where(o[col].isin(keep), "Other")
    orders["delivery_status"] = np.select([orders["delay_days"] < 0, orders["delay_days"] == 0],
                                          ["1 Early", "2 On time"], "3 Late")
    orders["delivery_status"] = orders["delivery_status"].where(orders["delivered"] == 1)
    orders["route"] = orders["seller_state"] + " > " + orders["customer_state"]
    risk = read("SELECT order_id, at_risk, at_risk_p90, delay_days_pred, reason_1, reason_2 FROM delay_predictions")
    risk["main_reason"] = risk["reason_1"].str.split(" = ").str[0]
    risk["second_reason"] = risk["reason_2"].str.split(" = ").str[0]
    orders = orders.merge(risk.drop(columns=["reason_1", "reason_2"]), on="order_id", how="left")
    save(orders, "orders")

    # ---------------------------------------------------------------- sellers (for "worst sellers")
    d = orders[orders["delivered"] == 1]
    sellers = (d.groupby(["seller_id", "seller_state"]).agg(
        delivered_orders=("order_id", "size"), late_rate=("is_late", "mean"),
        avg_delivery_days=("delivery_days", "mean"), avg_review=("review_score", "mean"),
        revenue=("order_value", "sum")).reset_index())
    sellers["enough_orders"] = (sellers["delivered_orders"] >= MIN_SELLER_ORDERS).astype(int)
    save(sellers.round(4), "sellers")

    # ---------------------------------------------------------------- weekly sales (actuals)
    sw = read("SELECT week_start, level, key, revenue, n_orders, avg_order_value, n_holidays, "
              "is_black_friday_week, use_for_training FROM sales_weekly")
    sw["week_start"] = as_date(sw["week_start"])
    save(sw, "sales_weekly")

    # ---------------------------------------------------------------- sales forecast chart (chosen model)
    sf = read("SELECT * FROM sales_forecast WHERE is_chosen = 1")
    sf["week_start"] = as_date(sf["week_start"])
    hist = sw[sw["use_for_training"] == 1].melt(id_vars=["week_start", "level", "key"],
                                                 value_vars=["revenue", "n_orders"], var_name="metric",
                                                 value_name="actual")
    first_bt = sf.loc[sf["split"] == "backtest", "week_start"].min()
    hist = hist[hist["week_start"] < first_bt].assign(row_type="1 history")
    fc = sf[sf["split"].isin(["backtest", "forecast"])].rename(
        columns={"p10": "forecast_p10", "p50": "forecast_p50", "p90": "forecast_p90"})
    fc["row_type"] = fc["split"].map({"backtest": "2 backtest", "forecast": "3 next week"})
    chart = pd.concat([hist, fc[["week_start", "level", "key", "metric", "actual", "forecast_p10",
                                 "forecast_p50", "forecast_p90", "row_type", "model"]]], ignore_index=True)
    chart["metric"] = chart["metric"].map({"revenue": "Revenue", "n_orders": "Orders"})
    chart["model"] = chart["model"].fillna("actual")
    save(chart.sort_values(["metric", "level", "key", "week_start"]), "sales_forecast_chart")

    # ---------------------------------------------------------------- next week forecast table
    nxt = sf[sf["split"] == "forecast"].copy()
    last_week = sw[sw["use_for_training"] == 1]["week_start"].max()
    last = sw[sw["week_start"] == last_week].melt(id_vars=["level", "key"], value_vars=["revenue", "n_orders"],
                                                  var_name="metric", value_name="last_week_actual")
    nxt = nxt.merge(last, on=["level", "key", "metric"], how="left")
    nxt["growth_vs_last_week"] = nxt["p50"] / nxt["last_week_actual"].where(nxt["last_week_actual"] > 0) - 1
    nxt["metric"] = nxt["metric"].map({"revenue": "Revenue", "n_orders": "Orders"})
    save(nxt[["week_start", "level", "key", "metric", "model", "p10", "p50", "p90", "last_week_actual",
              "growth_vs_last_week"]].round(4), "next_week_forecast")

    # ---------------------------------------------------------------- sales model comparison
    sm = read("SELECT * FROM sales_forecast_metrics")
    sm["metric"] = sm["metric"].map({"revenue": "Revenue", "n_orders": "Orders"})
    sm.columns = [c.replace(" ", "_").replace("-", "_") for c in sm.columns]
    save(sm, "sales_model_comparison")

    # ---------------------------------------------------------------- delay predictions (enriched)
    dp = read("SELECT * FROM delay_predictions")
    dp = dp.merge(o[["order_id", "customer_state", "seller_state", "seller_id", "product_category",
                     "promised_days"]], on="order_id", how="left")
    for c in ["purchase_date", "estimated_date", "eta_p50", "eta_p90"]:
        dp[c] = as_date(dp[c])
    dp["main_reason"] = dp["reason_1"].str.split(" = ").str[0]
    dp["actually_late"] = (dp["actual_delay_days"] > 0).astype("Int64").where(dp["actual_delay_days"].notna())
    dp["abs_error_days"] = (dp["delivery_days_p50"] - dp["actual_delivery_days"]).abs()
    dp["olist_abs_error_days"] = dp["actual_delay_days"].abs()
    save(dp, "delay_predictions")

    # ---------------------------------------------------------------- delay model comparison (backtest, 4 periods)
    # Simple rules, measured only on orders delivered before the first test period, so they use no test information.
    bt = dp[dp["split"] == "backtest"]
    first_test = pd.to_datetime(bt["purchase_date"]).min()
    past = o[(o["in_delay_training"] == 1) & (pd.to_datetime(o["order_delivered_customer_date"]) < first_test)]
    margin = (past["promised_days"] - past["delivery_days"]).mean()
    usual = past["delivery_days"].median()
    state_usual = past.groupby("customer_state")["delivery_days"].median()
    y = bt["actual_delivery_days"].astype(float)
    promised = bt["promised_days"].astype(float)
    rules = {
        "Olist estimate": promised,
        "Olist estimate - avg margin": promised - margin,
        "Same number for every order": pd.Series(usual, index=bt.index),
        "Median per customer state": bt["customer_state"].map(state_usual).fillna(usual).astype(float),
    }
    rows = [{"model": name, "type": "Baseline", "mae_days": (pred - y).abs().mean()} for name, pred in rules.items()]
    rows.append({"model": "LightGBM v2 – final (03b)", "type": "Our model", "mae_days": bt["abs_error_days"].mean()})
    cmp_ = pd.DataFrame(rows)
    olist = cmp_.loc[cmp_["model"] == "Olist estimate", "mae_days"].iloc[0]
    cmp_["better_than_olist"] = 1 - cmp_["mae_days"] / olist
    save(cmp_.round(4), "delay_model_comparison")

    # ---------------------------------------------------------------- alert rule by month (old vs new)
    bt = bt.assign(month=pd.to_datetime(bt["purchase_date"]).dt.strftime("%Y-%m"))
    late = bt["actual_delay_days"] > 0
    alert = bt.assign(late=late).groupby("month").apply(lambda g: pd.Series({
        "orders": len(g), "late_rate": g["late"].mean(),
        "flagged_old_rule": g["at_risk_p90"].mean(), "flagged_new_rule": g["at_risk"].mean(),
        "recall_old_rule": g.loc[g["late"], "at_risk_p90"].mean(), "recall_new_rule": g.loc[g["late"], "at_risk"].mean(),
    }), include_groups=False).reset_index()
    save(alert.round(4), "delay_alert_by_month")

    # ---------------------------------------------------------------- checks against verified numbers
    rev = orders.loc[orders["revenue_counted"] == 1, "order_value"].sum()
    rev_sw = sw.loc[sw["level"] == "total", "revenue"].sum()
    print(f"\nChecks: revenue orders {rev:,.0f} vs sales_weekly {rev_sw:,.0f} | "
          f"delay MAE {bt['abs_error_days'].mean():.2f} vs Olist {bt['olist_abs_error_days'].mean():.2f} | "
          f"on-time {1 - orders.loc[orders['delivered'] == 1, 'is_late'].mean():.1%}")
    assert abs(rev - rev_sw) < 1, "revenue mismatch"


if __name__ == "__main__":
    main()
