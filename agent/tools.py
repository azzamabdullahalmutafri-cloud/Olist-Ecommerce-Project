"""Tools the agent can call. Every tool returns a ToolResult: text for the LLM, optional table for the UI."""
import re
import sqlite3
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agent.knowledge import VectorIndex, build_docs, keyword_search, schema_text

EXCLUDED_STATUSES = ("canceled", "unavailable")
MAX_TEXT = 6000


@dataclass
class ToolResult:
    text: str
    table: pd.DataFrame | None = None
    sources: list = field(default_factory=list)
    error: bool = False


def _md(df, max_rows=30):
    if df is None or df.empty:
        return "(no rows)"
    shown = df.head(max_rows)
    text = shown.to_markdown(index=False, floatfmt=",.2f")
    if len(df) > max_rows:
        text += f"\n... {len(df) - max_rows} more rows (showing {max_rows} of {len(df)})"
    return text


class Toolbox:
    def __init__(self, cfg, llm=None):
        self.cfg = cfg
        self.llm = llm
        self.docs_index = VectorIndex.load(cfg["index_dir"], "docs")
        self.reviews_index = VectorIndex.load(cfg["index_dir"], "reviews")
        self._docs_fallback = None
        self._reviews_fallback = None

    # ------------------------------------------------------------- registry
    def specs(self):
        """Tool descriptions shown to the LLM (name -> (description, args))."""
        return {
            "get_kpis": ("Dashboard KPIs (same definitions as Power BI): revenue, orders, AOV, on-time %, late rate, "
                         "avg review, delivery/promised days, freight share, repeat rate, at-risk open orders. "
                         "Optional filters. With group_by it returns the KPIs per month, week, state, category or "
                         "seller state, which can be sorted (sort_by, order) and cut (top). Use group_by for any "
                         "ranking or comparison (top months by revenue, states with the highest late rate...).",
                         {"start_date": "YYYY-MM-DD or null", "end_date": "YYYY-MM-DD or null",
                          "state": "customer state code e.g. SP, or null", "category": "product category or null",
                          "group_by": "month | week | state | category | seller_state | null",
                          "sort_by": "KPI name e.g. revenue, orders, late rate, avg review, or null",
                          "order": "desc (highest first, default) | asc", "top": "number of groups, or null for all"}),
            "get_sales_forecast": ("Next-week (2018-08-20) revenue forecast P10/P50/P90 from the chosen model, the last 4 "
                                   "actual weeks and the model test accuracy.",
                                   {"level": "total | state | category", "key": "ALL for total, state code or category",
                                    "metric": "revenue"}),
            "get_order_delay": ("Delay prediction for one order: predicted delivery date (P50/P90), promised date, "
                                "at-risk flag with the alert margin and threshold, top 3 reasons in plain words, "
                                "actual result if delivered, and a ready-made summary with the computed numbers.",
                                {"order_id": "full or first 8+ characters"}),
            "list_at_risk_orders": ("Open (not delivered) orders flagged at risk, worst first, with reasons.",
                                    {"state": "customer state code or null", "limit": "number, default 10"}),
            "get_model_performance": ("Official accuracy of the project models computed from the data: 'delay' "
                                      "(MAE vs Olist estimate and baselines, P90 coverage, per-fold MAE, alert "
                                      "recall/precision) or 'sales' (WAPE/MASE/coverage of all 11 forecast models, "
                                      "chosen model). Use this for any model accuracy or comparison question.",
                                      {"model": "delay | sales"}),
            "search_docs": ("Semantic search in the project knowledge base: methodology, model metrics, EDA findings, "
                            "data dictionary and the Power BI dashboards (pages, visuals, DAX measures).",
                            {"query": "what to look for", "k": "number of passages, default 5"}),
            "search_reviews": ("Semantic search in ~40K written customer reviews (Portuguese) with filters. Use it for "
                               "'what do customers say/complain about'. Returns matching comments and counts.",
                               {"query": "topic, any language", "state": "customer state code or null",
                                "min_score": "1-5 or null", "max_score": "1-5 or null",
                                "delivery_status": "early | on_time | late | not_delivered | null",
                                "category": "product category or null", "k": "default 8"}),
            "get_schema": ("Tables and columns of the SQLite database (with descriptions). Call before writing SQL.",
                           {"table": "table name or null for all"}),
            "run_sql": ("Run ONE read-only SQLite SELECT query on olist.db and get the rows. Use for any question the "
                        "other tools do not cover.", {"query": "SELECT ... (SQLite syntax)"}),
        }

    def call(self, name, args):
        fn = getattr(self, name, None)
        if name not in self.specs() or fn is None:
            return ToolResult(f"Unknown tool '{name}'. Available: {', '.join(self.specs())}", error=True)
        args = {k: v for k, v in (args or {}).items() if v not in (None, "", "null", "None")}
        try:
            res = fn(**args)
        except TypeError as exc:
            return ToolResult(f"Bad arguments for {name}: {exc}", error=True)
        except Exception as exc:  # noqa: BLE001 - the model sees the error and can retry
            return ToolResult(f"{name} failed: {type(exc).__name__}: {exc}", error=True)
        if len(res.text) > MAX_TEXT:
            res.text = res.text[:MAX_TEXT] + "\n... (truncated)"
        return res

    # ------------------------------------------------------------------ SQL
    def _connect(self):
        con = sqlite3.connect(f"file:{self.cfg['db_path']}?mode=ro", uri=True)
        deadline = time.time() + self.cfg["sql_timeout_s"]
        con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20000)
        return con

    def _query(self, sql, params=()):
        con = self._connect()
        try:
            return pd.read_sql(sql, con, params=params)
        finally:
            con.close()

    def get_schema(self, table=None):
        return ToolResult(schema_text(self.cfg["db_path"], table))

    def run_sql(self, query):
        q = query.strip().rstrip(";").strip()
        if ";" in q:
            return ToolResult("Only one statement is allowed.", error=True)
        if not re.match(r"^(select|with)\b", q, re.I):
            return ToolResult("Only SELECT / WITH queries are allowed.", error=True)
        if re.search(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum)\b", q, re.I):
            return ToolResult("Write or admin statements are not allowed.", error=True)
        limit = int(self.cfg["sql_row_limit"])
        con = self._connect()
        try:
            cur = con.execute(q)
            rows = cur.fetchmany(limit + 1)
            cols = [d[0] for d in cur.description]
        except sqlite3.OperationalError as exc:
            msg = "Query timed out." if "interrupted" in str(exc) else f"SQLite error: {exc}"
            return ToolResult(msg + " Check table/column names with get_schema.", error=True)
        finally:
            con.close()
        df = pd.DataFrame(rows[:limit], columns=cols)
        note = f"\n(row limit {limit} reached; aggregate or filter to see everything)" if len(rows) > limit else ""
        return ToolResult(f"{len(df)} rows\n{_md(df)}{note}", table=df)

    # ------------------------------------------------------------------ KPIs
    GROUP_COLS = {"month": "month", "week": "week", "state": "customer_state", "customer_state": "customer_state",
                  "category": "product_category", "product_category": "product_category",
                  "seller_state": "seller_state"}
    GROUP_SHOWN = ["Revenue (GMV, R$)", "Orders", "Avg order value (R$)", "Avg review", "Delivered orders",
                   "Late rate", "Avg delivery days", "At-risk open orders"]
    PCT_KPIS = {"Freight share", "Repeat customer rate", "On-time %", "Late rate"}

    @staticmethod
    def _kpi_values(o, risk_ids):
        """All KPIs for one set of orders. Same rules as Power BI: revenue leaves out canceled and
        unavailable orders; delivery KPIs use delivered orders only (in_delay_training = 1)."""
        counted = o[~o["order_status"].isin(EXCLUDED_STATUSES) & o["order_value"].notna()]
        dl = o[o["in_delay_training"] == 1]
        per_cust = counted.groupby("customer_unique_id").size()
        rev = counted["order_value"].sum()
        return {
            "Revenue (GMV, R$)": rev,
            "Product revenue (R$)": counted["items_price"].sum(),
            "Orders": len(counted),
            "Avg order value (R$)": counted["order_value"].mean() if len(counted) else np.nan,
            "Freight share": counted["freight_value"].sum() / rev if rev else np.nan,
            "Repeat customer rate": (per_cust > 1).mean() if len(per_cust) else np.nan,
            "Avg review": o["review_score"].mean(),
            "Delivered orders": len(dl),
            "On-time %": 1 - dl["is_late"].mean() if len(dl) else np.nan,
            "Late rate": dl["is_late"].mean() if len(dl) else np.nan,
            "Avg delivery days": dl["delivery_days"].mean() if len(dl) else np.nan,
            "Avg promised days": dl["promised_days"].mean() if len(dl) else np.nan,
            "Avg delay when late (days)": dl.loc[dl["is_late"] == 1, "delay_days"].mean() if len(dl) else np.nan,
            "At-risk open orders": int(o["order_id"].isin(risk_ids).sum()),
        }

    def _fmt_kpi(self, name, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        if name in self.PCT_KPIS:
            return f"{v:.1%}"
        return f"{v:,.2f}" if isinstance(v, float) else f"{v:,}"

    def _find_kpi(self, name):
        n = str(name).lower().replace("_", " ").strip()
        alias = {"revenue": "Revenue (GMV, R$)", "gmv": "Revenue (GMV, R$)", "sales": "Revenue (GMV, R$)",
                 "orders": "Orders", "aov": "Avg order value (R$)", "review": "Avg review",
                 "late": "Late rate", "delay": "Late rate", "on time": "On-time %", "at risk": "At-risk open orders"}
        all_kpis = ["Revenue (GMV, R$)", "Product revenue (R$)", "Orders", "Avg order value (R$)", "Freight share",
                    "Repeat customer rate", "Avg review", "Delivered orders", "On-time %", "Late rate",
                    "Avg delivery days", "Avg promised days", "Avg delay when late (days)", "At-risk open orders"]
        for k in all_kpis:
            if n == k.lower():
                return k
        for a, k in alias.items():
            if a in n:
                return k
        for k in all_kpis:
            if n in k.lower():
                return k
        return None

    def get_kpis(self, start_date=None, end_date=None, state=None, category=None,
                 group_by=None, sort_by=None, order="desc", top=None):
        where, params = ["1=1"], []
        if start_date:
            where.append("purchase_date >= ?"); params.append(str(start_date)[:10])
        if end_date:
            where.append("purchase_date <= ?"); params.append(str(end_date)[:10] + " 23:59:59")
        if state:
            where.append("customer_state = ?"); params.append(str(state).upper())
        if category:
            where.append("product_category = ?"); params.append(str(category))
        o = self._query(f"""SELECT order_id, order_status, order_value, items_price, freight_value, review_score,
                                   in_delay_training, is_late, delivery_days, promised_days, delay_days,
                                   customer_unique_id, purchase_date, customer_state, seller_state, product_category
                            FROM fact_orders WHERE {' AND '.join(where)}""", params)
        if o.empty:
            return ToolResult("No orders match these filters.")
        risk_ids = self._query("SELECT order_id FROM delay_predictions WHERE split = 'open' AND at_risk = 1")["order_id"]
        scope = ", ".join(f"{n}={v}" for n, v in [("from", start_date), ("to", end_date), ("state", state),
                                                   ("category", category)] if v) or "all data (2016-09 to 2018-10)"

        if not group_by:
            k = self._kpi_values(o, risk_ids)
            df = pd.DataFrame({"KPI": list(k), "Value": [self._fmt_kpi(n, v) for n, v in k.items()]})
            return ToolResult(f"KPIs for {scope}:\n{_md(df)}", table=df)

        gkey = str(group_by).lower().strip()
        if gkey not in self.GROUP_COLS:
            return ToolResult(f"group_by must be one of: month, week, state, category, seller_state.", error=True)
        col = self.GROUP_COLS[gkey]
        if col == "month":
            o["month"] = o["purchase_date"].str[:7]
        elif col == "week":
            d = pd.to_datetime(o["purchase_date"])
            o["week"] = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
        rows = []
        for g, part in o.groupby(col, dropna=True):
            rows.append({gkey: g, **self._kpi_values(part, risk_ids)})
        raw = pd.DataFrame(rows)
        sort_col = self._find_kpi(sort_by) if sort_by else None
        if sort_by and sort_col is None:
            return ToolResult(f"Unknown KPI '{sort_by}'. Use one of: {', '.join(self.GROUP_SHOWN)}.", error=True)
        if sort_col:
            raw = raw.sort_values(sort_col, ascending=str(order).lower().startswith("asc"), na_position="last")
        else:
            raw = raw.sort_values(gkey)
        n_groups = len(raw)
        if top:
            raw = raw.head(int(top))
        shown = self.GROUP_SHOWN + ([sort_col] if sort_col and sort_col not in self.GROUP_SHOWN else [])
        df = raw[[gkey] + shown].copy()
        for c in shown:
            df[c] = [self._fmt_kpi(c, v) for v in raw[c]]
        head = f"KPIs by {gkey} for {scope}" + (f", sorted by {sort_col} ({'lowest' if str(order).lower().startswith('asc') else 'highest'} first)" if sort_col else "")
        head += f", showing {len(df)} of {n_groups} groups" if top else ""
        rules = ("Rules: revenue and orders leave out canceled and unavailable orders; late rate and delivery days "
                 "use delivered orders only. Small groups (few delivered orders) can have extreme rates.")
        return ToolResult(f"{head}:\n{_md(df, max_rows=40)}\n{rules}", table=df)

    # -------------------------------------------------------------- forecast
    def get_sales_forecast(self, level="total", key="ALL", metric="revenue"):
        level, metric = str(level).lower(), str(metric).lower()
        if metric != "revenue":
            return ToolResult("Only the revenue forecast exists (the order-count forecast was dropped). "
                              "Call again with metric='revenue'.", error=True)
        key = "ALL" if level == "total" else (str(key).upper() if level == "state" else str(key))
        f = self._query("""SELECT week_start, model, p10, p50, p90 FROM sales_forecast
                           WHERE split='forecast' AND is_chosen=1 AND level=? AND key=? AND metric=?""",
                        (level, key, metric))
        if f.empty:
            keys = self._query("SELECT DISTINCT key FROM sales_forecast WHERE level=?", (level,))["key"].tolist()
            return ToolResult(f"No forecast for level={level}, key={key}. Available keys: {', '.join(keys)}", error=True)
        col = "revenue" if metric == "revenue" else "n_orders"
        hist = self._query(f"""SELECT substr(week_start,1,10) AS week_start, {col} AS actual FROM sales_weekly
                               WHERE level=? AND key=? AND week_start < ?
                               ORDER BY week_start DESC LIMIT 4""", (level, key, f["week_start"].min())).iloc[::-1]
        acc = self._query("SELECT * FROM sales_forecast_metrics WHERE chosen=1 AND metric=?", (metric,))
        f["week_start"] = f["week_start"].str[:10]
        wape_col = {"total": "WAPE total", "state": "WAPE state", "category": "WAPE category"}[level]
        acc_txt = (f"Model test accuracy (12 weeks): {wape_col} {acc[wape_col].iloc[0]:.1%}, "
                   f"P10-P90 coverage {acc['P10-P90 coverage'].iloc[0]:.0%}") if not acc.empty else ""
        text = (f"Forecast for {level}={key}, metric={metric}:\n{_md(f)}\n\nLast 4 actual weeks:\n{_md(hist)}\n{acc_txt}\n"
                "Note: the data ends in 2018, so 'next week' is the week of 2018-08-20.")
        table = pd.concat([hist.assign(type="actual"),
                           f.rename(columns={"p50": "actual"})[["week_start", "actual"]].assign(type="forecast P50")])
        return ToolResult(text, table=table)

    # ----------------------------------------------------------------- delay
    # Plain-language text for the reason labels written by the delay notebook ("label = value (+x%)").
    # {v} is the value; "no history" values use the second text.
    REASON_TEXT = {
        "promised days": ("Olist promised {v} days", None),
        "state avg days 14d": ("deliveries to the customer's state took {v} days on average in the last 14 days",
                               "there were no deliveries to the customer's state in the last 14 days (no recent history)"),
        "state late rate 14d": ("share of late deliveries to the customer's state in the last 14 days: {v}",
                                "no deliveries to the customer's state in the last 14 days"),
        "state orders 14d": ("orders delivered to the customer's state in the last 14 days: {v}", None),
        "seller handling days": ("the seller usually takes {v} days to hand an order to the carrier",
                                 "the seller has no past orders, so its handling time is unknown"),
        "seller late shipping rate": ("share of the seller's orders handed to the carrier after the deadline: {v}",
                                      "the seller has no past orders, so its shipping record is unknown"),
        "seller avg days": ("the seller's past orders took {v} days on average",
                            "the seller has no past delivered orders"),
        "seller late rate": ("share of the seller's past orders that arrived late: {v}",
                             "the seller has no past delivered orders"),
        "seller past orders": ("the seller had {v} delivered orders before this one", None),
        "order load 7d": ("orders in the last 7 days were {v} times the usual level of the last 28 days "
                          "(1 = normal load)", None),
        "distance km": ("distance from seller to customer: {v} km", None),
        "same state": ("seller and customer are in the same state: {v} (0 = no, 1 = yes)", None),
        "customer state": ("customer state: {v}", None),
        "seller state": ("seller state: {v}", None),
        "customer location": ("customer location (state {v})", None),
        "seller location": ("seller location (state {v})", None),
        "category": ("product category: {v}", None),
        "payment type": ("payment type: {v}", None),
        "Black Friday week": ("bought in Black Friday week", None),
        "holiday": ("bought on or near a holiday", None),
        "day of week": ("day of the week of the purchase: {v} (0 = Monday)", None),
        "hour": ("hour of the purchase: {v}", None),
        "price": ("price: R$ {v}", None), "freight": ("freight: R$ {v}", None),
        "freight / price": ("freight divided by price: {v}", None),
        "weight g": ("weight: {v} g", None), "volume cm3": ("size: {v} cm3", None),
        "items": ("items in the order: {v}", None), "products": ("different products: {v}", None),
        "sellers": ("sellers in the order: {v}", None), "installments": ("payment installments: {v}", None),
    }

    def _explain_reason(self, reason):
        m = re.match(r"^(.*?) = (.*) \(([+-]?\d+%)\)$", str(reason))
        if not m:
            return str(reason)
        label, value, effect = m.groups()
        text, no_hist = self.REASON_TEXT.get(label, (f"{label}: {{v}}", None))
        text = no_hist if value == "no history" and no_hist else text.format(v=value)
        return f"{text} -> raises the pessimistic (P90) delivery time by about {effect.lstrip('+')}"

    def get_order_delay(self, order_id):
        oid = str(order_id).strip().lower()
        if len(oid) < 8:
            return ToolResult("Give at least the first 8 characters of the order id.", error=True)
        d = self._query("""SELECT p.order_id, p.order_status, substr(p.purchase_date,1,10) AS purchase_date,
                                  substr(p.estimated_date,1,10) AS promised_date, o.promised_days,
                                  substr(p.eta_p50,1,10) AS eta_p50, substr(p.eta_p90,1,10) AS eta_p90,
                                  p.delivery_days_p50, p.delivery_days_p90, p.delay_days_pred, p.delay_days_p90,
                                  p.alert_threshold, p.at_risk, p.reason_1, p.reason_2, p.reason_3,
                                  p.actual_delivery_days, p.actual_delay_days, p.split,
                                  o.customer_state, o.seller_state, o.product_category, o.distance_km
                           FROM delay_predictions p LEFT JOIN fact_orders o USING (order_id)
                           WHERE p.order_id LIKE ? LIMIT 5""", (oid + "%",))
        if d.empty:
            return ToolResult(f"No prediction found for order '{order_id}'.", error=True)
        if len(d) > 1:
            return ToolResult(f"{len(d)} orders start with '{order_id}'. Use more characters:\n{_md(d[['order_id']])}")
        row = d.iloc[0].to_dict()
        ok = lambda v: v is not None and not (isinstance(v, float) and np.isnan(v))  # noqa: E731

        def early_late(days):
            if days < 0:
                return f"{abs(days):g} days before the promised date (early)"
            if days > 0:
                return f"{days:g} days after the promised date (late)"
            return "on the promised date"

        lines = [f"{k}: {v}" for k, v in row.items() if ok(v) and not k.startswith("reason_")]
        summary = ["", "Ready-made summary (use these numbers as they are, do not recompute):"]
        summary.append(f"- Predicted (P50): delivery in {row['delivery_days_p50']:g} days, "
                       f"{early_late(round(row['delay_days_pred'], 1))}.")
        if ok(row.get("actual_delivery_days")) and ok(row.get("actual_delay_days")):
            summary.append(f"- Actual: delivered in {row['actual_delivery_days']:g} days, "
                           f"{early_late(round(row['actual_delay_days'], 1))}. The P50 prediction missed by "
                           f"{abs(row['actual_delivery_days'] - row['delivery_days_p50']):.1f} days.")
        elif row.get("split") == "open":
            summary.append("- Actual: not delivered yet (open order).")
        margin, thr = row.get("delay_days_p90"), row.get("alert_threshold")
        if ok(margin) and ok(thr):
            verdict = ("FLAGGED at risk, because the margin is above the threshold" if row["at_risk"] == 1
                       else "NOT flagged, because the margin is not above the threshold")
            summary.append(f"- Alert: pessimistic margin = P90 delivery days {row['delivery_days_p90']:g} minus "
                           f"promised days {row['promised_days']:g} = {margin:.1f} days. Alert threshold at that time "
                           f"= {thr:.2f} days (the 85th percentile of this margin over the orders of the previous "
                           f"28 days). {verdict}."
                           + (" The alert compares the order with recent orders, so it can fire even when the "
                              "order is expected to arrive before the promised date." if row["at_risk"] == 1 else ""))
        else:
            summary.append(f"- Alert: at_risk = {row['at_risk']} (no threshold available for this period).")
        reasons = [self._explain_reason(row[c]) for c in ("reason_1", "reason_2", "reason_3") if ok(row.get(c))]
        if reasons:
            summary.append("- Top reasons (what pushed the pessimistic delivery time up the most):")
            summary += [f"  {i}. {r}" for i, r in enumerate(reasons, 1)]
        summary.append("Meaning of split: backtest = out-of-time prediction, in_sample = training period, "
                       "open = not delivered.")
        return ToolResult("\n".join(lines + summary), table=d.T.reset_index().set_axis(["field", "value"], axis=1))

    def list_at_risk_orders(self, state=None, limit=10):
        params, cond = [], ""
        if state:
            cond, params = "AND o.customer_state = ?", [str(state).upper()]
        d = self._query(f"""SELECT p.order_id, p.order_status, substr(p.purchase_date,1,10) AS purchase_date,
                                   substr(p.estimated_date,1,10) AS promised_date, substr(p.eta_p90,1,10) AS eta_p90,
                                   round(p.delay_days_p90,1) AS delay_days_p90, o.customer_state, o.seller_state,
                                   p.reason_1, p.reason_2
                            FROM delay_predictions p LEFT JOIN fact_orders o USING (order_id)
                            WHERE p.split='open' AND p.at_risk=1 {cond}
                            ORDER BY p.delay_days_p90 DESC LIMIT ?""", params + [int(limit)])
        total = self._query(f"""SELECT COUNT(*) AS n FROM delay_predictions p LEFT JOIN fact_orders o USING (order_id)
                                WHERE p.split='open' AND p.at_risk=1 {cond}""", params)["n"].iloc[0]
        return ToolResult(f"{total} open orders are at risk{' in ' + state.upper() if state else ''}. Worst {len(d)}:\n{_md(d)}",
                          table=d)

    # ----------------------------------------------------------- performance
    def get_model_performance(self, model="delay"):
        model = str(model).lower()
        if model.startswith("sale") or model.startswith("forecast"):
            m = self._query("SELECT * FROM sales_forecast_metrics")
            parts = []
            for metric, g in m.groupby("metric"):
                g = g.sort_values("WAPE all series").drop(columns="metric")
                champ = g[g["chosen"] == 1].iloc[0]
                parts.append(f"Metric {metric} - chosen model '{champ['model']}': WAPE total {champ['WAPE total']:.1%}, "
                             f"WAPE all series {champ['WAPE all series']:.1%}, MASE {champ['MASE']:.2f}, "
                             f"P10-P90 coverage {champ['P10-P90 coverage']:.0%}\n{_md(g)}")
            return ToolResult("Sales forecast models on the 12 test weeks (lower WAPE is better; chosen = 1 is the "
                              "model the system uses; how it was chosen is in search_docs):\n\n" + "\n\n".join(parts),
                              table=m)
        d = self._query("""SELECT substr(p.purchase_date,1,10) AS purchase_date, p.actual_delivery_days,
                                  p.delivery_days_p50, p.delivery_days_p90, p.at_risk, p.actual_delay_days,
                                  o.promised_days
                           FROM delay_predictions p JOIN fact_orders o USING (order_id)
                           WHERE p.split = 'backtest' AND p.actual_delivery_days IS NOT NULL""")
        err = (d["delivery_days_p50"] - d["actual_delivery_days"]).abs()
        olist = (d["promised_days"] - d["actual_delivery_days"]).abs()
        late = d["actual_delay_days"] > 0
        flagged = d["at_risk"] == 1
        fold = (d["purchase_date"].str[5:7].astype(int) + 1) // 2
        names = {1: "Jan-Feb", 2: "Mar-Apr", 3: "May-Jun", 4: "Jul-Aug"}
        folds = err.groupby(fold).mean().round(2).rename(index=names)
        text = (f"Delay model (LightGBM P50/P90) on the 2018 out-of-time backtest ({len(d):,} delivered orders):\n"
                f"- MAE {err.mean():.2f} days vs Olist estimate {olist.mean():.2f} days "
                f"({1 - err.mean() / olist.mean():.0%} better)\n"
                f"- median error {err.median():.1f} days; {(err <= 3).mean():.1%} of orders within 3 days\n"
                f"- P90 coverage {(d['actual_delivery_days'] <= d['delivery_days_p90']).mean():.1%} (target 90%)\n"
                f"- MAE per fold: " + ", ".join(f"{k} {v}" for k, v in folds.items()) + "\n"
                f"- at_risk alert: flags {flagged.mean():.1%} of orders, catches {flagged[late].mean():.1%} of late "
                f"orders (recall), {late[flagged].mean():.1%} of flagged orders are really late (precision; "
                f"base late rate {late.mean():.1%})")
        table = None
        comp = self.cfg["powerbi_data"] / "delay_model_comparison.parquet"
        if comp.exists():
            table = pd.read_parquet(comp)
            text += "\n\nComparison with baselines (backtest MAE in days):\n" + _md(table)
        return ToolResult(text, table=table)

    # ------------------------------------------------------------------ RAG
    def _embed_query(self, text):
        if self.llm is None:
            return None
        return self.llm.embed([text])[0]

    def search_docs(self, query, k=5):
        k = int(k)
        # The data dictionary is served by get_schema; keeping it out avoids crowding the results.
        if self.docs_index is not None and self.llm is not None:
            meta = self.docs_index.meta
            mask = (meta["source"] != "data_dictionary").values
            dense = self.docs_index.search(self._embed_query(query), 10, mask)
            sparse = keyword_search(meta.assign(text=meta["title"] + " " + meta["text"]), query, 10, mask)
            # reciprocal rank fusion of semantic and keyword rankings
            score = {}
            for ranking in (dense.index, sparse.index):
                for rank, idx in enumerate(ranking):
                    score[idx] = score.get(idx, 0) + 1 / (60 + rank)
            best = sorted(score, key=score.get, reverse=True)[:k]
            hits = meta.loc[best]
        else:
            if self._docs_fallback is None:
                self._docs_fallback = pd.DataFrame([d.__dict__ for d in build_docs(self.cfg, write_dir=False)])
            fb = self._docs_fallback
            hits = keyword_search(fb.assign(text=fb["title"] + " " + fb["text"]), query, k,
                                  (fb["source"] != "data_dictionary").values)
        if hits.empty:
            return ToolResult("No matching passages.")
        parts = [f"[{i + 1}] {r.title} (source: {r.source})\n{r.text}" for i, r in enumerate(hits.itertuples())]
        return ToolResult("\n\n".join(parts), sources=[{"title": r.title, "source": r.source} for r in hits.itertuples()])

    def search_reviews(self, query, state=None, min_score=None, max_score=None, delivery_status=None,
                       category=None, k=8):
        if self.reviews_index is not None:
            meta = self.reviews_index.meta
        else:
            if self._reviews_fallback is None:
                from agent.knowledge import build_review_frame
                self._reviews_fallback = build_review_frame(self.cfg["db_path"])
            meta = self._reviews_fallback
        mask = pd.Series(True, index=meta.index)
        if state:
            mask &= meta["state"] == str(state).upper()
        if category:
            mask &= meta["category"] == str(category)
        if min_score:
            mask &= meta["score"] >= int(min_score)
        if max_score:
            mask &= meta["score"] <= int(max_score)
        if delivery_status:
            mask &= meta["delivery_status"] == str(delivery_status).lower().replace(" ", "_")
        n = int(mask.sum())
        if n == 0:
            return ToolResult("No written reviews match these filters.")
        if self.reviews_index is not None and self.llm is not None:
            hits = self.reviews_index.search(self._embed_query(query), int(k), mask.values)
        else:
            hits = keyword_search(meta, query, int(k), mask.values)
        dist = meta.loc[mask, "score"].value_counts(normalize=True).sort_index()
        summary = (f"{n:,} written reviews match the filters; star distribution: "
                   + ", ".join(f"{s}★ {p:.0%}" for s, p in dist.items()))
        cols = ["review_id", "score", "state", "category", "delivery_status", "review_date", "text"]
        lines = [f"- ({r.score}★, {r.state}, {r.category}, {r.delivery_status}) {r.text[:300]}"
                 for r in hits.itertuples()]
        return ToolResult(summary + "\nMost relevant comments (Portuguese):\n" + "\n".join(lines),
                          table=hits[cols] if not hits.empty else None,
                          sources=[{"title": f"review {r.review_id[:8]}", "source": "reviews"} for r in hits.itertuples()])
