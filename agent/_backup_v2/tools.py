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
                         "Optional filters.",
                         {"start_date": "YYYY-MM-DD or null", "end_date": "YYYY-MM-DD or null",
                          "state": "customer state code e.g. SP, or null", "category": "product category or null"}),
            "get_sales_forecast": ("Next-week (2018-08-20) revenue forecast P10/P50/P90 from the chosen model, the last 4 "
                                   "actual weeks and the model test accuracy.",
                                   {"level": "total | state | category", "key": "ALL for total, state code or category",
                                    "metric": "revenue"}),
            "get_order_delay": ("Delay prediction for one order: predicted delivery date (P50/P90), promised date, "
                                "at-risk flag, top 3 reasons, actual result if delivered.",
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
    def get_kpis(self, start_date=None, end_date=None, state=None, category=None):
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
                                   in_delay_training, is_late, delivery_days, promised_days, delay_days, customer_unique_id
                            FROM fact_orders WHERE {' AND '.join(where)}""", params)
        if o.empty:
            return ToolResult("No orders match these filters.")
        counted = o[~o["order_status"].isin(EXCLUDED_STATUSES) & o["order_value"].notna()]
        dl = o[o["in_delay_training"] == 1]
        per_cust = counted.groupby("customer_unique_id").size()
        risk = self._query("SELECT order_id FROM delay_predictions WHERE split = 'open' AND at_risk = 1")
        k = {
            "Revenue (GMV, R$)": counted["order_value"].sum(),
            "Product revenue (R$)": counted["items_price"].sum(),
            "Orders": len(counted),
            "Avg order value (R$)": counted["order_value"].mean(),
            "Freight share": counted["freight_value"].sum() / counted["order_value"].sum(),
            "Repeat customer rate": (per_cust > 1).mean(),
            "Avg review": o["review_score"].mean(),
            "Delivered orders": len(dl),
            "On-time %": 1 - dl["is_late"].mean() if len(dl) else np.nan,
            "Late rate": dl["is_late"].mean() if len(dl) else np.nan,
            "Avg delivery days": dl["delivery_days"].mean(),
            "Avg promised days": dl["promised_days"].mean(),
            "Avg delay when late (days)": dl.loc[dl["is_late"] == 1, "delay_days"].mean(),
            "At-risk open orders": int(o["order_id"].isin(risk["order_id"]).sum()),
        }
        pct = {"Freight share", "Repeat customer rate", "On-time %", "Late rate"}
        df = pd.DataFrame({"KPI": list(k), "Value": [f"{v:.1%}" if n in pct else f"{v:,.2f}" if isinstance(v, float)
                                                     else f"{v:,}" for n, v in k.items()]})
        scope = ", ".join(f"{n}={v}" for n, v in [("from", start_date), ("to", end_date), ("state", state),
                                                   ("category", category)] if v) or "all data (2016-09 to 2018-10)"
        return ToolResult(f"KPIs for {scope}:\n{_md(df)}", table=df)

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
    def get_order_delay(self, order_id):
        oid = str(order_id).strip().lower()
        if len(oid) < 8:
            return ToolResult("Give at least the first 8 characters of the order id.", error=True)
        d = self._query("""SELECT p.order_id, p.order_status, substr(p.purchase_date,1,10) AS purchase_date,
                                  substr(p.estimated_date,1,10) AS promised_date, substr(p.eta_p50,1,10) AS eta_p50,
                                  substr(p.eta_p90,1,10) AS eta_p90, p.delivery_days_p50, p.delivery_days_p90,
                                  p.delay_days_pred, p.at_risk, p.reason_1, p.reason_2, p.reason_3,
                                  p.actual_delivery_days, p.actual_delay_days, p.split,
                                  o.customer_state, o.seller_state, o.product_category, o.distance_km
                           FROM delay_predictions p LEFT JOIN fact_orders o USING (order_id)
                           WHERE p.order_id LIKE ? LIMIT 5""", (oid + "%",))
        if d.empty:
            return ToolResult(f"No prediction found for order '{order_id}'.", error=True)
        if len(d) > 1:
            return ToolResult(f"{len(d)} orders start with '{order_id}'. Use more characters:\n{_md(d[['order_id']])}")
        row = d.iloc[0].to_dict()
        lines = [f"{k}: {v}" for k, v in row.items() if v is not None and not (isinstance(v, float) and np.isnan(v))]
        lines.append("Meaning: delay_days_pred < 0 means expected early; at_risk=1 means the alert fired; "
                     "split=backtest means an out-of-time prediction, in_sample = training period, open = not delivered.")
        return ToolResult("\n".join(lines), table=d.T.reset_index().set_axis(["field", "value"], axis=1))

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
