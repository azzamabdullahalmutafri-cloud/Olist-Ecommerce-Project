"""Build the RAG knowledge base and search it.

Two indexes are stored in agent/index/:
  docs     - project documentation, metrics, data dictionary and the Power BI dashboards
  reviews  - written customer review comments (Portuguese) with order metadata for filtering
Each index is a matrix of normalised embeddings (.npy) plus a metadata table (.parquet).
"""
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- data dictionary
TABLES = {
    "fact_orders": ("One row per order with customer, seller, payment, review and delivery fields.", {
        "order_id": "order key", "order_status": "delivered, shipped, canceled, unavailable, invoiced, processing, created, approved",
        "order_purchase_timestamp": "purchase date and time", "order_estimated_delivery_date": "date promised by Olist",
        "order_delivered_customer_date": "actual delivery date", "items_price": "sum of item prices (R$)",
        "freight_value": "sum of freight (R$)", "order_value": "items_price + freight_value (GMV, R$)",
        "payment_type": "main payment type (credit_card, boleto, voucher, debit_card)",
        "payment_installments": "number of installments", "review_score": "1-5 stars",
        "customer_unique_id": "real customer id (customer_id changes per order)",
        "customer_state": "2-letter state code", "seller_state": "2-letter state code of the main seller",
        "distance_km": "seller to customer distance", "same_state": "1 if seller and customer in same state",
        "purchase_date": "purchase date (YYYY-MM-DD)", "purchase_hour": "0-23", "purchase_dow": "0=Monday",
        "promised_days": "days from purchase to estimated date", "delivery_days": "days from purchase to delivery",
        "delay_days": "delivered minus estimated date in days; negative = early, positive = late",
        "approval_hours": "hours from purchase to payment approval", "is_delivered": "1 if delivered",
        "is_late": "1 if delay_days > 0", "in_delay_training": "1 if delivered with valid dates",
        "product_category": "English category of the main product",
        "customer_state_grp/seller_state_grp/product_category_grp/payment_type_grp": "top values, rest grouped as Other"}),
    "fact_order_items": ("One row per item in an order.", {
        "price": "item price (R$)", "freight_value": "item freight", "item_revenue": "price + freight",
        "shipping_limit_date": "date the seller must hand the item to the carrier"}),
    "fact_payments": ("One row per payment of an order.", {"payment_sequential": "payment number",
                                                          "payment_value": "amount (R$)"}),
    "fact_reviews": ("Customer reviews; comments are in Portuguese.", {
        "review_comment_title": "optional title", "review_comment_message": "optional comment text",
        "review_creation_date": "date the survey was sent"}),
    "dim_customer": ("Customers with averaged zip-code coordinates.", {}),
    "dim_seller": ("Sellers with averaged zip-code coordinates.", {}),
    "dim_product": ("Products with English and Portuguese category and dimensions.", {
        "dims_imputed": "1 if weight/dimensions were imputed"}),
    "dim_date": ("Calendar 2016-2018 with Brazilian holidays and Black Friday flag; week_start is Monday.", {}),
    "sales_weekly": ("Weekly revenue and orders per level (total/state/category) and key.", {
        "level": "total, state or category", "key": "ALL for total, state code or category name",
        "use_for_training": "1 for weeks 2017-01-02 to 2018-08-13"}),
    "sales_forecast": ("Forecasts of every sales model: split = backtest, black_friday_backtest or forecast; is_chosen = 1 for the champion model.", {
        "metric": "revenue or n_orders", "p10/p50/p90": "forecast quantiles", "actual": "actual value when known"}),
    "sales_forecast_metrics": ("Test-period accuracy (WAPE, MASE, coverage) of every sales model.", {}),
    "delay_predictions": ("Delay model output for every order: split = backtest (out-of-time), in_sample or open (not delivered yet).", {
        "eta_p50/eta_p90": "predicted delivery dates", "delivery_days_p50/delivery_days_p90": "predicted days to deliver",
        "delay_days_pred": "predicted delay (P50); negative = early", "delay_days_p90": "pessimistic delay",
        "at_risk": "1 = alert (adaptive rule)", "at_risk_p90": "1 = old rule (P90 after promised date)",
        "reason_1/reason_2/reason_3": "top SHAP reasons with their effect",
        "actual_delivery_days/actual_delay_days": "real values if delivered"}),
    "delay_backtest_metrics": ("Per-fold backtest metrics of the delay models and baselines.", {}),
    "delay_experiments": ("Feature/tuning experiments for the delay model.", {}),
}


@dataclass
class Doc:
    doc_id: str
    source: str
    title: str
    text: str


def _db_columns(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("select name from sqlite_master where type='table' order by name")]
        return {t: [r[1] for r in con.execute(f"pragma table_info({t})")] for t in tables}
    finally:
        con.close()


def schema_text(db_path, table=None):
    """Readable schema used by the get_schema tool and the docs index."""
    cols = _db_columns(db_path)
    if not table:  # compact overview; call again with a table name for column details
        return "Tables (call get_schema with a table name for column descriptions):\n" + "\n".join(
            f"- {t}: {TABLES.get(t, ('',))[0]} Columns: {', '.join(c)}" for t, c in cols.items())
    names = [table]
    parts = []
    for t in names:
        if t not in cols:
            return f"Unknown table '{t}'. Tables: {', '.join(cols)}"
        desc, col_desc = TABLES.get(t, ("", {}))
        lines = [f"Table {t}: {desc}".strip()]
        for c in cols[t]:
            note = next((v for k, v in col_desc.items() if c in k.split("/")), "")
            lines.append(f"  - {c}" + (f": {note}" if note else ""))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ------------------------------------------------------------------ doc builders
def _split_markdown(path, source):
    text = path.read_text(encoding="utf-8")
    docs, title, buf = [], path.stem, []
    for line in text.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                docs.append(Doc(f"{path.stem}:{len(docs)}", source, title, "\n".join(buf).strip()))
            title, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if "".join(buf).strip():
        docs.append(Doc(f"{path.stem}:{len(docs)}", source, title, "\n".join(buf).strip()))
    return docs


def _table_doc(df, title, doc_id, source, note=""):
    return Doc(doc_id, source, title, (note + "\n" if note else "") + df.to_markdown(index=False, floatfmt=".3f"))


def metric_docs(cfg):
    docs = []
    pdata, rep = cfg["powerbi_data"], cfg["reports_dir"]
    if (pdata / "delay_model_comparison.parquet").exists():
        docs.append(_table_doc(pd.read_parquet(pdata / "delay_model_comparison.parquet"),
                               "Delay model vs baselines (backtest MAE in days)", "metrics:delay_compare", "metrics",
                               "Lower MAE is better. better_than_olist = improvement vs the Olist estimate."))
    if (pdata / "delay_alert_by_month.parquet").exists():
        docs.append(_table_doc(pd.read_parquet(pdata / "delay_alert_by_month.parquet"),
                               "Delay alerts by month: old rule vs new adaptive rule", "metrics:alerts", "metrics",
                               "flagged = share of orders flagged; recall = share of late orders that were flagged."))
    if (rep / "sales_forecast_metrics.csv").exists():
        m = pd.read_csv(rep / "sales_forecast_metrics.csv")
        for metric, g in m.groupby("metric"):
            docs.append(_table_doc(g.drop(columns="metric"), f"Sales forecast models compared ({metric}, 12 test weeks)",
                                   f"metrics:sales_{metric}", "metrics",
                                   "WAPE lower is better; chosen = champion model selected on calibration weeks."))
    if (rep / "delay_experiments.csv").exists():
        docs.append(_table_doc(pd.read_csv(rep / "delay_experiments.csv").drop(columns=["seconds"], errors="ignore"),
                               "Delay model experiments (feature and tuning tests)", "metrics:delay_exp", "metrics",
                               "Intermediate development experiments on folds 1-3 and a holdout. These are NOT the final "
                               "reported accuracy; the final model has backtest MAE 4.78 days vs 12.91 for the Olist "
                               "estimate (see 'Delay model evaluation')."))
    if (rep / "eda_findings.txt").exists():
        for i, para in enumerate(p for p in (rep / "eda_findings.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()):
            docs.append(Doc(f"eda:{i}", "eda", "EDA finding", para.strip()))
    return docs


def dictionary_docs(cfg):
    return [Doc(f"schema:{t}", "data_dictionary", f"Data dictionary - {t}", schema_text(cfg["db_path"], t))
            for t in _db_columns(cfg["db_path"])]


def _visual_fields(query):
    fields = []
    for role, v in query.get("queryState", {}).items():
        for p in v.get("projections", []):
            f = p["field"]
            kind = next(iter(f))
            fields.append(f"{role}={f[kind]['Expression']['SourceRef'].get('Entity', '')}[{f[kind]['Property']}]")
    return fields


def dashboard_docs(cfg):
    """Describe each Power BI page (visual titles and fields) and every DAX measure."""
    root = Path(str(cfg["powerbi_project"]))
    report = root.with_name(root.name + ".Report") / "definition"
    model = root.with_name(root.name + ".SemanticModel") / "definition" / "tables"
    docs = []
    pages_dir = report / "pages"
    if pages_dir.exists():
        order = json.loads((pages_dir / "pages.json").read_text(encoding="utf-8")).get("pageOrder", [])
        for pid in order:
            page = json.loads((pages_dir / pid / "page.json").read_text(encoding="utf-8"))
            lines = []
            for vf in sorted((pages_dir / pid / "visuals").glob("*/visual.json")):
                v = json.loads(vf.read_text(encoding="utf-8"))
                vis = v.get("visual", {})
                vtype = vis.get("visualType", "")
                title = ""
                for t in vis.get("visualContainerObjects", {}).get("title", []):
                    title = t.get("properties", {}).get("text", {}).get("expr", {}).get("Literal", {}).get("Value", "").strip("'")
                if vtype == "textbox":
                    paras = vis.get("objects", {}).get("general", [{}])[0].get("properties", {}).get("paragraphs", [])
                    title = " ".join(r.get("value", "") for p in paras for r in p.get("textRuns", []))
                    lines.insert(0, f"Page title: {title}")
                    continue
                fields = _visual_fields(vis.get("query", {}))
                lines.append(f"- {vtype}" + (f" '{title}'" if title else "") + (f": {', '.join(fields)}" if fields else ""))
            docs.append(Doc(f"dashboard:page:{pid}", "dashboard", f"Power BI page - {page['displayName']}",
                            f"Dashboard page '{page['displayName']}' (Power BI file powerbi/olist_dashboard.pbip) contains:\n"
                            + "\n".join(lines)))
    tmdl = model / "_Measures.tmdl"
    if tmdl.exists():
        text = tmdl.read_text(encoding="utf-8")
        folders = {}
        for m in re.finditer(r"^\tmeasure (.+?) = (.+?)\n((?:\t\t.*\n)*)", text, re.M):
            name, expr, props = m.group(1).strip("'"), m.group(2).strip(), m.group(3)
            folder = re.search(r"displayFolder: (.+)", props)
            fmt = re.search(r"formatString: (.+)", props)
            folders.setdefault(folder.group(1).strip() if folder else "Other", []).append(
                f"- {name} = {expr}" + (f"  (format {fmt.group(1).strip()})" if fmt else ""))
        for folder, items in folders.items():
            docs.append(Doc(f"dashboard:measures:{folder}", "dashboard", f"Power BI measures - {folder}",
                            f"DAX measures in folder '{folder}' (table _Measures, data from powerbi/data parquet files; "
                            "orders[revenue_counted]=1 excludes canceled/unavailable, orders[delivered]=1 means delivered with valid dates):\n"
                            + "\n".join(items)))
    return docs


def build_docs(cfg, write_dir=True):
    docs = []
    for md in sorted(Path(cfg["knowledge_dir"]).glob("*.md")):
        docs += _split_markdown(md, "project_docs")
    docs += metric_docs(cfg) + dictionary_docs(cfg) + dashboard_docs(cfg)
    if write_dir:  # human-readable copy of everything the agent can retrieve
        out = Path(cfg["knowledge_dir"]) / "generated"
        out.mkdir(exist_ok=True)
        by_source = {}
        for d in docs:
            by_source.setdefault(d.source, []).append(f"## {d.title}\n\n{d.text}\n")
        for src, parts in by_source.items():
            (out / f"{src}.md").write_text("\n".join(parts), encoding="utf-8")
    return docs


def build_review_frame(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        df = pd.read_sql("""
            SELECT r.review_id, r.order_id, r.review_score AS score,
                   COALESCE(r.review_comment_title, '') AS title, r.review_comment_message AS message,
                   substr(r.review_creation_date, 1, 10) AS review_date,
                   o.customer_state AS state, o.seller_state, o.product_category AS category,
                   o.order_status, o.is_delivered, o.delay_days
            FROM fact_reviews r LEFT JOIN fact_orders o USING (order_id)
            WHERE r.review_comment_message IS NOT NULL AND length(trim(r.review_comment_message)) > 3
        """, con)
    finally:
        con.close()
    df["delivery_status"] = np.select(
        [df["is_delivered"].fillna(0) != 1, df["delay_days"].isna(), df["delay_days"] > 0, df["delay_days"] == 0],
        ["not_delivered", "unknown", "late", "on_time"], "early")
    df["text"] = (df["title"].str.strip() + ". " + df["message"].str.strip()).str.lstrip(". ")
    return df.drop(columns=["is_delivered"]).reset_index(drop=True)


# ----------------------------------------------------------------------- index
class VectorIndex:
    def __init__(self, vectors, meta):
        self.vectors, self.meta = vectors, meta.reset_index(drop=True)

    @staticmethod
    def paths(index_dir, name):
        return Path(index_dir) / f"{name}_vectors.npy", Path(index_dir) / f"{name}_meta.parquet"

    def save(self, index_dir, name):
        vec_path, meta_path = self.paths(index_dir, name)
        vec_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vec_path, self.vectors.astype(np.float16))
        self.meta.to_parquet(meta_path, index=False)

    @classmethod
    def load(cls, index_dir, name):
        vec_path, meta_path = cls.paths(index_dir, name)
        if not (vec_path.exists() and meta_path.exists()):
            return None
        return cls(np.load(vec_path).astype(np.float32), pd.read_parquet(meta_path))

    def search(self, query_vec, k=5, mask=None):
        scores = self.vectors @ query_vec.astype(np.float32)
        if mask is not None:
            scores = np.where(np.asarray(mask), scores, -np.inf)
        top = np.argsort(-scores)[:k]
        top = top[np.isfinite(scores[top])]
        res = self.meta.iloc[top].copy()
        res["similarity"] = scores[top]
        return res


def keyword_search(meta, query, k=5, mask=None, text_col="text"):
    """Fallback when embeddings are not built yet: rank by shared words."""
    words = {w for w in re.findall(r"\w{3,}", query.lower())}
    if not words:
        return meta.head(0)
    texts = meta[text_col].str.lower()
    score = sum(texts.str.contains(re.escape(w), regex=True).astype(int) for w in words)
    if mask is not None:
        score = score.where(np.asarray(mask), -1)
    res = meta.assign(similarity=score).sort_values("similarity", ascending=False).head(k)
    return res[res["similarity"] > 0]
