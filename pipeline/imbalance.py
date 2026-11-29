"""Step 5 - Imbalance check on the important categorical columns.

Rule: we do NOT rebalance (no oversampling, undersampling or SMOTE). If a column is
severely imbalanced, it becomes a candidate for SEGMENTATION: one model per group.
The final decision to segment is made later by testing on the model (ML part).

Metrics:
    IR (imbalance ratio) = rows of the largest value / rows of the smallest value
        < 3 mild, 3-10 moderate, > 10 severe (a practical rule of thumb, not a formal standard)
    Normalized entropy in [0, 1]: 1 means all values have the same size.
"""

import shutil

import numpy as np
import pandas as pd


def merge_rare(df, col, min_rows=2000, min_late=100):
    """Replace values with too few orders or too few late orders by 'Other'."""
    stats = df.groupby(col)["is_late"].agg(["size", "sum"])
    keep = stats[(stats["size"] >= min_rows) & (stats["sum"] >= min_late)].index
    return df[col].where(df[col].isin(keep), "Other"), list(keep)


def imbalance_report(df, cols, ir_limit=10):
    rows = []
    for col in cols:
        counts = df[col].value_counts()
        p = counts / counts.sum()
        k = len(counts)
        ir = counts.max() / counts.min()
        entropy = float(-(p * np.log(p)).sum() / np.log(k)) if k > 1 else 1.0
        rows.append({
            "column": col,
            "n_values": k,
            "largest_value": counts.index[0],
            "smallest_value": counts.index[-1],
            "IR": round(float(ir), 1),
            "entropy": round(entropy, 2),
            "severe": bool(ir > ir_limit),
        })
    return pd.DataFrame(rows)


def segment(df, col, ir_limit=10):
    """Split df into one DataFrame per value of col, only if the imbalance is severe."""
    counts = df[col].value_counts()
    if counts.max() / counts.min() <= ir_limit:
        return {"all": df}  # no severe imbalance
    return {val: g for val, g in df.groupby(col)}


def check_imbalance(tables, cfg, logger):
    """Adds <col>_grp columns to fact_orders, writes reports and (optionally) segment files."""
    i_cfg = cfg["imbalance"]
    fact = tables["fact_orders"]
    train = fact[fact["in_delay_training"]].copy()
    train["is_late"] = train["is_late"].astype(int)

    grp_cols = []
    for col in i_cfg["columns"]:
        grp_col = f"{col}_grp"
        train[grp_col], kept = merge_rare(train, col, i_cfg["min_rows"], i_cfg["min_late"])
        # Apply the same grouping to ALL orders (not only training rows) so it is consistent.
        fact[grp_col] = fact[col].where(fact[col].isin(kept), "Other")
        grp_cols.append(grp_col)
        n_merged = train[col].nunique() - len(kept)
        logger.info(f"imbalance | {col}: kept {len(kept)} values, merged {n_merged} into 'Other'")

    report = imbalance_report(train, grp_cols, i_cfg["ir_limit"])
    report["column"] = report["column"].str.replace("_grp", "", regex=False)
    report["candidate_for_split"] = report["severe"]

    sizes = []
    for col, grp_col in zip(i_cfg["columns"], grp_cols):
        s = train.groupby(grp_col)["is_late"].agg(n_rows="size", n_late="sum").reset_index()
        s = s.rename(columns={grp_col: "value"})
        s.insert(0, "column", col)
        s["late_rate"] = (s["n_late"] / s["n_rows"]).round(4)
        sizes.append(s.sort_values("n_rows", ascending=False))
    sizes = pd.concat(sizes, ignore_index=True)

    reports_dir = cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(reports_dir / "data_quality.csv", index=False)
    sizes.to_csv(reports_dir / "segment_sizes.csv", index=False)

    for _, r in report.iterrows():
        level = "SEVERE -> candidate for split" if r["severe"] else "ok"
        logger.info(f"imbalance | {r['column']:<17} | values={r['n_values']:>2} | IR={r['IR']:>6} | "
                    f"entropy={r['entropy']:.2f} | {level}")

    if i_cfg["save_segments"]:
        seg_root = cfg["paths"]["processed_dir"] / "segments"
        shutil.rmtree(seg_root, ignore_errors=True)   # remove files from earlier runs first
        for col in report.loc[report["candidate_for_split"], "column"]:
            out_dir = seg_root / col
            out_dir.mkdir(parents=True, exist_ok=True)
            for value, g in segment(train, f"{col}_grp", i_cfg["ir_limit"]).items():
                g.to_parquet(out_dir / f"{value}.parquet", index=False)
            logger.info(f"imbalance | saved segments for {col} in {out_dir}")

    logger.info(f"imbalance | reports saved to {reports_dir / 'data_quality.csv'} and segment_sizes.csv")
    tables["fact_orders"] = fact
    return tables
