# Olist E-Commerce: Delivery Delay Prediction, Sales Forecasting and a Local AI Analyst

An end-to-end analytics project on the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): 99,441 orders placed between September 2016 and October 2018.

It turns the raw data into a working decision system in four connected parts:

1. **Data pipeline**: a reproducible Python pipeline that validates, cleans and loads the data into a SQLite star schema.
2. **Machine learning**: a delivery-delay model (P50 / P90 with explainable reasons and an at-risk alert) and a weekly sales forecast comparing 11 methods, including pretrained foundation models.
3. **Power BI**: two dashboard pages built on a documented model with 35 DAX measures, stored as a text-based Power BI Project (PBIP).
4. **AI agent**: a private Streamlit chat app running Gemma 4 26B locally through Ollama, with 9 tools and RAG over the docs, dashboards and 39,969 customer reviews.

## Headline results

| Area | Result | Reference point |
|---|---|---|
| Delivery delay model | MAE **4.78 days** on an out-of-time 2018 backtest | Olist estimate 12.91 days (63% better); best simple baseline 5.61 days |
| Delay range (P90) | **87.1%** of orders arrive before the P90 | Target 90% |
| At-risk alert | Flags 17.5% of orders, catches **39.8%** of late orders (2.3x lift) | Base late rate 7.7% |
| Sales forecast (weekly GMV, total) | WAPE **11.1%**, P10-P90 coverage 90% (12 of 12 test weeks) | Naive last-week forecast 12.0% |
| Next week (2018-08-20) | R$ 275,728 expected (P10-P90: R$ 190,241 to R$ 363,750) | Last actual week R$ 287,167 |
| AI agent | **33 / 33** correct (11 reference questions x 3 runs) | Median 25 s per answer on an RTX 3060 |

Three findings matter most for the business:

- **Olist's delivery promise is safe but not informative.** It promises 24.4 days on average while orders arrive in 12.5.
- **Delay is driven by geography and timing more than by product.** The late rate is 21.4% in Alagoas against 4.0% in Parana. Peak months hold 21.6% of orders but 48.3% of late orders.
- **Delay destroys satisfaction.** Late orders average 2.27 stars against 4.29 for early ones.

## Architecture

```
 9 Kaggle CSV files
        |
        v
 run_pipeline.py  (ingest -> validate -> clean -> transform -> imbalance check -> load)
        |
        v
 data/processed/olist.db  (SQLite star schema + model output tables)
   |                 |                              |
   v                 v                              v
 notebooks/       powerbi/prepare_powerbi_data.py   agent/  (read-only SQL + RAG index)
 (delay + sales      |                              |
  models)            v                              v
                  Power BI (PBIP, 2 pages)       Streamlit chat (Gemma 4 via Ollama)
```

Everything reads from and writes to one database, so the dashboards, the models and the agent always agree on the same numbers.

## 1. Data pipeline

`python run_pipeline.py` rebuilds the whole database from the raw files in six logged steps:

1. **Ingest**
   - Reads the nine CSV files.
   - Keeps zip codes as text so leading zeros survive.
   - Can download the data with the Kaggle API (`--download`).
2. **Validate**
   - Runs 99 data-quality checks: missing values, duplicate keys, foreign keys, impossible date orders, outliers and cross-table coverage.
   - Writes them to `reports/validation_report.csv`. Result: 68 passed, 22 warnings, 9 informational notes.
3. **Clean**
   - Normalises text and pads zip prefixes.
   - Translates categories to English.
   - Imputes invalid product weights.
   - Keeps the latest review per order.
   - Drops geolocation points outside Brazil.
4. **Transform**
   - Builds the star schema: dimensions for customer, seller, product and date, and facts for orders, items, payments and reviews.
   - Adds the model features and the weekly sales table.
5. **Imbalance check**
   - Groups rare states and categories into "Other" for dashboards and sales series.
6. **Load**
   - Writes SQLite and Parquet, then runs VACUUM.

Key modelling decisions in the pipeline:

- **Delay is computed from dates, not timestamps.** The promised date is stored at midnight, so timestamps would wrongly mark on-day arrivals as late.
- **Only facts known at checkout become delay features.**
- **Distance uses the haversine formula** between seller and customer coordinates.

## 2. Exploratory analysis

`notebooks/02_eda.ipynb` answers where, when and why orders are late.

| Late rate by customer state | Delay vs review score |
|---|---|
| ![Late rate by state](reports/figures/02_late_rate_by_state.png) | ![Delay vs review](reports/figures/07_delay_vs_review.png) |

The late rate also grows with distance, from 4.4% (under 100 km) to 12.0% (over 2,000 km). Across the 20 largest product categories it only ranges from 5.1% to 8.1%.

## 3. Delivery delay model

`notebooks/03b_delay_improvements.ipynb`

- **Model:** LightGBM quantile regression trained from scratch, with two models (P50 and P90).
  - 33 features known at checkout.
  - Log-transformed target.
  - Optuna tuning.
  - Peak periods kept with sample weight 0.3.
- **No leakage:** seller and regional history features use only deliveries completed *before* each purchase (`merge_asof`, `allow_exact_matches=False`).
- **Calibration:** split conformal shift on a random 20% holdout brings P90 coverage to 87.1%.
- **Explanations:** three SHAP reasons per order (LightGBM `pred_contrib`), for example `seller handling days = 4 (+7%)`.
- **Evaluation:** expanding-window backtest on four two-month folds of 2018 (52,777 delivered orders).

| Fold | Purchase period | Olist estimate MAE | Model MAE | Improvement |
|---|---|---|---|---|
| 1 | Jan-Feb 2018 | 13.11 | 6.15 | 53% |
| 2 | Mar-Apr 2018 | 12.00 | 5.53 | 54% |
| 3 | May-Jun 2018 | 16.18 | 4.16 | 74% |
| 4 | Jul-Aug 2018 | 10.33 | 3.10 | 70% |

![Delay model vs baselines](reports/figures/09_delay_model_vs_baselines.png)

**Adaptive at-risk alert.** An order is flagged when its pessimistic margin (P90 minus promised days) is above the 85th percentile of orders placed in the previous 28 days.

- **Why not a fixed rule:** "P90 later than the promise" swung from 3.5% to 53.2% of orders depending on the month.
- **Result:** the adaptive rule stays between 11% and 25% and catches 39.8% of late orders.

Experiments that were tested and rejected (all on the same folds):

- extra route and region features
- recency weights
- deleting peak periods
- one model per state (MAE 5.12 vs 4.90)

Details are in `reports/delay_experiments.csv` and `reports/delay_per_state_experiment.csv`.

## 4. Weekly sales forecast

`notebooks/04_sales_forecast.ipynb`

- **Series:** 37 weekly series (company total, 12 states + Other, 22 categories + Other), each with two metrics: GMV and orders.
- **Training data:** 85 training weeks.
- **Methods compared:** 11 in total.
  - Baselines: naive and the 4-week mean.
  - A global LightGBM.
  - Deep models trained on GPU: N-HiTS, N-BEATS, TFT and LSTM.
  - Two pretrained foundation models used zero-shot: **Chronos-2** and **TimesFM 3.0**.
  - Two combinations.
- **Honest selection:**
  - The champion is chosen on 12 calibration weeks.
  - It is scored once on 12 later test weeks.
- **Ranges:** P10 / P90 = P50 + z x max(8-week std, 5% of P50), calibrated on the calibration weeks.

| Metric (test weeks) | GMV champion | Orders champion |
|---|---|---|
| Members of Combination (top 3) | TFT, LSTM, Chronos-2 | Mean of last 4 weeks, TimesFM 3.0, Chronos-2 |
| WAPE, company total | 11.1% | 11.7% |
| WAPE, all 37 series | 17.5% | 16.6% |
| P10-P90 coverage | 90% | 86% |

| WAPE by method | Champion forecast vs actual |
|---|---|
| ![WAPE](reports/figures/14_sales_forecast_wape.png) | ![Forecast](reports/figures/15_sales_forecast_total.png) |

**Why pretrained models for sales but not for delays?**

- **Sales:** each series has only 85 points, so pretrained models bring seasonality and trend patterns ready-made.
- **Delays:** the delay problem has about 96,000 orders with rich Olist-specific features, enough to train a better model from scratch.

**Black Friday stress test.** A replay of Nov-Dec 2017 forecast R$ 190,141 against an actual R$ 472,613.

- One-off peaks need a business-planned uplift on top of the statistical forecast.

## 5. Power BI dashboards

`powerbi/olist_dashboard.pbip` is a Power BI Project.

- **Format:** report pages as JSON (PBIR) and the semantic model as TMDL. A `.pbix` copy is kept locally for sharing.
- **Data:** `powerbi/prepare_powerbi_data.py` exports eleven Parquet tables.
- **Loading:** they load through one `DataFolder` parameter.
- **Generated by code:** `powerbi/build_pages.py` generates the Delivery page and part of the Sales page.

**Sales & Forecast**

- KPI cards for revenue, GMV, orders, AOV, repeat rate and review.
- Next-week GMV forecast.
- Actual vs forecast with the P10-P90 band.
- GMV and AOV by state.
- Top categories.
- Payment type by installments.
- Day x hour heatmap.
- Top-15 sellers scorecard.

![Sales & Forecast](docs/images/powerbi_sales.png)

**Delivery & Delay Risk**

- Delivery KPIs: on-time 93.2%, late rate 6.8%, and 525 at-risk open orders.
- Monthly delivery vs promise.
- Root causes of predicted delays from SHAP.
- Distance vs delivery days.
- Reviews by delivery status.
- Same-state vs inter-state comparison.
- Route risk matrix.

![Delivery & Delay Risk](docs/images/powerbi_delivery.png)

Revenue definitions:

- **Total GMV:** product price plus freight, R$ 15,735,527.
- **Total Revenue:** product price only, about R$ 13M.
- Canceled and unavailable orders are excluded from both (`revenue_counted = 1`).

## 6. AI agent (Olist AI Analyst)

`agent/` is a fully local assistant: no data leaves the machine. See [`agent/README.md`](agent/README.md) for details.

- **Model:** Gemma 4 26B through Ollama.
  - Each step returns JSON `{thought, action, args}` constrained by a JSON schema (structured outputs).
  - A second streamed call writes the answer from the tool results only.
- **9 tools:**
  - `get_kpis`, `get_sales_forecast`, `get_model_performance`, `get_order_delay`, `list_at_risk_orders`
  - `search_docs`, `search_reviews`
  - `get_schema`, `run_sql`
- **RAG:**
  - Uses `bge-m3` multilingual embeddings over the project documentation, every Power BI page and DAX measure (read from the PBIP files), and 39,969 Portuguese review comments filtered by state, stars, delivery status and category.
  - Document search is hybrid (semantic + keyword, reciprocal rank fusion).
- **Safety:**
  - SQLite is opened read-only.
  - Each query is limited to one SELECT statement, 200 rows and a 15-second timeout.

| Arabic KPI question with agent steps | Review search on undelivered orders |
|---|---|
| ![Agent KPI answer](docs/images/agent_kpis.png) | ![Agent reviews answer](docs/images/agent_reviews.png) |

**Evaluation.** `python -m agent.eval_agent --runs 3` asks 11 reference questions in Arabic and English.

- **Coverage:** one question per tool, plus an out-of-scope question.
- **Checking:** each answer is checked against values computed from the database.
- **Result:** **33 / 33**, saved to `reports/agent_eval.csv`.

## Project structure

```
.
├── config.yaml                 # paths, cleaning rules, date ranges, model and agent settings
├── run_pipeline.py             # runs the full data pipeline
├── pipeline/                   # ingest, validate, clean, transform, imbalance, load
├── notebooks/
│   ├── 01_data_pipeline.ipynb
│   ├── 02_eda.ipynb
│   ├── 03b_delay_improvements.ipynb
│   └── 04_sales_forecast.ipynb
├── reports/                    # validation report, metrics, experiments, EDA findings, figures, agent evaluation
├── powerbi/
│   ├── olist_dashboard.pbip    # Power BI project (open in Power BI Desktop)
│   ├── olist_dashboard.Report/
│   ├── olist_dashboard.SemanticModel/
│   ├── prepare_powerbi_data.py
│   └── build_pages.py
├── agent/                      # tools, agent loop, knowledge base, Streamlit app, tests, evaluation
├── docs/images/                # screenshots used in this README
├── requirements.txt
├── start_agent.ps1
└── start_jupyter.ps1
```

`data/`, `models/`, `logs/`, `powerbi/data/` and `agent/index/` are not in the repository. They are rebuilt by the steps below.

## How to reproduce

Tested with Python 3.12 on Windows 11 with an NVIDIA RTX 3060 (12 GB).

```powershell
# 1. Environment (install PyTorch with CUDA first for the deep sales models)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Data: put the 9 Kaggle CSV files in data/raw/  (or use --download with a Kaggle API key)
.\.venv\Scripts\python.exe run_pipeline.py

# 3. Models: run the notebooks in order
#    02_eda -> 03b_delay_improvements -> 04_sales_forecast
.\start_jupyter.ps1

# 4. Power BI data, then open powerbi/olist_dashboard.pbip and set DataFolder to powerbi/data/
.\.venv\Scripts\python.exe powerbi\prepare_powerbi_data.py

# 5. Agent
ollama pull gemma4:26b
ollama pull bge-m3
.\.venv\Scripts\python.exe -m agent.build_knowledge
.\start_agent.ps1

# 6. Tests
.\.venv\Scripts\python.exe -m pytest agent/tests -q      # offline, no model needed
.\.venv\Scripts\python.exe -m agent.eval_agent --runs 3   # with the local model
```

## Limitations and next steps

**Limitations**

- **Historical data:** the data ends in 2018, so "next week" is 2018-08-20. Production use needs a live feed and scheduled retraining.
- **Events after checkout:** carrier strikes, weather and warehouse backlogs are invisible at checkout. This limits alert precision to 17.6%.
- **Small series:** small states and categories are noisier (WAPE around 20%). Use the forecast ranges for them.

**Next steps**

- A `predict_new_order` tool for what-if scenarios in the agent.
- A TabPFN comparison for the delay model.
- A second delay model scored after shipping.
- Multi-week, hierarchical forecasts.

## Tech stack

Python 3.12, pandas, NumPy, PyArrow, SQLite, LightGBM, Optuna, SHAP (LightGBM), PyTorch, neuralforecast, Chronos, TimesFM, Power BI Desktop (PBIP / TMDL / DAX), Ollama (Gemma 4 26B, bge-m3), Streamlit.
