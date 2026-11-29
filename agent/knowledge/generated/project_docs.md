## Project goal

This capstone uses the public Olist Brazilian e-commerce dataset (orders from September 2016 to October 2018) to answer two business questions: (1) how many days late or early will an order arrive (delivery delay prediction), and (2) how much revenue and how many orders to expect next week (sales forecast) for the whole company, each customer state and each product category. The project has four parts: a data engineering pipeline, Power BI dashboards, machine learning models, and this AI agent.

## Data and pipeline

The pipeline (run_pipeline.py with the modules in pipeline/) ingests the 9 raw Olist CSV files, validates them, cleans them and builds a star schema in SQLite (data/processed/olist.db) plus parquet copies. Tables: dim_customer, dim_seller, dim_product, dim_date, fact_orders, fact_order_items, fact_payments, fact_reviews, sales_weekly, and the model outputs delay_predictions, delay_backtest_metrics, delay_experiments, sales_forecast, sales_forecast_metrics. Geolocation is averaged per zip code prefix and points outside Brazil are dropped. delay_days is computed from dates only: delivered date minus Olist estimated date (negative = early). Weeks start on Monday. dim_date has Brazilian holidays and a Black Friday flag.

## Key business numbers

There are 99,441 orders. 98,199 orders count toward revenue (all statuses except canceled and unavailable). Revenue (GMV, products plus freight) is R$ 15,735,527; product revenue is R$ 13,494,401 and freight R$ 2,241,126 (freight share 14.2%). Average order value is about R$ 160. Average review score is 4.09. Only about 3.0% of customers ordered more than once. Delivered orders: 93.2% arrive on or before the Olist estimated date, 6.8% are late. Olist promises 24.4 days on average while orders arrive in 12.5 days; late orders are on average 10.6 days late.

## EDA findings

Late rate varies a lot by state: 21.4% in Alagoas (AL) vs 4.0% in Parana (PR). Orders shipped 2000+ km are late 12.0% of the time vs 4.4% for 0-100 km. Delay hurts satisfaction strongly: average review 4.29 for early orders, 4.03 on time, 2.27 for late orders; 1-star share is 7% for on-time orders and 54% for late orders. Category matters less than geography (late rate 5.1% to 8.1% across top categories). Sales peak at Black Friday: the week of 2017-11-20 reached R$ 472,613, 2.8 times the median week. Peak months hold 21.6% of orders but 48.3% of late orders.

## Delivery delay model

Target: delay_days (actual delivery date minus estimated date), predicted as a distribution with two quantiles: P50 (most likely) and P90 (pessimistic, 90% of orders arrive before it). Model: LightGBM quantile regression on a log-transformed target, tuned with Optuna, 33 features (states, category, payment type, promised days, distance, same state, coordinates, items, price, freight, weight, volume, installments, purchase weekday and hour, holidays, Black Friday week, and leak-free history features such as seller previous orders, seller average delivery days, seller late rate, seller handling days, state late rate and average days over the previous 14 days, and the 7-day vs 28-day order load). History features only use orders delivered before the purchase time (merge_asof with allow_exact_matches=False), so there is no leakage. The P90 is calibrated with a conformal shift learned on a random 20% holdout. Each prediction has up to three reasons (reason_1..3) from SHAP contributions (LightGBM pred_contrib).

## Delay model evaluation

Backtest with 4 time folds in 2018 (Jan-Feb, Mar-Apr, May-Jun, Jul-Aug); each fold trains only on orders delivered before the fold starts. Mean absolute error is 4.78 days vs 12.91 days for the Olist estimate (63% better). Per fold MAE: 6.15, 5.53, 4.16, 3.10 days. The P90 covers 87.1% of actual delivery times. 51.3% of predictions are within 3 days and the median error is 2.9 days. Simple baselines: Olist estimate minus its average margin 7.24, same number for every order 6.36, median per customer state 5.61.

## Delay alert rule (at_risk)

An order is flagged at_risk = 1 when its pessimistic margin (P90 delivery days minus promised days) is above the 85th percentile of that margin over orders placed in the previous 28 days (at least 200 orders). This adaptive threshold keeps the alert volume stable across seasons. The older rule (at_risk_p90: P90 later than the promised date) is kept for comparison; it flagged 3.5% of orders in January 2018 but 53.2% in August 2018, which is why it was replaced. There are 525 open (not yet delivered) orders currently flagged at risk.

## Sales forecast

Weekly revenue and order counts for 37 series: total, the 12 largest customer states plus Other, and the 22 largest categories plus Other. Training window: 2017-01-02 to 2018-08-13 (85 weeks); the forecast is for the week of 2018-08-20. 11 methods were compared: Naive (last week), Mean of last 4 weeks, global LightGBM (target scaled by the 8-week mean), Combination, Chronos-2, TimesFM 3.0, N-HiTS, N-BEATS, TFT, LSTM, and Combination (top 3). The champion is chosen on 12 calibration weeks and scored on the last 12 test weeks. Chosen model for both metrics: Combination (top 3) - the average of the 3 best methods (revenue: TFT, LSTM, Chronos-2; orders: Mean of last 4 weeks, TimesFM 3.0, Chronos-2). Revenue test results: WAPE 11.1% on the total, 17.5% across all series, P10-P90 coverage 90%. Chronos-2 alone had the best all-series WAPE (16.5%). Ranges: P10/P90 = P50 plus/minus z times max(std of the last 8 weeks, 5% of P50). State forecasts add up to the total. Next week (2018-08-20) total revenue forecast P50 is about R$ 275,728.

## Glossary

P50: median prediction (half of outcomes below). P90: 90th percentile, a pessimistic bound. MAE: mean absolute error in days. WAPE: weighted absolute percentage error = sum of absolute errors / sum of actuals (lower is better). MASE: error relative to a naive last-week forecast (below 1 beats naive). Coverage: share of actual values that fall inside the P10-P90 range (target 80-90%). Conformal calibration: shifting a quantile so its empirical coverage matches the target on held-out data. GMV: gross merchandise value, products plus freight. Revenue counted: orders that are not canceled or unavailable.

## Limitations

The data ends in October 2018, so "next week" means the week of 2018-08-20, not today. Very recent orders may still be open (about 1% in July-August 2018). Review comments are in Portuguese and only about 40% of reviews have a written comment. Repeat customers are rare, so customer-level modelling is limited. Sales for small states and categories are noisy, which explains the higher WAPE at those levels.
