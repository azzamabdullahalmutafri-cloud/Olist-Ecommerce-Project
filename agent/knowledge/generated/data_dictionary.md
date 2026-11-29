## Data dictionary - delay_backtest_metrics

Table delay_backtest_metrics: Per-fold backtest metrics of the delay models and baselines.
  - fold
  - model
  - orders
  - MAE (days)
  - experiment
  - recall
  - precision
  - flagged %
  - P90 coverage

## Data dictionary - delay_experiments

Table delay_experiments: Feature/tuning experiments for the delay model.
  - experiment
  - MAE
  - recall@15%
  - precision@15%
  - recall
  - precision
  - flagged %
  - P90 coverage
  - seconds
  - MAE vs E0 %
  - folds

## Data dictionary - delay_predictions

Table delay_predictions: Delay model output for every order: split = backtest (out-of-time), in_sample or open (not delivered yet).
  - order_id
  - order_status
  - purchase_date
  - estimated_date
  - eta_p50: predicted delivery dates
  - eta_p90: predicted delivery dates
  - delivery_days_p50: predicted days to deliver
  - delivery_days_p90: predicted days to deliver
  - delay_days_pred: predicted delay (P50); negative = early
  - delay_days_p90: pessimistic delay
  - at_risk: 1 = alert (adaptive rule)
  - reason_1: top SHAP reasons with their effect
  - reason_2: top SHAP reasons with their effect
  - reason_3: top SHAP reasons with their effect
  - actual_delivery_days: real values if delivered
  - actual_delay_days: real values if delivered
  - split
  - model_variant
  - at_risk_p90: 1 = old rule (P90 after promised date)
  - alert_threshold

## Data dictionary - dim_customer

Table dim_customer: Customers with averaged zip-code coordinates.
  - customer_id
  - customer_unique_id
  - customer_zip_code_prefix
  - customer_city
  - customer_state
  - customer_lat
  - customer_lng

## Data dictionary - dim_date

Table dim_date: Calendar 2016-2018 with Brazilian holidays and Black Friday flag; week_start is Monday.
  - date
  - year
  - quarter
  - month
  - month_name
  - day_of_week
  - day_name
  - is_weekend
  - week_start
  - year_month
  - holiday_name
  - is_holiday
  - is_black_friday

## Data dictionary - dim_product

Table dim_product: Products with English and Portuguese category and dimensions.
  - product_id
  - product_category
  - product_category_pt
  - product_weight_g
  - product_length_cm
  - product_height_cm
  - product_width_cm
  - product_volume_cm3
  - product_photos_qty
  - product_name_length
  - product_description_length
  - dims_imputed: 1 if weight/dimensions were imputed

## Data dictionary - dim_seller

Table dim_seller: Sellers with averaged zip-code coordinates.
  - seller_id
  - seller_zip_code_prefix
  - seller_city
  - seller_state
  - seller_lat
  - seller_lng

## Data dictionary - fact_order_items

Table fact_order_items: One row per item in an order.
  - order_id
  - order_item_id
  - product_id
  - seller_id
  - shipping_limit_date: date the seller must hand the item to the carrier
  - price: item price (R$)
  - freight_value: item freight
  - product_category
  - product_weight_g
  - product_volume_cm3
  - customer_id
  - order_status
  - order_purchase_timestamp
  - customer_state
  - seller_state
  - item_revenue: price + freight
  - purchase_date

## Data dictionary - fact_orders

Table fact_orders: One row per order with customer, seller, payment, review and delivery fields.
  - order_id: order key
  - customer_id
  - order_status: delivered, shipped, canceled, unavailable, invoiced, processing, created, approved
  - order_purchase_timestamp: purchase date and time
  - order_approved_at
  - order_delivered_carrier_date
  - order_delivered_customer_date: actual delivery date
  - order_estimated_delivery_date: date promised by Olist
  - n_items
  - n_products
  - n_sellers
  - items_price: sum of item prices (R$)
  - freight_value: sum of freight (R$)
  - total_weight_g
  - total_volume_cm3
  - main_product_id
  - seller_id
  - product_category: English category of the main product
  - payment_value
  - payment_installments: number of installments
  - n_payments
  - payment_type: main payment type (credit_card, boleto, voucher, debit_card)
  - review_score: 1-5 stars
  - customer_unique_id: real customer id (customer_id changes per order)
  - customer_state: 2-letter state code
  - customer_city
  - customer_lat
  - customer_lng
  - seller_state: 2-letter state code of the main seller
  - seller_city
  - seller_lat
  - seller_lng
  - order_value: items_price + freight_value (GMV, R$)
  - distance_km: seller to customer distance
  - same_state: 1 if seller and customer in same state
  - purchase_date: purchase date (YYYY-MM-DD)
  - purchase_year
  - purchase_month
  - purchase_dow: 0=Monday
  - purchase_hour: 0-23
  - promised_days: days from purchase to estimated date
  - delivery_days: days from purchase to delivery
  - delay_days: delivered minus estimated date in days; negative = early, positive = late
  - approval_hours: hours from purchase to payment approval
  - is_delivered: 1 if delivered
  - is_late: 1 if delay_days > 0
  - in_delay_training: 1 if delivered with valid dates
  - customer_state_grp: top values, rest grouped as Other
  - seller_state_grp: top values, rest grouped as Other
  - product_category_grp: top values, rest grouped as Other
  - payment_type_grp: top values, rest grouped as Other

## Data dictionary - fact_payments

Table fact_payments: One row per payment of an order.
  - order_id
  - payment_sequential: payment number
  - payment_type
  - payment_installments
  - payment_value: amount (R$)

## Data dictionary - fact_reviews

Table fact_reviews: Customer reviews; comments are in Portuguese.
  - review_id
  - order_id
  - review_score
  - review_comment_title: optional title
  - review_comment_message: optional comment text
  - review_creation_date: date the survey was sent
  - review_answer_timestamp

## Data dictionary - sales_forecast

Table sales_forecast: Forecasts of every sales model: split = backtest, black_friday_backtest or forecast; is_chosen = 1 for the champion model.
  - week_start
  - level
  - key
  - metric: revenue or n_orders
  - model
  - is_chosen
  - split
  - actual: actual value when known
  - p10: forecast quantiles
  - p50: forecast quantiles
  - p90: forecast quantiles

## Data dictionary - sales_forecast_metrics

Table sales_forecast_metrics: Test-period accuracy (WAPE, MASE, coverage) of every sales model.
  - model
  - WAPE total
  - WAPE state
  - WAPE category
  - WAPE all series
  - MASE
  - P10-P90 coverage
  - metric
  - chosen

## Data dictionary - sales_weekly

Table sales_weekly: Weekly revenue and orders per level (total/state/category) and key.
  - week_start
  - level: total, state or category
  - key: ALL for total, state code or category name
  - revenue
  - n_orders
  - n_items
  - avg_order_value
  - week_end
  - n_holidays
  - is_black_friday_week
  - use_for_training: 1 for weeks 2017-01-02 to 2018-08-13
