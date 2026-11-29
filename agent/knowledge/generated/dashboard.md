## Power BI page - Sales & Forecast

Dashboard page 'Sales & Forecast' (Power BI file powerbi/olist_dashboard.pbip) contains:
Page title: E-Commerce Sales Performance & ML Revenue Forecast
- clusteredBarChart 'Top 12 Product Categories by Revenue': Category=orders[product_category], Tooltips=_Measures[Total Items Sold], Y=_Measures[Total Revenue]
- slicer: Values=orders[payment_type_grp]
- slicer: Values=dates[year]
- lineClusteredColumnComboChart 'Revenue (GMV) & AOV by Customer State': Category=orders[customer_state_grp], Y=_Measures[Total GMV], Y2=_Measures[AOV]
- slicer: Values=orders[customer_state_grp]
- cardVisual: Data=_Measures[Next Week Revenue]
- cardVisual: Data=_Measures[Total Orders], TrendVisualCategory=dates[week_start]
- lineChart 'Actual vs Forecasted Weekly GMV (P10 - P50 - P90)': Category=sales_forecast_chart[week_start], Y=_Measures[Forecast GMV P50], Y=_Measures[Actual GMV], Y=_Measures[Forecast GMV P10], Y=_Measures[Forecast GMV P90]
- cardVisual: Data=_Measures[Repeat Customer Rate %], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[Total GMV], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[Avg Review], TrendVisualCategory=dates[week_start]
- slicer: Values=dates[is_black_friday]
- cardVisual: Data=_Measures[Total Revenue], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[AOV], TrendVisualCategory=dates[week_start]
- slicer: Values=orders[product_category_grp]
- columnChart 'Payment Type & Installments (1–12)': Category=orders[payment_installments], Series=orders[payment_type_grp], Y=_Measures[Total Orders]
- pivotTable 'Peak Shopping Heatmap - Revenue R$ K (Day of Week vs Hour)': Columns=orders[purchase_hour], Rows=orders[purchase_weekday], Values=_Measures[Revenue (K)]
- tableEx 'Top 15 Sellers Scorecard': Values=orders[seller_code], Values=orders[seller_state], Values=_Measures[Total Revenue], Values=_Measures[Total Orders], Values=_Measures[Avg Review], Values=_Measures[Total Freight]

## Power BI page - Delivery & Delay Risk

Dashboard page 'Delivery & Delay Risk' (Power BI file powerbi/olist_dashboard.pbip) contains:
Page title: Logistics Lead Time & ML Delivery Delay Risk Monitor
- cardVisual: Data=_Measures[On-Time %], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[Late Rate], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[Avg Delivery Days], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[Avg Promised Days], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[Avg Delay Days (Late)], TrendVisualCategory=dates[week_start]
- cardVisual: Data=_Measures[At-Risk Open Orders]
- cardVisual: Data=_Measures[Avg Distance (km)], TrendVisualCategory=dates[week_start]
- lineClusteredColumnComboChart 'Actual Delivery Days vs Promised Days & Late Rate % by Month': Category=dates[year_month], Y=_Measures[Avg Delivery Days], Y=_Measures[Avg Promised Days], Y2=_Measures[Late Rate]
- scatterChart 'Shipping Distance vs Delivery Days (Top 40 routes)': Category=orders[route], Series=orders[same_state], Size=_Measures[Delivered Orders], X=_Measures[Avg Distance (km)], Y=_Measures[Avg Delivery Days]
- clusteredColumnChart 'Customer Review Score by Delivery Status': Category=orders[delivery_status], Y=_Measures[Avg Review]
- clusteredBarChart 'Top Root Causes of Predicted Delays (ML alerts)': Category=orders[main_reason], Tooltips=_Measures[Avg Predicted Delay Days], Y=_Measures[At-Risk Orders]
- tableEx 'State-to-State Route & Risk Matrix (Top 20 routes)': Values=orders[route], Values=_Measures[Delivered Orders], Values=_Measures[Avg Distance (km)], Values=_Measures[Avg Delivery Days], Values=_Measures[Late Rate], Values=_Measures[At-Risk Orders]
- hundredPercentStackedBarChart 'Intra-State vs Inter-State Delivery Performance': Category=orders[same_state], Series=orders[delivery_status], Y=_Measures[Delivered Orders]
- slicer: Values=orders[at_risk]
- slicer: Values=orders[same_state]
- slicer: Values=orders[seller_state_grp]
- slicer: Values=orders[order_status]

## Power BI measures - Overview

DAX measures in folder 'Overview' (table _Measures, data from powerbi/data parquet files; orders[revenue_counted]=1 excludes canceled/unavailable, orders[delivered]=1 means delivered with valid dates):
- Revenue = CALCULATE(SUM(orders[order_value]), orders[revenue_counted] = 1)  (format R$ #,0)
- Orders = CALCULATE(COUNTROWS(orders), orders[revenue_counted] = 1)  (format #,0)
- Avg Order Value = DIVIDE([Revenue], [Orders])  (format R$ #,0)
- Avg Review = AVERAGE(orders[review_score])  (format 0.00)

## Power BI measures - Delivery

DAX measures in folder 'Delivery' (table _Measures, data from powerbi/data parquet files; orders[revenue_counted]=1 excludes canceled/unavailable, orders[delivered]=1 means delivered with valid dates):
- Delivered Orders = CALCULATE(COUNTROWS(orders), orders[delivered] = 1)  (format #,0)
- On-Time % = DIVIDE(CALCULATE(COUNTROWS(orders), orders[delivered] = 1, orders[is_late] = 0), [Delivered Orders])  (format 0.0%)
- Late Rate = DIVIDE(CALCULATE(COUNTROWS(orders), orders[delivered] = 1, orders[is_late] = 1), [Delivered Orders])  (format 0.0%)
- Avg Delay Days = CALCULATE(AVERAGE(orders[delay_days]), orders[delivered] = 1)  (format 0.0)
- Avg Delivery Days = CALCULATE(AVERAGE(orders[delivery_days]), orders[delivered] = 1)  (format 0.0)
- Late Orders = CALCULATE(COUNTROWS(orders), orders[delivered] = 1, orders[is_late] = 1)  (format #,0)
- Avg Promised Days = CALCULATE(AVERAGE(orders[promised_days]), orders[delivered] = 1)  (format 0.0)
- Avg Delay Days (Late) = CALCULATE(AVERAGE(orders[delay_days]), orders[delivered] = 1, orders[is_late] = 1)  (format 0.0)
- Avg Approval Hours = AVERAGE(orders[approval_hours])  (format 0.0)
- Avg Distance (km) = CALCULATE(AVERAGE(orders[distance_km]), orders[delivered] = 1)  (format #,0)

## Power BI measures - Forecast

DAX measures in folder 'Forecast' (table _Measures, data from powerbi/data parquet files; orders[revenue_counted]=1 excludes canceled/unavailable, orders[delivered]=1 means delivered with valid dates):
- Next Week Revenue = CALCULATE(SUM(next_week_forecast[p50]), next_week_forecast[level] = "total", next_week_forecast[metric] = "Revenue")  (format R$ #,0)
- Next Week Orders = CALCULATE(SUM(next_week_forecast[p50]), next_week_forecast[level] = "total", next_week_forecast[metric] = "Orders")  (format #,0)
- Next Week Range = VAR lo = CALCULATE(SUM(next_week_forecast[p10]), next_week_forecast[level] = "total", next_week_forecast[metric] = "Revenue") VAR hi = CALCULATE(SUM(next_week_forecast[p90]), next_week_forecast[level] = "total", next_week_forecast[metric] = "Revenue") RETURN "P10-P90: R$ " & FORMAT(lo, "#,0") & " - " & FORMAT(hi, "#,0")
- Forecast GMV P50 = CALCULATE(SUM(sales_forecast_chart[forecast_p50]), sales_forecast_chart[level] = "total", sales_forecast_chart[metric] = "Revenue")  (format R$ #,0)
- Forecast GMV P10 = CALCULATE(SUM(sales_forecast_chart[forecast_p10]), sales_forecast_chart[level] = "total", sales_forecast_chart[metric] = "Revenue")  (format R$ #,0)
- Forecast GMV P90 = CALCULATE(SUM(sales_forecast_chart[forecast_p90]), sales_forecast_chart[level] = "total", sales_forecast_chart[metric] = "Revenue")  (format R$ #,0)
- Actual GMV = CALCULATE(SUM(sales_forecast_chart[actual]), sales_forecast_chart[level] = "total", sales_forecast_chart[metric] = "Revenue")  (format R$ #,0)

## Power BI measures - Sales

DAX measures in folder 'Sales' (table _Measures, data from powerbi/data parquet files; orders[revenue_counted]=1 excludes canceled/unavailable, orders[delivered]=1 means delivered with valid dates):
- Freight Share = DIVIDE([Total Freight], [Revenue])  (format 0.0%)
- Total Revenue = CALCULATE(SUM(orders[items_price]), orders[revenue_counted] = 1)  (format R$ #,0)
- Total GMV = [Revenue]  (format R$ #,0)
- Total Freight = CALCULATE(SUM(orders[freight_value]), orders[revenue_counted] = 1)  (format R$ #,0)
- Total Orders = [Orders]  (format #,0)
- Total Items Sold = CALCULATE(SUM(orders[n_items]), orders[revenue_counted] = 1)  (format #,0)
- AOV = [Avg Order Value]  (format R$ #,0.00)
- Repeat Customer Rate % = VAR cust = CALCULATETABLE(VALUES(orders[customer_unique_id]), orders[revenue_counted] = 1) VAR repeaters = COUNTROWS(FILTER(cust, CALCULATE(COUNTROWS(orders), orders[revenue_counted] = 1) > 1)) RETURN DIVIDE(repeaters, COUNTROWS(cust), 0)  (format 0.0%)
- Revenue (K) = DIVIDE([Total Revenue], 1000)  (format #,0)

## Power BI measures - Delay Model

DAX measures in folder 'Delay Model' (table _Measures, data from powerbi/data parquet files; orders[revenue_counted]=1 excludes canceled/unavailable, orders[delivered]=1 means delivered with valid dates):
- At-Risk Orders = CALCULATE(COUNTROWS(orders), orders[at_risk] = 1)  (format #,0)
- High-Risk Orders (P90) = CALCULATE(COUNTROWS(orders), orders[at_risk_p90] = 1)  (format #,0)
- At-Risk % = DIVIDE([At-Risk Orders], CALCULATE(COUNTROWS(orders), NOT ISBLANK(orders[at_risk])))  (format 0.0%)
- Avg Predicted Delay Days = AVERAGE(orders[delay_days_pred])  (format 0.0)
- At-Risk Open Orders = CALCULATE(COUNTROWS(orders), orders[at_risk] = 1, orders[delivered] = 0)  (format #,0)
