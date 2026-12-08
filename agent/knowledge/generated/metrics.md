## Delay model vs baselines (backtest MAE in days)

Lower MAE is better. better_than_olist = improvement vs the Olist estimate.
| model                       | type      |   mae_days |   better_than_olist |
|:----------------------------|:----------|-----------:|--------------------:|
| Olist estimate              | Baseline  |     12.909 |               0.000 |
| Olist estimate - avg margin | Baseline  |      7.231 |               0.440 |
| Same number for every order | Baseline  |      6.362 |               0.507 |
| Median per customer state   | Baseline  |      5.529 |               0.572 |
| LightGBM v2 – final (03b)   | Our model |      4.780 |               0.630 |

## Delay alerts by month: old rule vs new adaptive rule

flagged = share of orders flagged; recall = share of late orders that were flagged.
| month   |   orders |   late_rate |   flagged_old_rule |   flagged_new_rule |   recall_old_rule |   recall_new_rule |
|:--------|---------:|------------:|-------------------:|-------------------:|------------------:|------------------:|
| 2018-01 | 7069.000 |       0.057 |              0.029 |              0.127 |             0.089 |             0.256 |
| 2018-02 | 6555.000 |       0.141 |              0.061 |              0.205 |             0.181 |             0.410 |
| 2018-03 | 7003.000 |       0.190 |              0.182 |              0.199 |             0.348 |             0.371 |
| 2018-04 | 6798.000 |       0.045 |              0.123 |              0.107 |             0.425 |             0.389 |
| 2018-05 | 6749.000 |       0.066 |              0.208 |              0.203 |             0.483 |             0.461 |
| 2018-06 | 6096.000 |       0.012 |              0.076 |              0.131 |             0.380 |             0.493 |
| 2018-07 | 6156.000 |       0.034 |              0.297 |              0.253 |             0.630 |             0.562 |
| 2018-08 | 6351.000 |       0.062 |              0.564 |              0.183 |             0.883 |             0.440 |

## Sales forecast models compared (revenue, 12 test weeks)

WAPE lower is better; chosen = 1 is the model the system uses.
| model                |   WAPE total |   WAPE state |   WAPE category |   WAPE all series |   MASE |   P10-P90 coverage | chosen   |
|:---------------------|-------------:|-------------:|----------------:|------------------:|-------:|-------------------:|:---------|
| LightGBM             |        0.141 |        0.225 |           0.226 |             0.197 |  1.121 |              0.874 | False    |
| Naive (last week)    |        0.120 |        0.227 |           0.250 |             0.199 |  1.263 |              0.885 | False    |
| Mean of last 4 weeks |        0.170 |        0.238 |           0.242 |             0.217 |  1.225 |              0.860 | False    |
| Combination          |        0.122 |        0.212 |           0.219 |             0.184 |  1.101 |              0.894 | False    |
| Chronos-2            |        0.085 |        0.193 |           0.217 |             0.165 |  1.054 |              0.903 | True     |
| TimesFM 3.0          |        0.098 |        0.199 |           0.221 |             0.173 |  1.064 |              0.912 | False    |
| N-HiTS               |        0.202 |        0.270 |           0.312 |             0.261 |  1.496 |              0.869 | False    |
| N-BEATS              |        0.190 |        0.292 |           0.291 |             0.258 |  1.429 |              0.858 | False    |
| TFT                  |        0.132 |        0.196 |           0.222 |             0.183 |  1.081 |              0.903 | False    |
| LSTM                 |        0.140 |        0.206 |           0.224 |             0.190 |  1.102 |              0.887 | False    |
| Combination (top 3)  |        0.111 |        0.196 |           0.216 |             0.175 |  1.061 |              0.901 | False    |

## Delay model experiments (feature and tuning tests)

Intermediate development experiments on folds 1-3 and a holdout. These are NOT the final reported accuracy; the final model has backtest MAE 4.78 days vs 12.91 for the Olist estimate (see 'Delay model evaluation').
| experiment           |   MAE |   recall@15% |   precision@15% |   recall |   precision |   flagged % |   P90 coverage |   MAE vs E0 % | folds       |
|:---------------------|------:|-------------:|----------------:|---------:|------------:|------------:|---------------:|--------------:|:------------|
| E0 current model     | 5.402 |        0.341 |           0.196 |    0.324 |       0.201 |       0.139 |          0.846 |         0.000 | 1-3         |
| E1 + route           | 5.413 |        0.357 |           0.206 |    0.336 |       0.211 |       0.138 |          0.846 |         0.212 | 1-3         |
| E1 + region          | 5.412 |        0.336 |           0.194 |    0.362 |       0.183 |       0.171 |          0.853 |         0.193 | 1-3         |
| E1 + seller_handling | 5.337 |        0.359 |           0.207 |    0.311 |       0.217 |       0.124 |          0.839 |        -1.212 | 1-3         |
| E1 + seller_30d      | 5.412 |        0.336 |           0.194 |    0.306 |       0.203 |       0.131 |          0.845 |         0.180 | 1-3         |
| E1 + freight_per_km  | 5.395 |        0.343 |           0.197 |    0.331 |       0.201 |       0.143 |          0.847 |        -0.130 | 1-3         |
| E3 tuned LightGBM    | 5.307 |        0.352 |           0.202 |    0.313 |       0.213 |       0.127 |          0.844 |        -1.760 | 1-3         |
| E4 + recency weights | 5.315 |        0.345 |           0.199 |    0.282 |       0.219 |       0.111 |          0.838 |        -1.611 | 1-3         |
| E4 + log target      | 5.299 |        0.359 |           0.207 |    0.298 |       0.226 |       0.114 |          0.841 |        -1.909 | 1-3         |
| E0 current model     | 3.282 |        0.344 |           0.110 |    0.737 |       0.087 |       0.407 |          0.942 |       nan     | 4 (holdout) |
| E4 + log target      | 3.110 |        0.396 |           0.127 |    0.795 |       0.088 |       0.433 |          0.955 |       nan     | 4 (holdout) |
