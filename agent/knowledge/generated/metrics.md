## Delay model vs baselines (backtest MAE in days)

Lower MAE is better. better_than_olist = improvement vs the Olist estimate.
| model                       | type      |   mae_days |   better_than_olist |
|:----------------------------|:----------|-----------:|--------------------:|
| Olist estimate              | Baseline  |     12.909 |               0.000 |
| Olist estimate - avg margin | Baseline  |      7.235 |               0.440 |
| Same number for every order | Baseline  |      6.362 |               0.507 |
| Median per customer state   | Baseline  |      5.606 |               0.566 |
| LightGBM v1 (03)            | Our model |      4.888 |               0.621 |
| LightGBM v2 – final (03b)   | Our model |      4.780 |               0.630 |

## Delay alerts by month: old rule vs new adaptive rule

flagged = share of orders flagged; recall = share of late orders that were flagged.
| month   |   orders |   late_rate |   flagged_old_rule |   flagged_new_rule |   recall_old_rule |   recall_new_rule |
|:--------|---------:|------------:|-------------------:|-------------------:|------------------:|------------------:|
| 2018-01 | 7069.000 |       0.057 |              0.035 |              0.130 |             0.112 |             0.256 |
| 2018-02 | 6555.000 |       0.141 |              0.067 |              0.205 |             0.188 |             0.417 |
| 2018-03 | 7003.000 |       0.190 |              0.193 |              0.200 |             0.370 |             0.382 |
| 2018-04 | 6798.000 |       0.045 |              0.131 |              0.107 |             0.464 |             0.386 |
| 2018-05 | 6749.000 |       0.066 |              0.199 |              0.198 |             0.438 |             0.445 |
| 2018-06 | 6096.000 |       0.012 |              0.075 |              0.133 |             0.394 |             0.493 |
| 2018-07 | 6156.000 |       0.034 |              0.277 |              0.247 |             0.606 |             0.534 |
| 2018-08 | 6351.000 |       0.062 |              0.532 |              0.182 |             0.863 |             0.420 |

## Sales forecast models compared (n_orders, 12 test weeks)

WAPE lower is better; chosen = champion model selected on calibration weeks.
| model                |   WAPE total |   WAPE state |   WAPE category |   WAPE all series |   MASE |   P10-P90 coverage | chosen   |
|:---------------------|-------------:|-------------:|----------------:|------------------:|-------:|-------------------:|:---------|
| LightGBM             |        0.142 |        0.184 |           0.207 |             0.178 |  1.121 |              0.849 | False    |
| Naive (last week)    |        0.131 |        0.184 |           0.210 |             0.175 |  1.180 |              0.881 | False    |
| Mean of last 4 weeks |        0.190 |        0.223 |           0.244 |             0.219 |  1.329 |              0.858 | False    |
| Combination          |        0.127 |        0.173 |           0.201 |             0.167 |  1.081 |              0.863 | False    |
| Chronos-2            |        0.124 |        0.168 |           0.202 |             0.164 |  1.074 |              0.872 | False    |
| TimesFM 3.0          |        0.129 |        0.170 |           0.204 |             0.168 |  1.075 |              0.854 | False    |
| N-HiTS               |        0.143 |        0.199 |           0.253 |             0.198 |  1.430 |              0.876 | False    |
| N-BEATS              |        0.134 |        0.170 |           0.221 |             0.175 |  1.294 |              0.881 | False    |
| TFT                  |        0.184 |        0.199 |           0.207 |             0.197 |  1.152 |              0.858 | False    |
| LSTM                 |        0.143 |        0.176 |           0.206 |             0.175 |  1.113 |              0.860 | False    |
| Combination (top 3)  |        0.117 |        0.174 |           0.206 |             0.166 |  1.090 |              0.858 | True     |

## Sales forecast models compared (revenue, 12 test weeks)

WAPE lower is better; chosen = champion model selected on calibration weeks.
| model                |   WAPE total |   WAPE state |   WAPE category |   WAPE all series |   MASE |   P10-P90 coverage | chosen   |
|:---------------------|-------------:|-------------:|----------------:|------------------:|-------:|-------------------:|:---------|
| LightGBM             |        0.141 |        0.225 |           0.226 |             0.197 |  1.121 |              0.874 | False    |
| Naive (last week)    |        0.120 |        0.227 |           0.250 |             0.199 |  1.263 |              0.885 | False    |
| Mean of last 4 weeks |        0.170 |        0.238 |           0.242 |             0.217 |  1.225 |              0.860 | False    |
| Combination          |        0.122 |        0.212 |           0.219 |             0.184 |  1.101 |              0.894 | False    |
| Chronos-2            |        0.085 |        0.193 |           0.217 |             0.165 |  1.054 |              0.903 | False    |
| TimesFM 3.0          |        0.098 |        0.199 |           0.221 |             0.173 |  1.064 |              0.912 | False    |
| N-HiTS               |        0.202 |        0.270 |           0.312 |             0.261 |  1.496 |              0.869 | False    |
| N-BEATS              |        0.190 |        0.292 |           0.291 |             0.258 |  1.429 |              0.858 | False    |
| TFT                  |        0.132 |        0.196 |           0.222 |             0.183 |  1.081 |              0.903 | False    |
| LSTM                 |        0.140 |        0.206 |           0.224 |             0.190 |  1.102 |              0.887 | False    |
| Combination (top 3)  |        0.111 |        0.196 |           0.216 |             0.175 |  1.061 |              0.901 | True     |

## Delay model experiments (feature and tuning tests)

Intermediate development experiments on folds 1-3 and a holdout. These are NOT the final reported accuracy; the final model has backtest MAE 4.78 days vs 12.91 for the Olist estimate (see 'Delay model evaluation').
| experiment           |   MAE |   recall@15% |   precision@15% |   recall |   precision |   flagged % |   P90 coverage |   MAE vs E0 % | folds       |
|:---------------------|------:|-------------:|----------------:|---------:|------------:|------------:|---------------:|--------------:|:------------|
| E0 current model     | 5.399 |        0.342 |           0.197 |    0.329 |       0.202 |       0.140 |          0.848 |         0.000 | 1-3         |
| E1 + route           | 5.400 |        0.368 |           0.212 |    0.354 |       0.217 |       0.141 |          0.848 |         0.029 | 1-3         |
| E1 + region          | 5.409 |        0.334 |           0.193 |    0.362 |       0.187 |       0.167 |          0.851 |         0.202 | 1-3         |
| E1 + seller_handling | 5.327 |        0.364 |           0.209 |    0.317 |       0.220 |       0.124 |          0.841 |        -1.327 | 1-3         |
| E1 + seller_30d      | 5.397 |        0.349 |           0.201 |    0.324 |       0.205 |       0.137 |          0.848 |        -0.023 | 1-3         |
| E1 + freight_per_km  | 5.390 |        0.345 |           0.199 |    0.339 |       0.203 |       0.144 |          0.850 |        -0.150 | 1-3         |
| E3 tuned LightGBM    | 5.305 |        0.360 |           0.207 |    0.318 |       0.221 |       0.124 |          0.845 |        -1.739 | 1-3         |
| E4 + recency weights | 5.313 |        0.356 |           0.205 |    0.297 |       0.216 |       0.119 |          0.843 |        -1.591 | 1-3         |
| E4 + log target      | 5.301 |        0.365 |           0.210 |    0.309 |       0.227 |       0.117 |          0.844 |        -1.802 | 1-3         |
| E0 current model     | 3.244 |        0.336 |           0.108 |    0.742 |       0.087 |       0.410 |          0.943 |       nan     | 4 (holdout) |
| E4 + log target      | 3.102 |        0.379 |           0.122 |    0.774 |       0.091 |       0.406 |          0.953 |       nan     | 4 (holdout) |
