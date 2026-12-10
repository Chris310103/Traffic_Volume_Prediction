# Traffic Volume Prediction — EECE 5644

Comparing Random Forest (Qiyou) and XGBoost (Bruce) on same-hour traffic volume estimation. Source: Hogue, J. (2019), Metro Interstate Traffic Volume, UCI Machine Learning Repository, [DOI](https://doi.org/10.24432/C5X60B), CC BY 4.0. Derived CSVs are cleaned and feature-engineered adaptations.

## Run order

1. `python -m pip install -r requirements.txt`
2. Start `jupyter notebook` in the project root, open `Data_Preprocessing.ipynb`, and run all cells. It downloads the official dataset if needed. If the download fails, obtain the original `.csv.gz` from https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume and place it in `data/`.
3. Send `outputs/shared_data_for_bruce.zip` to Bruce; extract its contents into his `data/` directory. Do not re-split or re-impute.
4. Open `Random_Forest.ipynb` and `XGBoost.ipynb` and run all cells, then `Comparison.ipynb` for the combined tables and figures.

## Shared experiment contract

- `data/feature_schema.json` specifies exact feature column order. Exclude `date_time` and `traffic_volume` from inputs.
- Split by complete dates; select configurations by validation MAE only; final fits on train + validation, with train-fitted preprocessing fixed. Test once after locking both configurations and ablation rules.
- Rush: Monday–Friday (day_of_week < 5), 07:00–09:00 and 16:00–19:00, half-open intervals (hours 7, 8, 16, 17, 18), including weekday holidays. Off-peak: complement.
- Calendar-only ablation reuses the corresponding algorithm's full-model validation-selected hyperparameters; document this as fixed-setting ablation. Weather categories are multi-hot, learned from training. No scaling, no lagged traffic, no weather forecasts.
- Historical baseline: mean traffic by day_of_week and hour on original train; unseen groups use original train global mean. RF notebook computes it once.
- MAE and RMSE in vehicles/hour, R² dimensionless. Training time is final fit wall-clock seconds, not tuning/inference time; report hardware/software details and avoid attributing cross-machine runtime differences to algorithms.
- Bruce should export `outputs/xgb_metrics.csv`: columns `model,feature_set,subgroup,n_samples,mae,rmse,r2,training_time_seconds`. Model label `XGBoost`; feature_set `calendar_weather` or `calendar_only`; subgroup `all`, `rush`, `off_peak`. Minimum core rows: full features for all three groups; calendar-only for all (optional rush/off-peak rows).
- Bruce should export `outputs/xgb_test_predictions.csv`: `date_time,traffic_volume,is_rush_hour,prediction,prediction_calendar_only`, in the exact same chronological test order. Save validation tuning and selected parameters separately. Report data SHA-256 checksums (from preprocessing summary or computed on the received files) to verify identical inputs.
- Equal tuning budgets: both models tune 60 prespecified configurations per feature set (calendar + weather, and calendar only as a supplementary tuned ablation) by validation MAE, with no test-based choices. RF: `max_depth` {5, 10, 15, 20, None} × `min_samples_leaf` {1, 2, 5, 10} × `max_features` {sqrt, 0.5, 1.0}, 200 trees. XGBoost mirrors that grid with each knob's counterpart: `max_depth` {3, 4, 6, 8, 10} × `min_child_weight` {1, 2, 5, 10} × `colsample_bynode` {0.25, 0.5, 1.0}, with `learning_rate=0.05`, 600 rounds, `subsample=0.8`, objective `reg:squarederror`, random_state=5644, `n_jobs=-1`, CPU, no early stopping. Do not independently change the feature protocol.

## Cleaning decisions

Drop exact duplicate rows; mask invalid weather readings before hour aggregation (temperature outside 200–330 K, cloud cover outside 0–100%). These are conservative study-specific plausibility thresholds, not universal physical limits. The 10 invalid temperatures (0 K, all in training) are left missing rather than imputed; RF and XGBoost both accept NaN inputs. `rain_1h` and `snow_1h` are not used as features: rain amounts were recorded only in some years (none in 2012, 2017 or the validation period) and snow amounts on only 7 days, so a 0 can mean "not recorded". Rain and snow still enter through the weather-category flags. Drop timestamps with conflicting observed target values or no valid target. Aggregate weather numerically by median and categorically by set membership. Propagate holiday labels to the corresponding complete date. Because the dataset writes holiday names only on 00:00 rows, three holidays with data but no 00:00 row are patched explicitly (2013-01-21 and 2016-01-18 MLK Day, 2014-07-04 Independence Day; found by comparison with pandas' `USFederalHolidayCalendar`). Retain observed hours only. Use training medians (for columns other than temperature) and training weather vocabulary. Dataset time is kept in its supplied local-clock representation without timezone conversion. Audit counts, split dates, feature schema, and data checksums are exported.

## Outputs

`outputs/preprocessing_summary.json`, `outputs/split_summary.csv`, `outputs/shared_data_for_bruce.zip`, EDA tables, RF tuning table, best parameters, metrics, test predictions and run info. Figures are saved at 300 dpi to `figures/`. No experimental results are included in this starter bundle; run on the official data to obtain them.
