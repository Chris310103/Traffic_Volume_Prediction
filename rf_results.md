# Random Forest — Experiment Results

EECE 5644 | Fall 2026 | Random Forest contribution (Qiyou)

## 1. Experimental setup

All experiments in `Random_Forest.ipynb` completed successfully using the revised shared preprocessing pipeline. The chronological train/validation/test splits contain 28,397 / 6,100 / 6,078 observations, respectively. The full model uses 18 features (5 calendar and 13 weather features); precipitation amounts were excluded, and missing temperatures were retained as NaN. Local dataset checksums passed verification.

We evaluated 60 hyperparameter configurations per feature set using validation MAE and refitted the selected models on train + validation. The historical hour-of-week baseline uses training data only.

### Selected RF parameters

| Parameter | Calendar + Weather | Calendar Only (Tuned) |
|---|---:|---:|
| `n_estimators` | 200 | 200 |
| `max_depth` | 10 | 10 |
| `min_samples_leaf` | 2 | 1 |
| `max_features` | 1.0 | 1.0 |
| Validation MAE | 237.84 | 233.92 |

Shared settings: `criterion="squared_error"`, `bootstrap=True`, `random_state=5644`, `n_jobs=-1`.

## 2. Test performance

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Historical baseline | 260.99 | 448.35 | 0.948728 |
| RF — Calendar + Weather | 222.15 | **373.54** | **0.964411** |
| RF — Calendar Only (Fixed) | 219.59 | 374.72 | 0.964185 |
| RF — Calendar Only (Tuned) | **219.52** | 374.69 | 0.964191 |

MAE and RMSE are measured in vehicles/hour. The full RF reduces MAE by **14.88%** relative to the historical baseline. The primary calendar-only ablation reuses the full-model settings; independent calendar-only tuning is supplementary.

## 3. Key findings

- **Bagging and feature randomization:** With tree depth and leaf size controlled, validation MAE was 245.82 for a single tree, 237.84 for bagged trees, 286.64 for RF with `max_features=0.5`, and 501.61 for RF with `max_features="sqrt"`. Feature subsampling reduced mean pairwise tree prediction correlation (0.9899 to 0.8284 for all features versus `sqrt`), but increased error. The selected RF is effectively a bagged-tree ensemble with all features available at each split.
- **Ensemble size:** Validation MAE stabilized around 238 after 50–100 trees (237.54 at 100, 237.84 at 200, and 237.91 at 500). The main experiment retains 200 trees.
- **Weather ablation:** Weather features slightly increased overall test MAE but reduced RMSE. They also reduced MAE for snow (602.08 → 569.09; n=444) and fog (640.65 → 614.36; n=183) relative to the fixed-setting calendar-only model. These are descriptive subgroup results; weather categories overlap.
- **Feature importance:** Grouped validation permutation increased MAE by 2,000.93 for calendar features versus 22.32 for weather features. Hour of day was the dominant individual feature.
- **Error analysis:** Full-model test MAE was 314.06 during rush hours and 206.22 off-peak. Large errors often occurred when observed traffic fell sharply below regular traffic patterns, suggesting limitations in estimating atypical conditions.

The revised experiments are an extension of an earlier run on the same test period; these findings should not be presented as results from a previously unseen external test set.

## 4. Next step — RF vs. XGBoost (Bruce)

Bruce, the RF experiments are complete. Please use the existing RF parameters and results for the final comparison with your XGBoost model. No additional RF tuning is needed. Select XGBoost parameters independently using validation MAE.

**Model persistence and reproduction:** The trained RF trees are intentionally not serialized as `.joblib` files. Only the selected hyperparameters, evaluation metrics, predictions, and run metadata are saved. RF training is fast, so retraining from the saved parameters is sufficient and avoids storing large binary model artifacts in the repository.

For performance comparisons and plots, use the existing RF metrics and test predictions directly. If you need a fitted RF model or a fair training-time comparison, load `outputs/rf_best_params.json`, instantiate `RandomForestRegressor`, and refit it on the combined training and validation sets using the shared feature order. For the fixed-setting calendar-only ablation, reuse these parameters with calendar features only; for the independently tuned calendar-only variant, load `outputs/rf_calendar_best_params.json`. Keep the data, random seed, preprocessing, and scikit-learn version consistent with `rf_run_info.json`. Benchmark both algorithms on the same machine if comparing runtime.

```python
params = json.loads((OUTPUTS / "rf_best_params.json").read_text())
fit_data = pd.concat([train, val], ignore_index=True)
rf_model = RandomForestRegressor(**params)
rf_model.fit(fit_data[FEATURES], fit_data[TARGET])
rf_pred = rf_model.predict(test[FEATURES])
```

The snippet assumes the shared data and schema have already been loaded, as in Cell 1 of `Random_Forest.ipynb`.

Use the same shared data splits, verify the dataset SHA-256 checksums, and compare both models on identical test observations for overall MAE/RMSE/R², rush-hour vs. off-peak performance, and fixed-setting weather ablation. Use the independently tuned calendar-only results as an optional supplementary comparison if available for both models.

RF files for the comparison:

- `outputs/rf_best_params.json` and `outputs/rf_calendar_best_params.json`
- `outputs/rf_metrics.csv` and `outputs/rf_test_predictions.csv`
- `outputs/rf_run_info.json` (parameters, environment, and data checksums)
- `outputs/rf_extended_weather_ablation.csv` (supplementary results)

Please prepare the combined RF/XGBoost comparison tables and figures for the final report and presentation.
