# XGBoost — Experiment Results and RF Comparison

EECE 5644 | Fall 2026 | XGBoost contribution (Bruce)

## 1. Experimental setup

All experiments in `XGBoost.ipynb` ran on the revised shared preprocessing output. That means the same chronological splits as RF (28,397 / 6,100 / 6,078), the same 18 features, and the 10 missing training temperatures kept as NaN, which XGBoost handles natively. Dataset checksums match `preprocessing_summary.json` and `rf_run_info.json`.

To give both models an equal tuning budget, XGBoost tuned **60 configurations per feature set**, the same number as RF. The grid mirrors RF's: each RF knob is replaced by its XGBoost counterpart.

| Random Forest | XGBoost | Values |
|---|---|---|
| `max_depth` {5, 10, 15, 20, None} | `max_depth` | {3, 4, 6, 8, 10} |
| `min_samples_leaf` {1, 2, 5, 10} | `min_child_weight` (= minimum rows per leaf for squared error) | {1, 2, 5, 10} |
| `max_features` {sqrt, 0.5, 1.0} | `colsample_bynode` | {0.25, 0.5, 1.0} |
| 200 trees, fixed | `learning_rate=0.05`, 600 rounds, fixed | — |

- **Fixed settings:** `objective="reg:squarederror"`, `subsample=0.8`, `tree_method="hist"`, CPU, `random_state=5644`, `n_jobs=-1`.
- **Selection:** validation MAE only, with no early stopping.
- **Final models:** refit on train + validation.
- **Grid locked before results:** it was committed (`f3392ae`) before it was run.

### Selected XGBoost parameters

| Parameter | Calendar + Weather | Calendar Only (Tuned) |
|---|---:|---:|
| `max_depth` | 6 | 8 |
| `min_child_weight` | 2 | 2 |
| `colsample_bynode` | 0.5 | 0.5 |
| `learning_rate` / rounds | 0.05 / 600 | 0.05 / 600 |
| Validation MAE | 248.06 | 237.96 |

## 2. Test performance

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Historical baseline | 260.99 | 448.35 | 0.9487 |
| XGBoost — Calendar + Weather | 214.48 | **334.11** | **0.9715** |
| XGBoost — Calendar Only (Fixed) | 214.43 | 367.05 | 0.9656 |
| XGBoost — Calendar Only (Tuned) | **212.95** | 366.51 | 0.9657 |

- The full XGBoost model reduces MAE by **17.8%** relative to the baseline.
- Rush-hour MAE is 288.71, compared with 201.61 off-peak.

## 3. Key findings (XGBoost)

- **Hyperparameter sensitivity:** depth matters most. The best validation MAE by depth was:

  | Depth | 3 | 4 | 6 | 8 | 10 |
  |---|---|---|---|---|---|
  | Best validation MAE | 277.7 | 254.2 | **248.1** | 253.2 | 259.9 |

  Feature sampling matters less: 257.3 at `colsample_bynode=0.25`, 248.1 at 0.5, 249.1 at 1.0. The top eight configurations are all depth 6 and lie within 3 MAE of each other, so the search is not the limiting factor.
- **Boosting rounds:**
  - Validation MAE fell quickly up to about 200 rounds (247.4) and was lowest near 300 rounds (245.9).
  - It then rose slowly: 248.1 at 600 and 255.8 at 1,500. Training MAE kept falling throughout, so extra rounds overfit slightly.
  - The prespecified 600 rounds were kept. This analysis is descriptive, just like RF's tree-count curve.
- **Weather ablation:**
  - Weather features leave overall test MAE unchanged (214.48 vs. 214.43) but **reduce RMSE by 33** (334.1 vs. 367.1), i.e. they reduce the largest errors.
  - They help most in rare, disruptive weather, compared with the fixed-setting calendar-only model:
    - snow: MAE 598.6 → 475.8 (n = 444);
    - fog: MAE 638.5 → 445.8 (n = 183).
  - These are descriptive subgroup results, and the weather categories overlap.
- **Permutation importance (validation):**
  - Shuffling all calendar features increases MAE by 1,993.9; shuffling all weather features increases it by 46.5. Hour of day dominates (1,874.9).
  - XGBoost relies on weather about twice as much as RF does (46.5 vs. 22.3).
- **Error analysis:**
  - The largest errors are sudden drops below the usual pattern, and the worst ones happen during snow with fog. Examples are 2018-01-22 16:00 (1,488 vehicles observed, 4,532 predicted), 2018-03-05 and 2018-04-14.
  - Monthly MAE is highest in January (344; only 12 test days, including 2018-01-22) and April (279; the month with the most snow hours in the test period, 152).

## 4. RF vs. XGBoost comparison (`Comparison.ipynb`)

### Main results (test MAE, vehicles/hour)

| Model | All | Rush | Off-peak |
|---|---:|---:|---:|
| Historical baseline | 261.0 | 410.7 | 235.0 |
| Random Forest — Calendar + Weather | 222.2 | 314.1 | 206.2 |
| **XGBoost — Calendar + Weather** | **214.5** | **288.7** | **201.6** |
| Random Forest — Calendar Only (Fixed) | 219.6 | 312.8 | 203.4 |
| XGBoost — Calendar Only (Fixed) | 214.4 | 292.6 | 200.9 |

With weather features, XGBoost also has lower RMSE (334.1 vs. 373.5) and higher R² (0.9715 vs. 0.9644).

### Is the gap real?

**Paired day-block bootstrap.** This resamples the 254 test days 2,000 times. The interval is for the MAE difference, RF minus XGBoost.

| Feature set | Subgroup | RF − XGB | 95% CI |
|---|---|---:|---|
| Calendar + Weather | all | 7.7 | −0.3 to 15.7 |
| Calendar + Weather | rush | **25.4** | **7.8 to 44.5** |
| Calendar + Weather | off-peak | 4.6 | −2.8 to 12.5 |
| Calendar Only | all | **5.2** | **0.9 to 9.4** |
| Calendar Only | rush | **20.2** | **9.4 to 30.6** |

**Seed robustness.** Five seeds, with the settings locked. Mean ± standard deviation of test MAE:

| Model | Calendar + Weather | Calendar Only |
|---|---|---|
| RF | 222.1 ± 0.2 | 219.6 ± 0.1 |
| XGBoost | 214.9 ± 0.5 | 214.7 ± 0.4 |

**Conclusions:**
- **Rush hours:** XGBoost's advantage is clear and robust, about 20–25 vehicles/hour.
- **Overall:** the advantage is about 5–8 vehicles/hour. It is borderline with weather features (the interval just touches 0) and clear for calendar only.
- **Off-peak:** the two models are statistically tied.
- **Seeds:** randomness from the seed moves results by less than 1 vehicle/hour, so it cannot explain any of these gaps.

### Validation vs. test ranking

On **validation**, RF scores better than XGBoost: 237.8 vs. 248.1 with weather, 233.9 vs. 238.0 calendar-only. On **test**, the ranking reverses.

The reversal also happens for the calendar-only models, so weather alone cannot explain it. The two periods simply differ: validation runs from May 2017 to Jan 2018, and test from Jan to Sep 2018. Test also has somewhat more snow hours (444 vs. 362), and that is where XGBoost's weather use pays off most (snow MAE 475.8 for XGBoost vs. 569.1 for RF).

Since each model's settings were selected on validation, this reversal should be reported, not hidden. A single validation window is a limitation of the protocol. Rolling time-series validation would be the natural improvement.

### Training time (same machine)

Both final models (calendar + weather, train + validation) were refit on one Linux machine (Intel Xeon Gold 5315Y, 32 threads, CPU only), 5 repeats each:

| Model | Median fit time |
|---|---|
| RF (200 trees, depth 10) | 0.58 s |
| XGBoost (600 rounds, depth 6) | 0.76 s |

Both are well under a second, so training cost is not a practical differentiator at this data size. The committed per-notebook timings come from different machines (RF: macOS arm64; XGBoost: Linux x86_64) and should not be compared directly.

## 5. Caveats for the report

- **The test period is not untouched.** Both tuning searches (RF 60 and XGBoost 60) were widened after an earlier run had already been evaluated on this test period. The test set should not be presented as a never-seen external test set.
- **The weather ablation uses fixed settings.** The primary ablation reuses each model's full-feature settings. Independently tuned calendar-only results are supplementary.
- **Importance measures differ by model.** Gain importance (XGBoost) and impurity importance (RF) are not comparable with each other. Use permutation importance for cross-model statements.

## Files

- **XGBoost:** `outputs/xgb_*.csv|json`, `figures/xgb_*.png`.
- **Comparison:**
  - `outputs/combined_metrics.csv`;
  - `outputs/comparison_{validation_selection,bootstrap,seed_robustness,timing}.csv`;
  - `outputs/comparison_run_info.json`;
  - `figures/comparison_*.png`.
