---
title: "Bagging vs. Boosting for Hourly Traffic Volume Estimation"
subtitle: "Random Forest and XGBoost on the Metro Interstate Traffic Volume Dataset"
author: "Qiyou Wu (Random Forest, wu.qiyou@northeastern.edu) · Sizhe Wang (XGBoost, wang.sizh@northeastern.edu)"
date: "EECE 5644 Machine Learning and Pattern Recognition · Fall 2026 · Final Project Report"
---

<div class="abstract">

**Abstract.** We compare two tree-ensemble methods, Random Forest (bagging) and XGBoost (gradient boosting), for estimating hourly westbound traffic on I-94 near Minneapolis–St. Paul from calendar and same-hour weather information.

- **Shared protocol.** Both models use one cleaned dataset (40,575 hourly observations, 18 features), one chronological 70/15/15 split, equal tuning budgets (60 validation-selected configurations each), and one common test set.
- **Overall accuracy.** XGBoost reached a test MAE of 214.5 vehicles/hour (R² = 0.972) against 222.2 (R² = 0.964) for Random Forest. A historical weekday×hour baseline scored 261.0.
- **Rush hours.** The difference is concentrated in weekday rush hours, where XGBoost's MAE is 25 vehicles/hour lower (95% day-block bootstrap interval 7.8–44.5). Off-peak, the two methods are statistically indistinguishable.
- **Weather.** Weather features change overall MAE by less than 3 vehicles/hour for either model, but they substantially reduce errors during snow and fog, particularly for XGBoost.
- **Caveat.** The two models rank in the opposite order on the validation period, which we report as a limitation of single-window validation.

</div>

# 1 Introduction

Hourly traffic volume on a freeway follows a strong weekly pattern, interrupted by holidays and weather. Our research question, as stated in the proposal, is:

> *How do bagging and boosting compare in estimating hourly traffic volume, particularly during commuting peaks and different weather conditions?*

We study the two dominant tree-ensemble families on the same regression problem.

- **Random Forest** (Breiman, 2001) averages many independently grown, decorrelated trees, which mainly reduces variance.
- **XGBoost** (Chen & Guestrin, 2016) adds shallow trees sequentially, each one correcting the errors of the current ensemble, which mainly reduces bias.

The task is **same-hour estimation**: predicting the traffic of an hour from its calendar position and the weather observed during that hour. It is not forecasting future hours, which would require weather forecasts and lagged traffic, both excluded by design.

The project consists of three experiments defined in the proposal:

1. overall performance;
2. a rush-hour error analysis;
3. a weather-feature ablation.

We add three robustness analyses that make the comparison fair and its conclusions defensible: equal tuning budgets, a paired bootstrap of the error difference, and a same-machine timing benchmark.

# 2 Dataset and preprocessing

## 2.1 Source

We use the Metro Interstate Traffic Volume dataset (Hogue, 2019; UCI Machine Learning Repository, CC BY 4.0). Its 48,204 records cover Oct 2012 – Sep 2018 from a Minnesota DOT station on westbound I-94. Each record has:

- a timestamp and the hourly `traffic_volume` (the target);
- a holiday name;
- temperature, rain and snow amounts, and cloud cover;
- a categorical weather label (`weather_main`, `weather_description`).

## 2.2 Data quality issues and cleaning decisions

A data audit, done jointly before any modelling, found several problems. Each one was resolved with a documented rule (Table 1). All rules were fixed on training and validation evidence only.

<p class="table-caption"><b>Table 1.</b> Data issues and how they were handled.</p>

| Issue | Evidence | Decision |
|---|---|---|
| Repeated timestamps | 48,204 rows but 40,575 distinct hours; 5,430 hours have 2–6 rows with the same volume but different weather labels | One row per hour. The target is the single shared value, numeric weather is the median, and **all** weather labels are kept as multi-hot indicators (5,349 hours carry several labels) |
| Invalid temperatures | 10 readings of 0 K (two nights in early 2014) | Left **missing** (NaN) rather than imputed; both libraries handle NaN natively |
| Unreliable precipitation amounts | `rain_1h` is recorded for 0% of rainy hours in 2012, in 2017 and in the entire validation period, versus 30–86% in other years; `snow_1h` is non-zero on only 7 days; one rain value is 9,831 mm | `rain_1h` and `snow_1h` **dropped**; precipitation enters through the weather labels |
| Holiday labels lost | The holiday name appears only on each date's 00:00 row, so dates whose midnight row is missing lose the label | Labels propagated to the whole date; three affected federal holidays (2013-01-21, 2014-07-04, 2016-01-18) patched explicitly; 56 holiday dates in total |
| Gaps | 11,976 clock hours missing, including a 307-day gap (Aug 2014 – Jun 2015) | Not filled; only observed hours are used |

## 2.3 Features, split and traffic pattern

Each hour is described by 18 features:

- **5 calendar features:** hour, day of week, month, weekend flag, holiday flag.
- **13 weather features:** temperature in °C, cloud cover, and 11 weather-label indicators (Clear, Clouds, Drizzle, Fog, Haze, Mist, Rain, Smoke, Snow, Squall, Thunderstorm).

No scaling is needed for trees, and the weather vocabulary is learned from training data only.

The cleaned hours are split chronologically at whole-day boundaries closest to 70% and 85% of the observations (Table 2). The test period is therefore always later than everything a model learned from.

<p class="table-caption"><b>Table 2.</b> Chronological split.</p>

| Split | Hours | Period | Role |
|---|---:|---|---|
| Train | 28,397 | 2012-10-02 → 2017-05-09 | Fit models |
| Validation | 6,100 | 2017-05-10 → 2018-01-19 | Select hyperparameters (MAE) |
| Test | 6,078 | 2018-01-20 → 2018-09-30 | Final evaluation |

<figure>
<img src="figures/fig_hourly_profile.png" style="width:80%">
<figcaption><b>Figure 1.</b> Mean hourly traffic in the training set. Weekdays peak at 07:00 (6,062 vehicles/hour) and 16:00 (6,200); weekends have a single midday maximum (4,379 at 13:00). Shaded: the rush windows used in Experiment 2.</figcaption>
</figure>

Figure 1 confirms the rush-hour windows proposed in advance: weekday 07:00–09:00 and 16:00–19:00, as half-open intervals (hours 7, 8, 16, 17, 18). These windows cover 898 of the 6,078 test hours.

# 3 Methods

## 3.1 Baseline

The reference rule predicts the training-set mean traffic for the test hour's day of week and hour, with the global training mean as a fallback for unseen combinations. It reproduces the average weekly pattern and nothing else, and serves as the reference that both ensembles must improve on.

## 3.2 Random Forest (bagging)

A Random Forest averages *B* regression trees. Each tree is grown on a bootstrap sample of the training data, and at each split only a random subset of `max_features` features is considered. If individual trees have prediction variance σ^2^ and pairwise correlation ρ, the variance of their average is

```{=html}
<p class="equation"><img src="figures/eq_variance.png" style="height:34pt"></p>
```

Adding trees removes the second term; restricting `max_features` lowers ρ, but it can raise each tree's bias.

## 3.3 XGBoost (gradient boosting)

XGBoost builds an additive model *F*~*m*~(*x*) = *F*~*m*−1~(*x*) + η *f*~*m*~(*x*). Each new tree *f*~*m*~ is fitted to the gradient of the loss at the current predictions. For squared error, this means fitting the current residuals.

XGBoost uses first- and second-order derivatives *g*~*i*~ and *h*~*i*~ of the loss together with an L2 penalty λ. The optimal weight of a leaf containing the rows *I* is then

```{=html}
<p class="equation"><img src="figures/eq_leaf_weight.png" style="height:56pt"></p>
```

A small learning rate η and a fixed number of rounds control overfitting.

## 3.4 Fair tuning: equal, mirrored budgets

The proposal planned 10–15 configurations per model. During the project, the Random Forest search was widened to **60 configurations**, so that it could include the feature-sampling parameter `max_features`.

To keep the comparison fair, XGBoost was given the **same budget and the same grid structure**: each Random Forest hyperparameter was mapped to its XGBoost counterpart (Table 3).

- The XGBoost grid was committed to the repository before it was run.
- Both searches were repeated for the calendar-only feature set as a supplementary analysis.
- Selection used **validation MAE only**, with no early stopping.
- The selected configuration was then refitted on train + validation before testing.

<p class="table-caption"><b>Table 3.</b> Mirrored 60-configuration grids (5 × 4 × 3).</p>

| Random Forest | XGBoost counterpart | XGBoost values |
|---|---|---|
| `max_depth` ∈ {5, 10, 15, 20, None} | `max_depth` | {3, 4, 6, 8, 10} |
| `min_samples_leaf` ∈ {1, 2, 5, 10} | `min_child_weight` (= minimum rows per leaf for squared error) | {1, 2, 5, 10} |
| `max_features` ∈ {√p, 0.5, 1.0} | `colsample_bynode` (features tried per split) | {0.25 ≈ √18/18, 0.5, 1.0} |
| 200 trees, fixed | learning rate 0.05, 600 rounds, fixed | `subsample` = 0.8 |

Both models use squared-error loss, seed 5644, and CPU training with all cores.

## 3.5 Evaluation

**Metrics** (computed on the common test hours):

- MAE, the primary metric, in vehicles/hour;
- RMSE, which penalises large errors;
- R².

**Experiments:**

- **Experiment 1** compares overall test performance of the baseline and both models.
- **Experiment 2** splits the test hours into rush and off-peak hours.
- **Experiment 3** refits each model on calendar features only. The primary version reuses the full model's hyperparameters (a fixed-setting ablation); an independently tuned calendar-only model is reported as a supplement.

**Robustness checks:**

- **Paired day-block bootstrap.** We resample the 254 test days with replacement 2,000 times, keeping each day's hours together, and recompute MAE(RF) − MAE(XGBoost) each time.
- **Seed robustness.** Both final models are refitted with five seeds, with all other settings fixed.
- **Fair timing.** Both final models are refitted five times on the same machine: an Intel Xeon Gold 5315Y with 32 threads, CPU only.

# 4 Results

## 4.1 Model selection on validation

<p class="table-caption"><b>Table 4.</b> Validation-selected configurations (60 candidates each).</p>

| Model | Feature set | Selected configuration | Validation MAE |
|---|---|---|---:|
| Baseline | weekday × hour | — | 284.6 |
| Random Forest | calendar + weather | depth 10, min leaf 2, `max_features` 1.0 | **237.8** |
| XGBoost | calendar + weather | depth 6, `min_child_weight` 2, `colsample_bynode` 0.5 | 248.1 |
| Random Forest | calendar only (tuned) | depth 10, min leaf 1, `max_features` 1.0 | 233.9 |
| XGBoost | calendar only (tuned) | depth 8, `min_child_weight` 2, `colsample_bynode` 0.5 | 238.0 |

```{=html}
<div class="row">
<figure><img src="../figures/rf_hyperparameter_sensitivity.png"><figcaption>(a) Random Forest</figcaption></figure>
<figure><img src="../figures/xgb_hyperparameter_sensitivity.png"><figcaption>(b) XGBoost</figcaption></figure>
</div>
```

<figure style="margin-top:0"><figcaption><b>Figure 2.</b> Best validation MAE per tree depth and feature-sampling setting. Both searches reach a flat optimum, so neither model is limited by its grid.</figcaption></figure>

Both searches have clear interior optima (Figure 2). For XGBoost, the eight best configurations are all of depth 6 and lie within 3 MAE of each other.

The two models respond differently to feature sampling:

- **Random Forest performs best with all features at every split.** Its best validation MAE is 237.8 with `max_features` = 1.0, 246.0 with 0.5, and 303.5 with √p.
- **XGBoost is robust to feature sampling.** Its best is 248.1 with `colsample_bynode` = 0.5, 249.1 with 1.0, and 257.3 with 0.25.

We return to this difference in Section 4.5.

## 4.2 Experiment 1: overall test performance

<p class="table-caption"><b>Table 5.</b> Test performance of the calendar + weather models (6,078 hours). Fit time: median of 5 refits on the same machine.</p>

| Model | MAE ↓ | RMSE ↓ | R² ↑ | MAE vs. baseline | Fit time |
|---|---:|---:|---:|---:|---:|
| Historical baseline | 261.0 | 448.3 | 0.949 | — | < 0.01 s |
| Random Forest | 222.2 | 373.5 | 0.964 | −14.9% | 0.58 s |
| **XGBoost** | **214.5** | **334.1** | **0.972** | **−17.8%** | 0.76 s |

Both ensembles outperform the baseline, and XGBoost is best on all three metrics (Table 5, Figure 3). Its advantage is larger in RMSE (−39) than in MAE (−8), which indicates that its gain comes mainly from fewer large errors.

According to the paired day-block bootstrap:

- the overall MAE difference of 7.7 has a 95% interval of −0.3 to 15.7, so it is not significant at the 5% level, although XGBoost is better in 97% of the resamples;
- with calendar features only, the difference is 5.2 (interval 0.9–9.4).

Changing the random seed moves either model's test MAE by less than 1 vehicle/hour (RF 222.1 ± 0.2, XGBoost 214.9 ± 0.5), so seed randomness does not account for the difference.

Training cost does not distinguish the methods at this data size: both final fits take less than one second.

<figure>
<img src="../figures/comparison_test_mae.png" style="width:72%">
<figcaption><b>Figure 3.</b> Test MAE of the baseline, Random Forest and XGBoost (calendar + weather) for all hours, rush hours and off-peak hours.</figcaption>
</figure>

## 4.3 Experiment 2: rush-hour errors

<p class="table-caption"><b>Table 6.</b> Test error by period (calendar + weather models), with the paired bootstrap of RF − XGBoost.</p>

| Period | Hours | Baseline MAE | RF MAE | XGBoost MAE | RF − XGB (95% CI) | RF R² | XGB R² |
|---|---:|---:|---:|---:|---|---:|---:|
| Rush | 898 | 410.7 | 314.1 | **288.7** | **25.4 (7.8 to 44.5)** | 0.726 | **0.802** |
| Off-peak | 5,180 | 235.0 | 206.2 | **201.6** | 4.6 (−2.8 to 12.5) | 0.964 | 0.970 |

For every method, rush-hour MAE is 1.4–1.7 times the off-peak MAE (Table 6).

- **Rush hours:** here the methods differ. XGBoost's 25-vehicle advantage is statistically significant (the interval excludes zero), and it holds for the calendar-only models too (20.2, interval 9.4–30.6).
- **Off-peak:** the difference is not statistically significant.

The hourly error profile (Figure 4) shows XGBoost's advantage concentrated in the morning and afternoon peaks. At those times traffic is highest and most sensitive to disruptions.

<figure>
<img src="../figures/comparison_hour_mae.png" style="width:78%">
<figcaption><b>Figure 4.</b> Test MAE by hour of day (calendar + weather models).</figcaption>
</figure>

## 4.4 Experiment 3: weather-feature ablation

<p class="table-caption"><b>Table 7.</b> Weather ablation: test MAE (RMSE in parentheses).</p>

| Feature set | Random Forest | XGBoost |
|---|---:|---:|
| Calendar + weather | 222.2 (373.5) | 214.5 (**334.1**) |
| Calendar only, same settings | 219.6 (374.7) | 214.4 (367.1) |
| Calendar only, tuned separately | 219.5 (374.7) | 213.0 (366.5) |

On average, weather features do not improve MAE: adding it changes test MAE by +2.6 for Random Forest and +0.1 for XGBoost (Table 7). For XGBoost, however, it reduces RMSE by 33, indicating that weather mainly reduces **large** errors. The weather-category breakdown (Figure 5) shows where:

- **Disruptive conditions.** Weather features substantially reduce XGBoost's error in snow (MAE 598.6 → 475.8, n = 444), fog (638.5 → 445.8, n = 183) and mist (280.6 → 245.5). Random Forest improves much less: 602.1 → 569.1 in snow, 640.6 → 614.4 in fog.
- **Ordinary conditions.** For clear weather, both models are slightly *worse* with weather features (RF 182.5 → 189.8; XGBoost 178.4 → 184.9). The additional features add noise when the calendar already explains traffic.

These two effects approximately cancel in the overall MAE. Permutation importance on validation agrees:

- shuffling all calendar features raises MAE by about 2,000 for both models, with hour of day alone accounting for about 1,880;
- shuffling all weather features raises it by 46.5 for XGBoost but only 22.3 for Random Forest.

XGBoost therefore relies on the weather features about twice as much as Random Forest does. (The weather categories overlap, so the per-category numbers are descriptive.)

<figure>
<img src="../figures/comparison_weather_specific_mae.png" style="width:85%">
<figcaption><b>Figure 5.</b> Test MAE by weather category for the calendar + weather models (categories with at least 30 test hours).</figcaption>
</figure>

## 4.5 Ensemble mechanisms

```{=html}
<div class="row">
<figure><img src="../figures/rf_bagging_randomization.png"><figcaption>(a) RF: single tree vs. bagging vs. feature sampling</figcaption></figure>
<figure><img src="../figures/xgb_rounds_sensitivity.png"><figcaption>(b) XGBoost: boosting rounds</figcaption></figure>
</div>
```

<figure style="margin-top:0"><figcaption><b>Figure 6.</b> Validation MAE as a function of the ensemble mechanism.</figcaption></figure>

**Bagging.** With depth and leaf size held at the selected values:

| Variant | Validation MAE | Pairwise tree correlation |
|---|---:|---:|
| Single tree | 245.8 | — |
| Bagged trees (all features) | 237.8 | 0.990 |
| RF, `max_features` = 0.5 | 286.6 | 0.969 |
| RF, `max_features` = √p | 501.6 | 0.828 |

Feature sampling does decorrelate the trees, as the variance formula in Section 3.2 intends, but it raises their bias far more. One feature, hour of day, carries most of the signal, so trees that frequently cannot split on it are weak predictors. The selected Random Forest is therefore effectively a bagged ensemble. Its validation error plateaus after about 50 trees (237.8 at 50, 237.5 at 100, 237.9 at 500).

**Boosting.** Validation MAE falls rapidly over the first 200 rounds, reaches its minimum near 300 rounds (245.9), and then rises slowly (248.1 at the prespecified 600, 255.8 at 1,500), while training MAE keeps falling. Unlike bagging, boosting therefore overfits when too many rounds are used. We kept the prespecified 600 rounds, since choosing a different number after seeing this curve would amount to extra tuning.

Boosting is also robust to feature sampling, because later trees correct what earlier, feature-restricted trees missed. Random Forest trees are grown independently, so no later tree compensates for a feature-restricted one.

# 5 Discussion

**Bagging vs. boosting.** In ordinary hours, the two ensembles perform comparably: both learn the weekly pattern and beat the baseline by about 30 vehicles/hour off-peak. Boosting's advantage appears where the target departs from this pattern: rush hours, snow and fog.

We attribute this to the two mechanisms:

- A Random Forest predicts the *average* of training hours that resemble the current hour, which smooths over rare disruptions.
- Boosting fits residuals sequentially. Rare but large deviations keep producing large residuals, which later trees then fit. This matches the RMSE gains and XGBoost's stronger use of the weather indicators.

**Validation and test rank the models differently.** On validation, Random Forest beats XGBoost (237.8 vs. 248.1); on test, the order reverses. This happens for the calendar-only models too, so weather is not the whole explanation; the two periods differ in composition. The validation period (May 2017 – Jan 2018) has 362 snow hours. The test period (Jan – Sep 2018) has 444, including the largest single-hour errors of both models (e.g. 2018-01-22, when 1,488 vehicles were observed against predictions of 6,191 by Random Forest and 4,532 by XGBoost).

A model selected on validation alone would have been Random Forest. We therefore conclude that the advantage of boosting is statistically significant for rush hours, while its overall advantage depends on the evaluation period.

**Limitations.**

- **The test period was not fully held out.** Both tuning searches were widened after an earlier run had already been evaluated on this test period, so it is not a fully independent test set. All selection decisions, however, used validation MAE only.
- **One validation window.** A single validation period makes selection sensitive to that period, as the ranking reversal shows. Rolling-origin (time-series) cross-validation would be more reliable.
- **No forecasting.** The task uses same-hour weather and excludes lagged traffic, so the results do not transfer directly to forecasting.
- **Data limitations.**
  - About 23% of clock hours are missing.
  - The weather labels are coarse.
  - Incidents and events, the cause of most large errors, are not observed.

**Deviations from the proposal.**

- Tuning used 60 configurations per model instead of 10–15, with mirrored grids to keep the budgets equal.
- `rain_1h` and `snow_1h` were dropped after the audit described in Section 2.2.
- Three robustness analyses were added: the bootstrap, the seed check and same-machine timing.

# 6 Conclusion

With equal data, features and tuning budgets, gradient boosting (XGBoost) estimated hourly I-94 traffic more accurately than bagging (Random Forest) on the 2018 test period:

| Metric | XGBoost | Random Forest |
|---|---:|---:|
| MAE | 214.5 | 222.2 |
| RMSE | 334.1 | 373.5 |
| R² | 0.972 | 0.964 |

The gain is driven by **weekday rush hours**: XGBoost is 25 vehicles/hour better there, a statistically significant difference. A further contribution comes from better handling of **snow and fog** when weather features are available. Off-peak, the methods perform comparably, and both train in under a second.

Weather adds little to average accuracy, because the weekly calendar explains most of the traffic, but it is important for the rare hours that produce the largest errors.

# Team contributions

| Member | Contributions |
|---|---|
| **Qiyou Wu** | Shared preprocessing pipeline (one-row-per-hour aggregation, multi-hot weather encoding, whole-day chronological split, audit and checksums); Random Forest implementation, 60-configuration tuning, bagging and ensemble-size analyses, permutation importance and error analysis; historical baseline; experiment contract in the repository README |
| **Sizhe Wang** | Data-quality audit and cleaning revision (precipitation amounts, invalid temperatures, holiday patch); XGBoost implementation with the mirrored 60-configuration grid and matching analyses; combined comparison (bootstrap intervals, seed robustness, same-machine timing); first draft of this report |
| **Both** | Project design and evaluation protocol, rush-hour and weather-ablation experiments, interpretation, report and presentation |

# Reproducibility

- **Code:** <https://github.com/Chris310103/Traffic_Volume_Prediction>.
- **Run order:**
  1. `Data_Preprocessing.ipynb` (downloads the data and writes the splits with SHA-256 checksums);
  2. `Random_Forest.ipynb`;
  3. `XGBoost.ipynb`;
  4. `Comparison.ipynb`.
- **Software:** Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.2, pandas 3.1.
- **Verification:** the Random Forest results were reproduced exactly on a second machine from the saved hyperparameters.

# References

1. Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B
2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
3. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 785–794.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
6. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
