# Changelog

## 2026-12-08: Data-processing revision (branch `data-cleaning`)

Hi Qiyou, the README says we change the feature protocol together, so this change is a proposal. Please review it before we merge into `main`. All evidence below comes from training and validation data only. The test set was not used for any of these decisions.

### Summary

| Change | Before | After |
|---|---|---|
| `rain_1h`, `snow_1h` | Used as features | Removed (20 → 18 features) |
| 10 invalid temperatures (0 K) | Filled with training median, 7.37 °C | Left missing (`NaN`) |
| Holidays lost with a missing 00:00 row | Unflagged | 3 dates patched explicitly (53 → 56 holiday dates) |
| `dt.dayofweek` | Deprecation warning in pandas 3 | `dt.day_of_week` |

These stay the same: whole-day split boundaries and row counts (28,397 / 6,100 / 6,078), duplicate-hour merging with multi-hot weather categories, cleaning thresholds for temperature and cloud cover, rush-hour definition, and baseline.

### 1. Removed `rain_1h` and `snow_1h`

The amount columns were recorded only in some periods, so a `0` can mean "no rain" or "not recorded."

| Year | Rain-category hours with `rain_1h > 0` |
|---|---|
| 2012 | 0% |
| 2013 | 41% |
| 2014 | 86% |
| 2015 | 51% |
| 2016 | 30% |
| 2017 | 0% |
| 2018 | 38% |

- **Validation:** no hour in the validation period has a nonzero `rain_1h` or `snow_1h`, so validation can't measure whether these features help. The test period does contain nonzero rain amounts, so these features would face data at test time that they were never validated on.
- **Snow:** `snow_1h` is nonzero in only 31 hours, all on 7 days in Dec 2015–Jan 2016.
- **Accuracy effect:** small. On the previous split files, removing them changed validation MAE from 310.8 to 304.1 for RF (selected configuration) and from 248.8 to 250.2 for XGBoost.
- **What the models still see:** rain and snow through the weather-category flags (`weather_rain`, `weather_snow`, `weather_drizzle`, `weather_thunderstorm`). These labels are recorded consistently across all years.

### 2. Invalid temperatures left missing instead of median-filled

The 10 readings of 0 K are all in training, on the nights of 2014-01-31 and 2014-02-02. The training median put 7.37 °C between neighboring hours of about −17 °C:

```
2014-01-31 02:00  -17.22
2014-01-31 03:00    7.37   <- previous fill
...
2014-01-31 07:00  -17.22
```

They are now `NaN`, which is honest and lets us keep these hours' target and calendar information. Both scikit-learn's Random Forest (≥ 1.4) and XGBoost accept missing inputs. Validation and test contain no missing temperatures. `clouds_all` still uses the training-median fill, although it currently has no missing values.

### 3. Patched three holidays

The dataset writes the holiday name only on each date's 00:00 row. When that row is missing, the whole date loses its label. We compared the dataset's holiday dates with pandas' `USFederalHolidayCalendar` (observed dates), which matches the dataset's convention everywhere both have data. Three dates have traffic data but no label:

| Date | Holiday | Hours of data |
|---|---|---|
| 2013-01-21 | Martin Luther King Jr Day | 20 |
| 2014-07-04 | Independence Day | 20 |
| 2016-01-18 | Martin Luther King Jr Day | 14 |

- **How they're patched:** the three dates are listed explicitly in `MISSED_HOLIDAYS` in Cell 2, with asserts that each date has data and was unflagged.
- **Other missed federal holidays:** these fall in the Aug 2014–Jun 2015 data gap, so they have no data to flag.
- **All three are in training.** Every holiday in validation and test was already flagged correctly.
- **Black Friday is still not flagged.** It isn't in the dataset's holiday list, and the test period (Jan–Sep 2018) contains no Thanksgiving weekend.

### Effect on shared files

`traffic_*.csv`, `feature_schema.json` and `preprocessing_summary.json` are regenerated. The audit summary has new fields: `holiday_dates_from_dataset`, `holiday_dates_patched` and `left_missing_counts`. New SHA-256 checksums:

| File | SHA-256 |
|---|---|
| `traffic_train.csv` | `c6a59c95dbcf168a8bcc91b5fa2ca3750afc95bb7af79eda758785cb1cd4a621` |
| `traffic_val.csv` | `4a937934add318ab5f49241bac1ccf990a4b9c77c3e5deb44d8c10fa7d294217` |
| `traffic_test.csv` | `4b5382da5f12e86bdf9d7acf846af238c5588844e2fc89e17558439ec61eb9e0` |

### Follow-up needed (not done in this change)

- **Model notebooks will fail until updated.** `Random_Forest.ipynb` and the XGBoost notebook (on the separate `xgboost` branch) both assert `np.isfinite(...)` over all features. This fails on the missing temperatures, so the check needs to allow `NaN` in `temp_c`.
- **Committed model outputs are stale.** The metrics, predictions and figures still come from the previous 20-feature files. Both models need re-tuning on validation and re-running once the data change is agreed.
