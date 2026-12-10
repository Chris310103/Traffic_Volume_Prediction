"""Figures for the NeurIPS-format report, drawn at their printed size.

Run from the project root:  python report/latex/make_figures.py

Reads the saved results in outputs/ (no model is retrained) and data/traffic_train.csv
(written by Data_Preprocessing.ipynb), and writes vector PDFs to report/latex/figures/.
Sizes match the NeurIPS text block (5.5 in wide): full-width figures are 5.5 in, the
side-by-side panels 2.7 in, so the 8 pt text prints at 8 pt next to the 10 pt body.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUTS = Path("outputs")
OUT = Path("report/latex/figures")
OUT.mkdir(parents=True, exist_ok=True)

FULL, HALF = 5.5, 2.7  # inches: NeurIPS \textwidth and one subfigure

# One colour per entity in every figure; baseline is a neutral reference.
BASELINE, RF, XGB = "#8c8c8c", "#257de0", "#f47230"
RF_RAMP = ["#84b9f3", "#338ced", "#1b64be"]    # ordinal: fewer -> more features per split
XGB_RAMP = ["#f7a072", "#f47230", "#b8480f"]
INK, INK2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
MPH = "MAE (vehicles/hour)"
ABOVE = dict(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=1.8)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


def bar_labels(ax, bars, fmt="{:.0f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=6, color=INK2)


# --- Figure 1: training-set hourly profile -----------------------------------------
train = pd.read_csv("data/traffic_train.csv")
profile = train.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(FULL, 2.0))
ax.axvspan(7, 9, color=SHADE, lw=0, label="Weekday rush windows")
ax.axvspan(16, 19, color=SHADE, lw=0)
ax.plot(profile.index, profile[0], color=INK, marker="o", label="Weekday")
ax.plot(profile.index, profile[1], color=INK2, marker="s", ls="--", label="Weekend")
ax.set(xlabel="Hour of day", ylabel="Mean traffic\n(vehicles/hour)", xlim=(-0.5, 23.5),
       xticks=range(0, 24, 2), ylim=(0, None))
ax.legend(**ABOVE, ncol=3)
save(fig, "hourly_profile")

# --- Figure 2: validation MAE per depth and feature-sampling setting ---------------
rf_tune = pd.read_csv(OUTPUTS / "rf_validation_tuning.csv")
rf_tune["depth"] = rf_tune["max_depth"].map(lambda d: "None" if pd.isna(d) else str(int(d)))
rf_tune["mf"] = rf_tune["max_features"].astype(str)
xgb_tune = pd.read_csv(OUTPUTS / "xgb_validation_tuning.csv")

panels = [
    ("rf_sensitivity", rf_tune, "depth", ["5", "10", "15", "20", "None"], "mf",
     [("sqrt", r"$\sqrt{p}$"), ("0.5", "0.5"), ("1.0", "1.0")], RF_RAMP, r"max\_features"),
    ("xgb_sensitivity", xgb_tune, "max_depth", [3, 4, 6, 8, 10], "colsample_bynode",
     [(0.25, "0.25"), (0.5, "0.5"), (1.0, "1.0")], XGB_RAMP, r"colsample\_bynode"),
]
for name, tune, xcol, order, scol, settings, ramp, title in panels:
    fig, ax = plt.subplots(figsize=(HALF, 2.0))
    for (value, label), color, marker in zip(settings, ramp, ["v", "o", "^"]):
        curve = tune.loc[tune[scol] == value].groupby(xcol)["mae"].min().reindex(order)
        ax.plot([str(o) for o in order], curve.values, color=color, marker=marker, label=label)
    ax.set(xlabel="Maximum depth", ylabel="Best validation MAE")
    ax.legend(title=title.replace(r"\_", "_"), title_fontsize=7, loc="upper right")
    save(fig, name)

# --- Figure 3: test MAE overall / rush / off-peak ------------------------------------
combined = pd.read_csv(OUTPUTS / "combined_metrics.csv")
full = combined.loc[combined["feature_set"] != "calendar_only"]
table = full.pivot_table(index="subgroup", columns="model", values="mae").loc[
    ["all", "rush", "off_peak"], ["Historical Baseline", "Random Forest", "XGBoost"]]
fig, ax = plt.subplots(figsize=(4.0, 2.1))
x, w = np.arange(len(table)), 0.26
for i, (model, color, label) in enumerate([("Historical Baseline", BASELINE, "Baseline"),
                                           ("Random Forest", RF, "Random Forest"),
                                           ("XGBoost", XGB, "XGBoost")]):
    bars = ax.bar(x + (i - 1) * w, table[model], w, color=color, edgecolor="white", lw=0.6, label=label)
    bar_labels(ax, bars)
ax.set(xticks=x, xticklabels=["All hours", "Rush hours", "Off-peak hours"], ylabel=MPH,
       ylim=(0, table.values.max() * 1.1))
ax.tick_params(axis="x", length=0)
ax.legend(**ABOVE, ncol=3)
save(fig, "test_mae")

# --- Figure 4: test MAE by hour of day ----------------------------------------------
rf_pred = pd.read_csv(OUTPUTS / "rf_test_predictions.csv", parse_dates=["date_time"])
xgb_pred = pd.read_csv(OUTPUTS / "xgb_test_predictions.csv", parse_dates=["date_time"])
assert rf_pred["date_time"].equals(xgb_pred["date_time"])
hour = rf_pred["date_time"].dt.hour
hourly = pd.DataFrame({
    "Random Forest": (rf_pred["traffic_volume"] - rf_pred["prediction"]).abs(),
    "XGBoost": (xgb_pred["traffic_volume"] - xgb_pred["prediction"]).abs(),
}).groupby(hour).mean()
fig, ax = plt.subplots(figsize=(FULL, 2.0))
ax.axvspan(7, 9, color=SHADE, lw=0, label="Weekday rush windows")
ax.axvspan(16, 19, color=SHADE, lw=0)
ax.plot(hourly.index, hourly["Random Forest"], color=RF, marker="o", label="Random Forest")
ax.plot(hourly.index, hourly["XGBoost"], color=XGB, marker="s", label="XGBoost")
ax.set(xlabel="Hour of day", ylabel=MPH, xlim=(-0.5, 23.5), xticks=range(0, 24, 2), ylim=(0, None))
ax.legend(**ABOVE, ncol=3)
save(fig, "hour_mae")

# --- Figure 5: test MAE by weather category -----------------------------------------
weather = pd.concat([
    pd.read_csv(OUTPUTS / "rf_weather_specific_metrics.csv").assign(algorithm="Random Forest"),
    pd.read_csv(OUTPUTS / "xgb_weather_specific_metrics.csv").assign(algorithm="XGBoost"),
])
weather = weather.loc[weather["model"].eq("Calendar + Weather") & weather["n_samples"].ge(30)]
wide = weather.pivot(index="weather", columns="algorithm", values="mae")
counts = weather.groupby("weather")["n_samples"].first()
wide = wide.loc[wide.max(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(FULL, 2.1))
x, w = np.arange(len(wide)), 0.38
for i, (model, color) in enumerate([("Random Forest", RF), ("XGBoost", XGB)]):
    bars = ax.bar(x + (i - 0.5) * w, wide[model], w, color=color, edgecolor="white", lw=0.6, label=model)
    bar_labels(ax, bars)
ax.set(xticks=x, xticklabels=[f"{c.capitalize()}\n$n$ = {counts[c]:,}" for c in wide.index],
       ylabel=MPH, ylim=(0, wide.values.max() * 1.1))
ax.tick_params(axis="x", length=0, labelsize=6.5)
ax.legend(**ABOVE, ncol=2)
save(fig, "weather_mae")

# --- Figure 6a: single tree vs. bagging vs. feature sampling -------------------------
mech = pd.read_csv(OUTPUTS / "rf_bagging_randomization.csv").set_index("model").loc[
    ["Decision Tree", "Bagged Trees", "RF (0.5)", "RF (sqrt)"]]
fig, ax = plt.subplots(figsize=(HALF, 2.0))
bars = ax.bar(range(len(mech)), mech["mae"], 0.6, color=RF,
              edgecolor="white", lw=0.6)
bar_labels(ax, bars, "{:.1f}")
ax.set(xticks=range(len(mech)), ylabel="Validation MAE", ylim=(0, mech["mae"].max() * 1.15),
       xticklabels=["Single\ntree", "Bagged\n(all features)", "RF\n" + r"(0.5)", "RF\n" + r"($\sqrt{p}$)"])
ax.tick_params(axis="x", length=0)
save(fig, "rf_bagging")

# --- Figure 6b: boosting rounds ------------------------------------------------------
rounds = pd.read_csv(OUTPUTS / "xgb_rounds_sensitivity.csv")
best = rounds.loc[rounds["mae"].idxmin()]
fig, ax = plt.subplots(figsize=(HALF, 2.0))
ax.axvline(600, color=AXIS, ls="--", lw=0.8)
ax.plot(rounds["n_estimators"], rounds["train_mae"], color=INK2, marker="o", ls="--", label="Training")
ax.plot(rounds["n_estimators"], rounds["mae"], color=XGB, marker="s", label="Validation")
ax.set(xscale="log", yscale="log", xlabel="Boosting rounds (log scale)", ylabel="MAE (log scale)",
       xlim=(0.7, 2200))
ax.set_yticks([200, 300, 500, 1000, 1500], labels=["200", "300", "500", "1000", "1500"])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xticks([1, 10, 100, 1000], labels=["1", "10", "100", "1000"])
ax.annotate("600 rounds\n(used)", (600, 1500), xytext=(-3, 0), textcoords="offset points",
            ha="right", va="top", fontsize=6.5, color=INK2)
ax.annotate(f"min. {best['mae']:.1f} at {int(best['n_estimators'])}", (best["n_estimators"], best["mae"]),
            xytext=(160, 400), textcoords="data", ha="center", va="bottom", fontsize=6.5, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
ax.legend(loc="lower left")
save(fig, "xgb_rounds")
