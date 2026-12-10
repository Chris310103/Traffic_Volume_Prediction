"""Figures used only by the report. Run from the project root: python report/make_figures.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)
train = pd.read_csv("data/traffic_train.csv")

# Figure 1: training-set hourly profile, weekday vs. weekend, with the rush windows.
profile = train.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(profile.index, profile[0], marker="o", label="Weekday")
ax.plot(profile.index, profile[1], marker="o", label="Weekend")
ax.axvspan(7, 9, color="gray", alpha=0.15)
ax.axvspan(16, 19, color="gray", alpha=0.15, label="Rush windows (weekdays)")
ax.set(xlabel="Hour of day", ylabel="Mean traffic volume (vehicles/hour)", xticks=range(0, 24, 2))
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "fig_hourly_profile.png", dpi=200)
print("saved", OUT / "fig_hourly_profile.png")

# Equations as images (WeasyPrint cannot render MathML).
EQUATIONS = {
    "eq_variance.png": r"$\mathrm{Var}\,[\bar{f}\,] = \rho\,\sigma^2 + \dfrac{1-\rho}{B}\,\sigma^2$",
    "eq_leaf_weight.png": r"$w^{\star} = -\dfrac{\sum_{i\in I}\, g_i}{\sum_{i\in I}\, h_i + \lambda}$",
}
for name, tex in EQUATIONS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=15)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    print("saved", OUT / name)
