"""
012__fig_depth_season.py
Figure: rain x wetness interaction information II = Syn - Red (null-corrected),
combined GLC+UGLC catalog, IMERG trigger rain.
  (a) May-Oct II per wetness variable, ordered shallow/short memory -> deep/long
  (b) early (Jun-Jul) vs late (Aug-Sep) monsoon II, with the late-minus-early
      difference and its date-cluster bootstrap 95% CI
  (c) monthly Gaussian-copula II profile for four representative variables
II < 0: wetness mostly repeats the rain signal (redundancy dominates)
II > 0: rain and wetness together carry information neither has alone (synergy)

Input : results/006__pid_synergy_rev_01/<run>/pid_results.csv
        011__seasonal_switch_test/<run>/seasonal_switch.csv, monthly_profile.csv
Output: 012__fig_depth_season/<run>/fig_depth_season.png (+ .pdf)
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
TAG = os.environ.get("LS_PANEL", "")
MAXYEAR = int(os.environ.get("LS_MAXYEAR", "9999"))
RUN = "_".join(x for x in [TAG, f"to{MAXYEAR}" if MAXYEAR < 9999 else ""] if x) or "glc"
OUT = ROOT / Path(__file__).stem / RUN
OUT.mkdir(parents=True, exist_ok=True)
RAIN = "imerg"

ORDER = ["sm1_0-7cm", "API", "A7", "sm2_7-28cm", "A30", "sm3_28-100cm", "smap_rootzone"]
LABEL = {"sm1_0-7cm": "ERA5-L SM\n0-7 cm", "API": "API\n(k=0.9)", "A7": "Antecedent\nrain 7 d",
         "sm2_7-28cm": "ERA5-L SM\n7-28 cm", "A30": "Antecedent\nrain 30 d",
         "sm3_28-100cm": "ERA5-L SM\n28-100 cm", "smap_rootzone": "SMAP L4\nroot zone"}
KIND = {"sm1_0-7cm": "sm", "API": "rain", "A7": "rain", "sm2_7-28cm": "sm", "A30": "rain",
        "sm3_28-100cm": "sm", "smap_rootzone": "smap"}
COL = {"sm": "#3a6ea5", "rain": "#c07a2c", "smap": "#2e8b57"}
EARLY, LATE = "#8fb3d9", "#1f4e79"

pid = pd.read_csv(ROOT / "results" / "006__pid_synergy_rev_01" / (RUN if RUN != "glc" else "") / "pid_results.csv")
sw = pd.read_csv(ROOT / "011__seasonal_switch_test" / RUN / "seasonal_switch.csv")
mp = pd.read_csv(ROOT / "011__seasonal_switch_test" / RUN / "monthly_profile.csv")

a = pid[(pid.season == "May-Oct") & (pid.rain == RAIN) & (pid.estimator == "discrete_tail4")
        & (pid.term == "II")].set_index("wetness").loc[ORDER]
a_val = (a.value - a.null_mean) * 1e3
a_lo, a_hi = (a.ci_lo - a.null_mean) * 1e3, (a.ci_hi - a.null_mean) * 1e3
b = sw[(sw.rain == RAIN) & (sw.pct_scope == "MayOct")].set_index("wetness").loc[ORDER]

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(7.2, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.32)
x = np.arange(len(ORDER))

ax = fig.add_subplot(gs[0, :])
ax.bar(x, a_val, color=[COL[KIND[w]] for w in ORDER], width=0.6)
ax.errorbar(x, a_val, yerr=[a_val - a_lo, a_hi - a_val], fmt="none", ecolor="k", lw=0.8, capsize=3)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [LABEL[w] for w in ORDER], fontsize=7.5)
ax.set_ylabel("II = Syn - Red (mbits)")
ax.set_title("(a) May-Oct: shallow / short-memory wetness is redundant with trigger rain",
             loc="left", fontsize=9)
ax.set_xlabel("shallower / shorter memory  ->  deeper / longer memory", color="grey", fontsize=8)
for k, c in COL.items():
    ax.bar(0, 0, color=c, label={"sm": "ERA5-Land soil moisture", "rain": "Antecedent rainfall index",
                                 "smap": "SMAP L4 (2015+)"}[k])
ax.legend(fontsize=7, frameon=False, loc="upper left")

ax = fig.add_subplot(gs[1, 0])
w = 0.36
ax.bar(x - w / 2, b.II_early_corr, w, color=EARLY, label="Jun-Jul")
ax.bar(x + w / 2, b.II_late_corr, w, color=LATE, label="Aug-Sep")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [LABEL[v].replace("\n", " ") for v in ORDER], rotation=55, ha="right", fontsize=7)
ax.set_ylabel("II, null-corrected (mbits)")
ax.set_title("(b) Early vs late monsoon", loc="left", fontsize=9)
ax.legend(fontsize=7, frameon=False)
top = np.maximum(b.II_early_corr, b.II_late_corr).clip(lower=0)
for i, (pd_, py_) in enumerate(zip(b.p_date, b.p_year)):
    if pd_ < 0.05:
        ax.text(i, top.iloc[i] + 0.004, "**" if py_ < 0.05 else "*", ha="center", fontsize=10,
                color="k")
ax.text(0.03, 0.97, "* late > early, p < 0.05 (date bootstrap)\n** also p < 0.05 (year bootstrap)",
        transform=ax.transAxes, fontsize=6.5, color="k", va="top")

ax = fig.add_subplot(gs[1, 1])
for v, ls in [("sm1_0-7cm", "-"), ("API", "--"), ("sm3_28-100cm", "-"), ("smap_rootzone", "-")]:
    m = mp[(mp.rain == RAIN) & (mp.wetness == v)].sort_values("month")
    c = COL[KIND[v]] if v != "sm1_0-7cm" else "#9ec1e6"
    ax.plot(m.month, m.gcmi_II, ls, marker="o", ms=3, color=c, label=LABEL[v].replace("\n", " "))
    if v in ("API", "smap_rootzone"):
        ax.fill_between(m.month, m.ci_lo, m.ci_hi, color=c, alpha=0.12, lw=0)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(5, 11), ["May", "Jun", "Jul", "Aug", "Sep", "Oct"])
ax.set_ylabel("GCMI II (mbits)")
ax.set_title("(c) Monthly profile (Gaussian copula)", loc="left", fontsize=9)
ax.text(0.02, 0.03, "shading: 95% CI (API, SMAP)", transform=ax.transAxes, fontsize=6.5, color="grey")
ax.legend(fontsize=6.5, frameon=False)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_depth_season.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {OUT / 'fig_depth_season.png'}")
