"""
014__fig_ml_vs_pid_rev_01.py  (revision 1: neutral title of panel (c); paths; run with LS_PANEL=combined)
Figure: machine learning (XGBoost, leave-one-year-out) vs information theory
(PID) on the value of antecedent wetness beyond trigger rain.
  (a) ML out-of-sample gain vs PID plug-in I(W;L|R), all wetness x season x
      rain-product combinations, with the 1:1 line and Spearman rho
  (b) ML gain per wetness variable, Jun-Jul vs Aug-Sep (IMERG), 95% CI
  (c) PID interaction information II (null-corrected), Jun-Jul vs Aug-Sep
  (d) SHAP R x W interaction value on landslide days, Jun-Jul vs Aug-Sep
(c) vs (d): II rises towards zero in Aug-Sep (balance of redundancy and synergy,
see 023/028); SHAP interaction values do not separate redundancy from synergy and show no consistent switch.

Input : 013__xgb_shap_interactions/<run>/info_gain.csv, shap_interactions.csv
        011__seasonal_switch_test/<run>/seasonal_switch.csv
Output: results/014__fig_ml_vs_pid_rev_01/<run>/fig_ml_vs_pid.png (+ .pdf)
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent                    # project root (inputs)
RESULTS = Path(__file__).resolve().parent / "results"     # revision outputs
TAG = os.environ.get("LS_PANEL", "")
MAXYEAR = int(os.environ.get("LS_MAXYEAR", "9999"))
RUN = "_".join(x for x in [TAG, f"to{MAXYEAR}" if MAXYEAR < 9999 else ""] if x) or "glc"
OUT = RESULTS / Path(__file__).stem / RUN
OUT.mkdir(parents=True, exist_ok=True)
RAIN = "imerg"

ORDER = ["sm1_0-7cm", "API", "A7", "sm2_7-28cm", "A30", "sm3_28-100cm", "smap_rootzone"]
LAB = {"sm1_0-7cm": "SM 0-7 cm", "API": "API", "A7": "Rain 7 d", "sm2_7-28cm": "SM 7-28 cm",
       "A30": "Rain 30 d", "sm3_28-100cm": "SM 28-100 cm", "smap_rootzone": "SMAP RZ"}
SEAS = {"early_Jun-Jul": ("Jun-Jul", "#8fb3d9"), "late_Aug-Sep": ("Aug-Sep", "#1f4e79"),
        "May-Oct": ("May-Oct", "#b0b0b0")}

g = pd.read_csv(ROOT / "013__xgb_shap_interactions" / RUN / "info_gain.csv")
sh = pd.read_csv(ROOT / "013__xgb_shap_interactions" / RUN / "shap_interactions.csv")
sw = pd.read_csv(ROOT / "011__seasonal_switch_test" / RUN / "seasonal_switch.csv")

plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.6))
plt.subplots_adjust(hspace=0.62, wspace=0.32)
x = np.arange(len(ORDER))
w = 0.38

# (a) scatter
ax = axs[0, 0]
for s, (lab, col) in SEAS.items():
    for rain, mk in (("imerg", "o"), ("chirps", "s")):
        d = g[(g.season == s) & (g.rain == rain)]
        ax.errorbar(d.pid_IWgivenR_mbits, d.gain_mbits,
                    yerr=[d.gain_mbits - d.gain_ci_lo, d.gain_ci_hi - d.gain_mbits],
                    fmt=mk, ms=4, color=col, ecolor=col, elinewidth=0.5, alpha=0.85,
                    mfc=col if rain == "imerg" else "white", label=f"{lab}, {rain.upper()}")
lim = [min(-0.05, g.gain_ci_lo.min()), max(g.pid_IWgivenR_mbits.max(), g.gain_ci_hi.max()) * 1.05]
ax.plot(lim, lim, "k--", lw=0.6)
ax.axhline(0, color="grey", lw=0.5)
ax.set_xlim(0, lim[1]); ax.set_ylim(*lim)
rho = g.gain_mbits.corr(g.pid_IWgivenR_mbits, method="spearman")
ax.text(0.04, 0.93, f"Spearman $\\rho$ = {rho:.2f} (n = {len(g)})", transform=ax.transAxes, fontsize=7.5)
ax.set_xlabel("PID  I(W; L | R)  (mbits)")
ax.set_ylabel("ML out-of-sample gain (mbits)")
ax.set_title("(a) ML gain vs information theory", loc="left", fontsize=9)
ax.legend(fontsize=5.8, frameon=False, loc="lower right", ncol=1)

# (b) ML gain early vs late
ax = axs[0, 1]
for j, s in enumerate(["early_Jun-Jul", "late_Aug-Sep"]):
    d = g[(g.rain == RAIN) & (g.season == s)].set_index("wetness").loc[ORDER]
    xx = x + (j - 0.5) * w
    ax.bar(xx, d.gain_mbits, w, color=SEAS[s][1], label=SEAS[s][0])
    ax.errorbar(xx, d.gain_mbits, yerr=[d.gain_mbits - d.gain_ci_lo, d.gain_ci_hi - d.gain_mbits],
                fmt="none", ecolor="k", lw=0.6, capsize=1.5)
    for i, pv in enumerate(d.p_gain_le0):
        if pv < 0.05:
            ax.text(xx[i], d.gain_ci_hi.iloc[i] + 0.01, "*", ha="center", fontsize=9)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [LAB[v] for v in ORDER], rotation=50, ha="right", fontsize=7)
ax.set_ylabel("ML gain over rain only (mbits)")
ax.set_title("(b) Value of wetness beyond rain (XGBoost)", loc="left", fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax.text(0.98, 0.03, "* gain > 0, p < 0.05", transform=ax.transAxes, ha="right", fontsize=6.5)

# (c) PID II early vs late
ax = axs[1, 0]
d = sw[(sw.rain == RAIN) & (sw.pct_scope == "MayOct")].set_index("wetness").loc[ORDER]
ax.bar(x - w / 2, d.II_early_corr, w, color=SEAS["early_Jun-Jul"][1], label="Jun-Jul")
ax.bar(x + w / 2, d.II_late_corr, w, color=SEAS["late_Aug-Sep"][1], label="Aug-Sep")
for i, pv in enumerate(d.p_date):
    if pv < 0.05:
        ax.text(i, max(d.II_early_corr.iloc[i], d.II_late_corr.iloc[i], 0) + 0.004, "*", ha="center", fontsize=9)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [LAB[v] for v in ORDER], rotation=50, ha="right", fontsize=7)
ax.set_ylabel("II = Syn - Red (mbits)")
ax.set_title("(c) Interaction information by season", loc="left", fontsize=9)
ax.text(0.98, 0.03, "* late > early, p < 0.05", transform=ax.transAxes, ha="right", fontsize=6.5)

# (d) SHAP interaction on event days
ax = axs[1, 1]
d = sh[sh.rain == RAIN].pivot(index="wetness", columns="season", values="mean_RxW_events").loc[ORDER]
ax.bar(x - w / 2, d["early_Jun-Jul"], w, color=SEAS["early_Jun-Jul"][1], label="Jun-Jul")
ax.bar(x + w / 2, d["late_Aug-Sep"], w, color=SEAS["late_Aug-Sep"][1], label="Aug-Sep")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [LAB[v] for v in ORDER], rotation=50, ha="right", fontsize=7)
ax.set_ylabel("SHAP R x W on landslide days (log-odds)")
ax.set_title("(d) SHAP: no consistent seasonal switch", loc="left", fontsize=9)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_ml_vs_pid.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {OUT / 'fig_ml_vs_pid.png'}")
