"""
028__fig_pid_components_rev_01.py   (new in revision 1)
Redundancy and synergy by month and all PID components by half-season.
Redundancy and synergy are null-corrected (shuffle-null mean subtracted).
Unique rainfall is I(R;L) minus the corrected redundancy.
Input : results/023__pid_components_rev_01/combined/components.csv
Output: results/028__fig_pid_components_rev_01/combined/fig_pid_components.png (+ .pdf)
"""
import importlib
import os
os.environ.setdefault("LS_PANEL", "combined")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
L3 = importlib.import_module("006__pid_synergy_rev_01")
OUT = L3.RESULTS / "028__fig_pid_components_rev_01" / L3.RUN
OUT.mkdir(parents=True, exist_ok=True)
c = pd.read_csv(L3.RESULTS / "023__pid_components_rev_01" / L3.RUN / "components.csv")
for k in ("value", "ci_lo", "ci_hi"):
    c[k] = c[k] - c.null_mean
MON = ["May", "Jun", "Jul", "Aug", "Sep", "Oct"]
RED, SYN, UR = "#c07a2c", "#2f6db3", "#c9c9c9"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.9), constrained_layout=True)
for ax, (rain, wet, title) in zip(axs.flat, [("imerg", "API", "(a) API, IMERG"), ("imerg", "A7", "(b) 7-day rainfall $A_7$, IMERG"),
                                             ("chirps", "API", "(c) API, CHIRPS")]):
    d = c[(c.rain == rain) & (c.wet_source == rain) & (c.wetness == wet)]
    for t, col, lab, dx in (("red_imin", RED, "Redundancy", -.07), ("syn_imin", SYN, "Synergy", .07)):
        q = d[d.term == t].set_index("season").loc[MON]
        x = np.arange(6) + dx
        ax.errorbar(x, q.value, yerr=[(q.value - q.ci_lo).clip(lower=0), (q.ci_hi - q.value).clip(lower=0)], fmt="o-", color=col, ms=4, lw=1.4, elinewidth=.8, capsize=2.5, label=lab)
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(6), MON); ax.set_ylim(-.06, .52)
    ax.set_ylabel("Information (mbit)"); ax.set_title(title, loc="left", fontsize=9); ax.legend(frameon=False, fontsize=7.5)
ax = axs[1, 1]
pos, ticks = 0, []
for wet, src, lab in (("API", "imerg", "API"), ("A7", "imerg", "$A_7$"), ("sm1_0-7cm", "model", "SM\n0–7 cm"), ("sm2_7-28cm", "model", "SM\n7–28 cm")):
    for s, a in (("Jun-Jul", "E"), ("Aug-Sep", "L")):
        q = c[(c.rain == "imerg") & (c.wet_source == src) & (c.wetness == wet) & (c.season == s)].set_index("term")
        i_r = q.value["I_R"] + q.null_mean["I_R"]       # the shuffle leaves I(R;L) unchanged: no correction
        q = q.value.copy()
        q["uniqR_imin"] = i_r - q["red_imin"]
        bot = 0
        for t, col, l in (("uniqR_imin", UR, "Unique rainfall"), ("red_imin", RED, "Redundancy"), ("syn_imin", SYN, "Synergy")):
            ax.bar(pos, q[t], bottom=bot, color=col, width=.8, label=l if pos == 0 else None); bot += q[t]
        ax.text(pos, bot + .015, a, ha="center", fontsize=7.5); pos += 1
    ticks.append((pos - 1.5, lab)); pos += .5
ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.set_ylim(0, 1.32)
ax.set_ylabel("Joint information (mbit)"); ax.set_title("(d) Components, Jun–Jul (E) and Aug–Sep (L)", loc="left", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
for e in ("png", "pdf"):
    fig.savefig(OUT / f"fig_pid_components.{e}", dpi=300)
print(c[(c.rain.isin(["imerg","chirps"])) & (c.wet_source == c.rain) & (c.wetness == "API") & c.term.isin(["red_imin", "syn_imin", "II"])].pivot_table(index=["rain", "term"], columns="season", values="value").round(3).to_string())
