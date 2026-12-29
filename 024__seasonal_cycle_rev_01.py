"""
024__seasonal_cycle_rev_01.py   (new in revision 1)
Overview of the drivers before the statistics: mean seasonal cycle
of rainfall, API and soil moisture over the record locations, landslide days
per month, and rain / wetness percentiles on landslide days and other days.

Input : <project>/004__build_event_panel/panel_combined.csv.gz
Output: results/024__seasonal_cycle_rev_01/combined/monthly_climatology.csv,
        event_percentiles.csv, fig_seasonal_cycle.png (+ .pdf)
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
OUT = L3.RESULTS / "024__seasonal_cycle_rev_01" / L3.RUN
SM = {"sm1_pre": "0–7 cm", "sm2_pre": "7–28 cm", "sm3_pre": "28–100 cm"}
COL = {"imerg": "#1f4e79", "chirps": "#c07a2a"}
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["R1_imerg", "R1_chirps", "R2_imerg", "R2_chirps", "API_imerg", "API_chirps", "A7_imerg", *SM]
    p = pd.read_csv(L3.IN, usecols=["loc_id", "date", "month", "year", "landslide", *cols], parse_dates=["date"])
    print("months in panel:", sorted(p.month.unique()))
    clim = p.groupby("month")[cols].mean()
    clim["landslide_days"] = p.groupby("month").landslide.sum()
    clim.round(4).to_csv(OUT / "monthly_climatology.csv")

    q = p[p.month.between(5, 10)].reset_index(drop=True)
    rng = np.random.default_rng(24)
    rows = []
    pc = {}
    for c in ["R2_imerg", "R2_chirps", "API_imerg", "API_chirps", "A7_imerg", *SM]:
        pc[c] = (q[c] + rng.uniform(0, 1e-9, len(q))).groupby(q.loc_id).rank(pct=True).to_numpy()
        for s, ms in {"Jun-Jul": [6, 7], "Aug-Sep": [8, 9]}.items():
            for ev in (0, 1):
                v = pc[c][q.month.isin(ms).to_numpy() & (q.landslide == ev).to_numpy()]
                v = v[~np.isnan(v)]
                rows.append({"variable": c, "season": s, "landslide_day": ev, "n": len(v),
                             **{f"p{k}": np.percentile(v, k) for k in (10, 25, 50, 75, 90)},
                             "share_below_median_%": 100 * (v < .5).mean(), "share_top5_%": 100 * (v >= .95).mean()})
    ev = pd.DataFrame(rows).round(3)
    ev.to_csv(OUT / "event_percentiles.csv", index=False)
    print(clim.round(3).to_string()); print(ev.to_string())

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(7.5, 5.8), constrained_layout=True)
    rows_ = fig.add_gridspec(2, 1)
    top, low = rows_[0].subgridspec(1, 2), rows_[1].subgridspec(1, 2, width_ratios=[1, 1.75])   # panel d carries the data values
    ax = np.array([[fig.add_subplot(g[0]), fig.add_subplot(g[1])] for g in (top, low)])
    doy = p.assign(doy=p.date.dt.day_of_year).query("doy<=365").groupby("doy")[cols].mean()
    x = pd.to_datetime("2015-01-01") + pd.to_timedelta(doy.index - 1, unit="D")
    ticks = pd.to_datetime([f"2015-{m:02d}-01" for m in range(1, 13)])
    for k, lab in (("imerg", "IMERG"), ("chirps", "CHIRPS")):
        ax[0, 0].plot(x, doy[f"R1_{k}"].rolling(7, center=True, min_periods=1).mean(), color=COL[k], label=lab)
        ax[0, 1].plot(x, doy[f"API_{k}"], color=COL[k], label=lab)
    for c, s in zip(SM, ("#8fb0d9", "#3a6ea5", "#1b3a5c")):
        ax[1, 0].plot(x, doy[c], color=s, label=SM[c])
    ax[0, 0].set(title="(a) Daily rainfall and landslide days", ylabel="Rainfall (mm day$^{-1}$, 7-day mean)")
    a2 = ax[0, 0].twinx()
    a2.bar(ticks + pd.Timedelta(days=14), clim.landslide_days.reindex(range(1, 13)).fillna(0), width=22, color="0.8", zorder=0)
    a2.set_ylabel("Landslide days per month (2007–2018)", color="0.4")
    ax[0, 0].set_zorder(a2.get_zorder() + 1); ax[0, 0].patch.set_visible(False)
    ax[0, 1].set(title="(b) Antecedent precipitation index", ylabel="API (mm)")
    ax[1, 0].set(title="(c) ERA5-Land soil moisture", ylabel="Soil moisture (m$^3$ m$^{-3}$)")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xticks(ticks[::2]); a.set_xticklabels(MON[::2]); a.legend(frameon=False, fontsize=8 if a is not ax[1, 0] else 7, loc="upper left", handlelength=2 if a is not ax[1, 0] else 1.1)
        if a is not ax[0, 0]:
            a.axvspan(pd.Timestamp("2015-06-01"), pd.Timestamp("2015-08-01"), color="#8fb0d9", alpha=.2, lw=0)
            a.axvspan(pd.Timestamp("2015-08-01"), pd.Timestamp("2015-10-01"), color="#1b3a5c", alpha=.15, lw=0)
    b = ax[1, 1]
    pos, lab = 0, []
    for c, nm in (("R2_imerg", "Trigger rain"), ("API_imerg", "API"), ("sm1_pre", "SM 0–7 cm")):
        for s, ms in (("Jun–Jul", [6, 7]), ("Aug–Sep", [8, 9])):
            for e, colr in ((0, "0.75"), (1, "#c0392b")):
                v = pc[c][q.month.isin(ms).to_numpy() & (q.landslide == e).to_numpy()]
                v = v[~np.isnan(v)]
                bp = b.boxplot(v, positions=[pos], widths=.92, whis=(10, 90), showfliers=False, patch_artist=True)
                bp["boxes"][0].set_facecolor(colr); bp["medians"][0].set_color("k")
                lo, md, hi = np.percentile(v, (10, 50, 90))     # values at the whisker ends and at the median
                b.text(pos, lo - .012, f"{lo:.2f}", ha="center", va="top", fontsize=6.3)
                b.text(pos, md - .012, f"{md:.2f}", ha="center", va="top", fontsize=6.3, fontweight="bold", color="w" if e else "k")
                b.text(pos, hi + .010, f"{hi:.2f}", ha="center", va="bottom", fontsize=6.3)
                pos += 1
            lab.append((pos - 1.5, f"{nm}\n{s}")); pos += .6
    b.set_xticks([l[0] for l in lab]); b.set_xticklabels([l[1] for l in lab], fontsize=7)
    b.set(title="(d) Landslide (red), other days (gray)", ylabel="Within-location percentile", ylim=(0, 1.07), xlim=(-.65, pos - .95), yticks=np.arange(0, 1.01, .2))
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"fig_seasonal_cycle.{e}", dpi=300)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
