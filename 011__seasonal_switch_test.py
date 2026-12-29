"""
011__seasonal_switch_test.py
Formal test of the early- vs late-monsoon switch seen in 006 (combined
GLC+UGLC catalog): is the interaction information II = Syn - Red between
trigger rain and antecedent wetness larger in Aug-Sep than in Jun-Jul?

For every wetness variable (ordered shallow/short-memory -> deep/long-memory):
  II_early, II_late   discrete PID (tail4 bins), bias-corrected by subtracting
                      the mean of a within-location shuffle null (wetness
                      shuffled across days at the same location, rain kept)
  dII = II_late,corr - II_early,corr
  CI / p (one-sided, H1: dII > 0) from
    (a) date-cluster bootstrap, each season resampled on its own dates
    (b) year-block bootstrap, whole years resampled jointly for both seasons
        (keeps inter-annual co-variation; only 12 years, so wider)
  + Gaussian-copula (GCMI) II and dII as an estimator check
Percentile scopes: "MayOct" = within-location percentile over May-Oct (as 006);
"season" = recomputed within location x season half (removes the fact that
late-season soils sit higher in the May-Oct distribution).
Monthly GCMI II profile (May..Oct) for the figure.

Usage (env 20_water_Landslide_special_issue): set LS_PANEL=combined, then
  python 011__seasonal_switch_test.py
Input : 004__build_event_panel/panel_combined.csv.gz
Output: 011__seasonal_switch_test/<run>/seasonal_switch.csv, monthly_profile.csv
"""
import os
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

L3 = importlib.import_module("006__pid_synergy_rev_01")

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem / (L3.RUN or "glc")
OUT.mkdir(parents=True, exist_ok=True)

EDGES = L3.BINS["tail4"]
K = len(EDGES) - 1
C = K * K * 2
N_BOOT, N_NULL, N_BOOT_G = 500, 50, 200
RAINS = ["imerg", "chirps"]
WET = {  # shallow / short memory  ->  deep / long memory
    "sm1_0-7cm": "sm1_pre", "API": "API_{p}", "A7": "A7_{p}", "sm2_7-28cm": "sm2_pre",
    "A30": "A30_{p}", "sm3_28-100cm": "sm3_pre", "smap_rootzone": "smap_rz_pre"}
HALVES = {"early": [6, 7], "late": [8, 9]}
rng = np.random.default_rng(11)


def pct_by(df, col, keys):
    x = df[col] + rng.uniform(0, 1e-9, len(df))
    return x.groupby([df[k] for k in keys]).rank(pct=True).to_numpy()


def shuffle_within(values, groups):
    """Random permutation of values within each group (vectorised)."""
    order = np.argsort(groups, kind="stable")
    perm = np.lexsort((rng.random(len(values)), groups))
    out = np.empty_like(values)
    out[order] = values[perm]
    return out


def ii_counts(M):
    return L3.pid_discrete(M.reshape(K, K, 2).astype(float))["II"]


def season_block(rp, wp, y, d, yr, loc):
    """Per-date count matrix, point II, null mean, and year index per date."""
    _, dd = np.unique(d, return_inverse=True)
    nd = dd.max() + 1
    cell = (L3.to_bins(rp, EDGES) * K + L3.to_bins(wp, EDGES)) * 2 + y
    M = np.bincount(dd * C + cell, minlength=nd * C).reshape(nd, C)
    rb = L3.to_bins(rp, EDGES) * K
    null = np.mean([ii_counts(np.bincount((rb + L3.to_bins(shuffle_within(wp, loc), EDGES)) * 2 + y,
                                          minlength=C)) for _ in range(N_NULL)])
    yr_of_date = pd.Series(yr).groupby(dd).first().to_numpy()
    return M, ii_counts(M.sum(0)), null, yr_of_date


def gcmi_ii(zr, zw, y, w):
    """zr, zw: copula-normalised percentiles (L3.copnorm)."""
    return L3.pid_gcmi(zr, zw, y, w)["II"]


def main():
    p = pd.read_csv(L3.IN, parse_dates=["date"])
    p = p[p["month"].between(5, 10) & (p["year"] <= L3.MAXYEAR)].reset_index(drop=True)
    p["half"] = np.select([p.month.isin(HALVES["early"]), p.month.isin(HALVES["late"])],
                          ["early", "late"], "other")
    print(f"[{L3.RUN or 'GLC'}] May-Oct {len(p):,} location-days, events by half:",
          p[p.landslide == 1].half.value_counts().to_dict())
    y_all = p.landslide.to_numpy()
    d_all = p.date.to_numpy()
    yr_all = p.year.to_numpy()
    loc_all = pd.factorize(p.loc_id)[0]
    years = np.unique(yr_all)

    rows, monthly = [], []
    for rain in RAINS:
        for scope in ["MayOct", "season"]:
            keys = ["loc_id"] if scope == "MayOct" else ["loc_id", "half"]
            rpct = pct_by(p, f"R2_{rain}", keys)
            for wname, wcol in WET.items():
                c = wcol.format(p=rain)
                ok = p[c].notna().to_numpy()
                wpct = np.full(len(p), np.nan)
                wpct[ok] = pct_by(p[ok], c, keys)
                blk, gc = {}, {}
                for h, months in HALVES.items():
                    m = ok & p.month.isin(months).to_numpy()
                    blk[h] = season_block(rpct[m], wpct[m], y_all[m], d_all[m], yr_all[m], loc_all[m])
                    gc[h] = (L3.copnorm(rpct[m]), L3.copnorm(wpct[m]), y_all[m], pd.factorize(d_all[m])[0])
                corr = {h: blk[h][1] - blk[h][2] for h in HALVES}
                dII = corr["late"] - corr["early"]

                # (a) date-cluster bootstrap
                bd = []
                for _ in range(N_BOOT):
                    v = {}
                    for h in HALVES:
                        M = blk[h][0]
                        w = np.bincount(rng.integers(0, len(M), len(M)), minlength=len(M))
                        v[h] = ii_counts((w[:, None] * M).sum(0)) - blk[h][2]
                    bd.append(v["late"] - v["early"])
                bd = np.array(bd)
                # (b) year-block bootstrap (same years drawn for both halves)
                by = []
                for _ in range(N_BOOT):
                    draw = rng.choice(years, len(years))
                    cnt = pd.Series(draw).value_counts()
                    v = {}
                    for h in HALVES:
                        M, _, null, yod = blk[h]
                        w = pd.Series(yod).map(cnt).fillna(0).to_numpy()
                        v[h] = ii_counts((w[:, None] * M).sum(0)) - null
                    by.append(v["late"] - v["early"])
                by = np.array(by)
                # GCMI check, date-cluster bootstrap
                g_pt = {h: gcmi_ii(*gc[h][:3], np.ones(len(gc[h][2]))) for h in HALVES}
                gb = []
                for _ in range(N_BOOT_G):
                    v = {}
                    for h in HALVES:
                        rp, wp, y, dd = gc[h]
                        nd = dd.max() + 1
                        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[dd].astype(float)
                        v[h] = gcmi_ii(rp, wp, y, w)
                    gb.append(v["late"] - v["early"])
                gb = np.array(gb)

                rows.append({
                    "rain": rain, "pct_scope": scope, "wetness": wname,
                    "n_ev_early": int(y_all[ok & (p.half == "early").to_numpy()].sum()),
                    "n_ev_late": int(y_all[ok & (p.half == "late").to_numpy()].sum()),
                    "II_early_corr": corr["early"] * 1e3, "II_late_corr": corr["late"] * 1e3,
                    "dII": dII * 1e3,
                    "dII_ci_lo_date": np.percentile(bd, 2.5) * 1e3, "dII_ci_hi_date": np.percentile(bd, 97.5) * 1e3,
                    "p_date": (np.sum(bd <= 0) + 1) / (N_BOOT + 1),
                    "dII_ci_lo_year": np.percentile(by, 2.5) * 1e3, "dII_ci_hi_year": np.percentile(by, 97.5) * 1e3,
                    "p_year": (np.sum(by <= 0) + 1) / (N_BOOT + 1),
                    "gcmi_II_early": g_pt["early"] * 1e3, "gcmi_II_late": g_pt["late"] * 1e3,
                    "gcmi_dII": (g_pt["late"] - g_pt["early"]) * 1e3,
                    "gcmi_dII_ci_lo": np.percentile(gb, 2.5) * 1e3, "gcmi_dII_ci_hi": np.percentile(gb, 97.5) * 1e3,
                    "gcmi_p": (np.sum(gb <= 0) + 1) / (N_BOOT_G + 1)})

                # monthly GCMI profile (main config only)
                if scope == "MayOct":
                    for mo in range(5, 11):
                        m = ok & (p.month == mo).to_numpy()
                        ne = int(y_all[m].sum())
                        if ne < 20:
                            continue
                        rp, wp, y = L3.copnorm(rpct[m]), L3.copnorm(wpct[m]), y_all[m]
                        dd = pd.factorize(d_all[m])[0]
                        nd = dd.max() + 1
                        pt = gcmi_ii(rp, wp, y, np.ones(len(y)))
                        bs = [gcmi_ii(rp, wp, y, np.bincount(rng.integers(0, nd, nd), minlength=nd)[dd].astype(float))
                              for _ in range(100)]
                        monthly.append({"rain": rain, "wetness": wname, "month": mo, "n_events": ne,
                                        "gcmi_II": pt * 1e3, "ci_lo": np.percentile(bs, 2.5) * 1e3,
                                        "ci_hi": np.percentile(bs, 97.5) * 1e3})
                print(f"  {rain:6s} {scope:6s} {wname:14s} dII={dII * 1e3:+.3f} mbits  "
                      f"p_date={rows[-1]['p_date']:.3f} p_year={rows[-1]['p_year']:.3f} "
                      f"gcmi_dII={rows[-1]['gcmi_dII']:+.3f} p={rows[-1]['gcmi_p']:.3f}")

    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "seasonal_switch.csv", index=False)
    pd.DataFrame(monthly).round(4).to_csv(OUT / "monthly_profile.csv", index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
