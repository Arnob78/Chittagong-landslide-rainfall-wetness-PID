"""
004__build_event_panel.py
Turns the daily GEE driver series (002) into the location x day panel used by
the synergy (PID) analysis and the ML models.

For every location and day D (2007-01-01 .. 2017-12-31):
  landslide       1 if a GLC rain-triggered landslide was reported at that
                  location on local date D, else 0
  TRIGGER RAIN    R2_<p>  = rain on D-1 + D   (2-day window absorbs the
                  local-date vs UTC-day offset and the unknown hour of failure)
                  R1_<p>  = rain on D
  ANTECEDENT RAIN A<k>_<p> = rain summed over D-1-k .. D-2  (k = 3, 7, 14, 30),
                  i.e. strictly BEFORE the trigger window
                  API_<p> = exponential antecedent precipitation index up to D-2
  ANTECEDENT SOIL MOISTURE  SM*_pre = value on D-2, i.e. before the trigger
                  rain, so it is not contaminated by the rain it is paired with
  p = chirps | imerg | era5 (three rainfall products, for sensitivity tests)

Days D-1 and D+1 next to an event at the same location are dropped from the
negatives (date uncertainty), so they are neither 0 nor 1.

Input : 002__extract_daily_rain_soilmoisture/gee/daily_drivers_*.csv
        002__extract_daily_rain_soilmoisture/events_selected.csv
Output: 004__build_event_panel/panel.csv.gz
        004__build_event_panel/summary_event_vs_nonevent.csv

Combined catalog (GLC + new UGLC events, 2007-2018, from 010):
  set LS_PANEL=combined  ->  reads 002 + 010 GEE CSVs and 010 events_combined.csv,
  writes panel_combined.csv.gz and summary_event_vs_nonevent_combined.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
IN_DIR = ROOT / "002__extract_daily_rain_soilmoisture"
OUT = ROOT / Path(__file__).stem
OUT.mkdir(exist_ok=True)

TAG = os.environ.get("LS_PANEL", "")
SUF = f"_{TAG}" if TAG else ""
PANEL_START, PANEL_END = "2007-01-01", ("2018-12-31" if TAG == "combined" else "2017-12-31")
GEE_DIRS = [IN_DIR / "gee"] + ([ROOT / "010__merge_uglc_and_export" / "gee"] if TAG == "combined" else [])
EVENTS = (ROOT / "010__merge_uglc_and_export" / "events_combined.csv" if TAG == "combined"
          else IN_DIR / "events_selected.csv")
RAIN = {"chirps": "chirps_mm", "imerg": "imerg_mm", "era5": "era5_tp_mm"}
SM = {"swvl1": "sm1_pre", "swvl2": "sm2_pre", "swvl3": "sm3_pre",
      "smap_sfc": "smap_sfc_pre", "smap_rz": "smap_rz_pre"}
ANTE_WINDOWS = [3, 7, 14, 30]
API_K = 0.90          # daily decay constant of the exponential API
BUFFER_DAYS = 1       # drop D+-1 around events from the negatives


def season(month):
    return np.select([month.isin([3, 4, 5]), month.isin([6, 7]), month.isin([8, 9]),
                      month.isin([10, 11])],
                     ["pre_monsoon", "early_monsoon", "late_monsoon", "post_monsoon"],
                     default="dry")


def api(series, k):
    out = np.empty(len(series))
    acc = 0.0
    for i, v in enumerate(np.nan_to_num(series.to_numpy(), nan=0.0)):
        acc = k * acc + v
        out[i] = acc
    return out


def features_for_location(g):
    g = g.sort_values("date").set_index("date").asfreq("D")   # fills any gap as NaN
    f = pd.DataFrame(index=g.index)
    for p, col in RAIN.items():
        r = g[col]
        f[f"R1_{p}"] = r
        f[f"R2_{p}"] = r.rolling(2, min_periods=2).sum()
        past = r.shift(2)                                       # ends on D-2
        for k in ANTE_WINDOWS:
            f[f"A{k}_{p}"] = past.rolling(k, min_periods=k).sum()
        f[f"API_{p}"] = pd.Series(api(r, API_K), index=g.index).shift(2)
    for col, name in SM.items():
        f[name] = g[col].shift(2)
    return f


def main():
    files = sorted(f for g in GEE_DIRS for f in g.glob("*.csv"))
    if not files:
        raise SystemExit(f"No GEE CSVs found in {IN_DIR / 'gee'} - copy them from Drive first.")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    d = d.drop_duplicates(["loc_id", "date"])
    print(f"Read {len(files)} files: {len(d):,} rows, {d['loc_id'].nunique()} locations, "
          f"{d['date'].min():%Y-%m-%d} .. {d['date'].max():%Y-%m-%d}")
    missing = d[list(RAIN.values()) + ["swvl1"]].isna().mean()
    print("Missing share:", missing.round(4).to_dict())

    feats = pd.concat({loc: features_for_location(g) for loc, g in d.groupby("loc_id")},
                      names=["loc_id", "date"]).reset_index()
    feats = feats[feats["date"].between(PANEL_START, PANEL_END)]

    # ---- labels ----
    ev = pd.read_csv(EVENTS, parse_dates=["date"])
    ev_days = ev[["loc_id", "date"]].drop_duplicates()
    feats = feats.merge(ev_days.assign(landslide=1), on=["loc_id", "date"], how="left")
    feats["landslide"] = feats["landslide"].fillna(0).astype(int)

    near = pd.concat([ev_days.assign(date=ev_days["date"] + pd.Timedelta(days=s))
                      for s in range(-BUFFER_DAYS, BUFFER_DAYS + 1) if s != 0])
    near = near.merge(ev_days, on=["loc_id", "date"], how="left", indicator=True)
    near = near[near["_merge"] == "left_only"][["loc_id", "date"]].drop_duplicates()
    feats = feats.merge(near.assign(_drop=1), on=["loc_id", "date"], how="left")
    n_drop = int(feats["_drop"].notna().sum())
    feats = feats[feats["_drop"].isna()].drop(columns="_drop")

    feats["month"] = feats["date"].dt.month
    feats["season"] = season(feats["month"])
    feats["year"] = feats["date"].dt.year

    feats.to_csv(OUT / f"panel{SUF}.csv.gz", index=False, compression="gzip")
    n_pos = int(feats["landslide"].sum())
    print(f"\nPanel: {len(feats):,} rows | landslide days = {n_pos} "
          f"({n_pos / len(feats):.5%}) | dropped {n_drop} buffer days")
    print("Event days by season:", feats.loc[feats.landslide == 1, "season"].value_counts().to_dict())

    # ---- quick signal check: event vs non-event, monsoon days only ----
    mon = feats[feats["month"].between(5, 10)]
    cols = ["R2_imerg", "R2_chirps", "A7_imerg", "A30_imerg", "API_imerg",
            "sm1_pre", "sm2_pre", "sm3_pre", "smap_rz_pre"]
    summ = mon.groupby("landslide")[cols].median().T
    summ.columns = ["non_event_median", "event_median"]
    summ["ratio"] = summ["event_median"] / summ["non_event_median"]
    summ.to_csv(OUT / f"summary_event_vs_nonevent{SUF}.csv")
    print("\nMay-Oct medians, event vs non-event days:")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
