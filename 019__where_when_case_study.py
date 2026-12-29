"""
019__where_when_case_study.py
Combines WHEN (daily rain + antecedent wetness hazard, 0.1 deg) with WHERE
(30 m susceptibility, 017) for the Bandarban - Cox's Bazar domain, and tests it
on two disasters: 12-13 June 2017 (catalogue events) and 6-7 August 2023
(NASA manual inventory; outside the 2007-2018 training years of WHEN).

WHEN model: XGBoost (monotone +1) on within-location percentiles of 2-day
trigger rain R2 and the antecedent precipitation index API (IMERG), trained on
the regional May-Oct panel (004, GLC+UGLC 2007-2018) WITHOUT any panel
location inside the domain (strict spatial hold-out). A rain-only model is
fitted the same way for comparison. Applied to every 0.1 deg cell and day
(018 drivers), percentiles within cell over May-Oct 2007-2023.

Tests
  T1 temporal, catalogue events 2007-2018 in the domain: percentile of the
     event-day hazard among all May-Oct days of that cell (rain-only vs
     rain+API)
  T2 temporal, 2023 (independent years): rank of 5-8 Aug 2023 in the domain
     daily hazard series
  T3 spatial, 2023 inventory vs domain-wide random negatives (016): ROC-AUC of
     susceptibility alone, hazard alone, and hazard x susceptibility
  T4 spatial, June 2017 catalogue events: combined-map percentile within each
     event's accuracy radius vs random domain points
Maps: combined hazard x susceptibility for 2017-06-12, 2017-06-13,
2023-08-06, 2023-08-07 (30 m GeoTIFF).

Usage (env 20_water_Landslide_special_issue): set LS_PANEL=combined, then
  python 019__where_when_case_study.py
Input : 018__gee_domain_daily_drivers/gee/*.csv, grid_cells.csv
        004__build_event_panel/panel_combined.csv.gz
        017__susceptibility_model/maps/susceptibility.tif
        016__gee_susceptibility_predictors/points.csv
        010__merge_uglc_and_export/events_combined.csv, locations_combined.csv
Output: 019__where_when_case_study/daily_hazard.csv.gz, t1_event_day_percentiles.csv,
        t2_2023_series.csv, summary.csv, maps/where_when_<date>.tif
"""
import glob
import importlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from pyproj import Transformer
from sklearn.metrics import roc_auc_score

P4 = importlib.import_module("004__build_event_panel")
L3 = importlib.import_module("006__pid_synergy_rev_01")
X13 = importlib.import_module("013__xgb_shap_interactions")

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem
(OUT / "maps").mkdir(parents=True, exist_ok=True)
DOMAIN = (92.00, 21.60, 92.70, 22.75)
SUSC = ROOT / "017__susceptibility_model" / "maps" / "susceptibility.tif"
MAP_DAYS = ["2017-06-12", "2017-06-13", "2023-08-06", "2023-08-07"]
rng = np.random.default_rng(19)
summary = []


def acc_km(s):
    s = str(s).strip().lower()
    if s == "exact":
        return 0.0
    m = re.fullmatch(r"(-?[\d.]+)\s*(km|m)", s)
    return np.nan if not m or float(m.group(1)) < 0 else float(m.group(1)) / (1 if m.group(2) == "km" else 1000)


def cell_of(lon, lat):
    return (np.floor((np.asarray(lon) - DOMAIN[0]) / 0.1).astype(int),
            np.floor((np.asarray(lat) - DOMAIN[1]) / 0.1).astype(int))


def train_when():
    p = pd.read_csv(L3.IN, parse_dates=["date"])
    p = p[p.month.between(5, 10)].reset_index(drop=True)
    locs = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "locations_combined.csv")
    inside = locs[locs.lon_r.between(DOMAIN[0], DOMAIN[2]) & locs.lat_r.between(DOMAIN[1], DOMAIN[3])].loc_id
    rp = L3.within_loc_pct(p, "R2_imerg")
    ap = L3.within_loc_pct(p, "API_imerg")
    keep = ~p.loc_id.isin(inside).to_numpy()
    y = p.landslide.to_numpy()[keep]
    m_r = X13.fit(rp[keep, None], y, [1])
    m_ra = X13.fit(np.column_stack([rp[keep], ap[keep]]), y, [1, 1])
    print(f"WHEN model: trained on {keep.sum():,} location-days, {int(y.sum())} events "
          f"({len(inside)} panel locations inside the domain held out)")
    return m_r, m_ra


def daily_hazard(m_r, m_ra):
    files = sorted(glob.glob(str(ROOT / "018__gee_domain_daily_drivers" / "gee" / "domain_drivers_*.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["date"] = pd.to_datetime(d.date)
    d = d.drop_duplicates(["loc_id", "date"])
    f = pd.concat({k: P4.features_for_location(g) for k, g in d.groupby("loc_id")},
                  names=["loc_id", "date"]).reset_index()
    f = f[(f.date >= "2007-01-01") & f.date.dt.month.between(5, 10)].reset_index(drop=True)
    f["rp"] = L3.within_loc_pct(f, "R2_imerg")
    f["ap"] = L3.within_loc_pct(f, "API_imerg")
    f["haz_rain"] = m_r.predict_proba(f[["rp"]].to_numpy())[:, 1]
    f["haz_rain_api"] = m_ra.predict_proba(f[["rp", "ap"]].to_numpy())[:, 1]
    for c in ("haz_rain", "haz_rain_api"):
        f[c + "_pct"] = f.groupby("loc_id")[c].rank(pct=True)
    g = pd.read_csv(ROOT / "018__gee_domain_daily_drivers" / "grid_cells.csv")
    f = f.merge(g, on="loc_id")
    f["ci"], f["cj"] = cell_of(f.lon_r, f.lat_r)
    f[["loc_id", "date", "lon_r", "lat_r", "ci", "cj", "R2_imerg", "API_imerg", "rp", "ap",
       "haz_rain", "haz_rain_api", "haz_rain_pct", "haz_rain_api_pct"]].round(6) \
        .to_csv(OUT / "daily_hazard.csv.gz", index=False, compression="gzip")
    print(f"Daily hazard: {f.loc_id.nunique()} cells x {f.date.nunique()} May-Oct days (2007-2023)")
    return f


def t1_catalogue(h):
    e = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "events_combined.csv", parse_dates=["date"])
    e = e[e.longitude.between(DOMAIN[0], DOMAIN[2]) & e.latitude.between(DOMAIN[1], DOMAIN[3])
          & e.date.dt.month.between(5, 10)].copy()
    e["ci"], e["cj"] = cell_of(e.longitude, e.latitude)
    m = e.merge(h, on=["ci", "cj", "date"], how="inner")
    m[["event_id", "date", "latitude", "longitude", "location_accuracy", "R2_imerg", "API_imerg",
       "haz_rain_pct", "haz_rain_api_pct"]].round(4).to_csv(OUT / "t1_event_day_percentiles.csv", index=False)
    for c in ("haz_rain_pct", "haz_rain_api_pct"):
        v = m[c]
        summary.append({"test": "T1 catalogue event days in domain", "model": c.replace("_pct", ""),
                        "n": len(v), "median_day_percentile": v.median(),
                        "share_top5pct_days": (v >= .95).mean(), "share_top1pct_days": (v >= .99).mean()})
    print(f"T1: {len(m)} catalogue event-days in domain; median day-percentile rain-only "
          f"{m.haz_rain_pct.median():.3f}, rain+API {m.haz_rain_api_pct.median():.3f}; top-5% days: "
          f"{(m.haz_rain_pct >= .95).mean():.2f} vs {(m.haz_rain_api_pct >= .95).mean():.2f}")


def t2_2023(h):
    s = h.groupby("date")[["haz_rain", "haz_rain_api"]].mean()
    s23 = s[s.index.year == 2023].copy()
    for c in ("haz_rain", "haz_rain_api"):
        s23[c + "_rank_2023"] = s23[c].rank(ascending=False).astype(int)
        s23[c + "_pct_all_years"] = s23[c].map(lambda v, c=c: (s[c] < v).mean())
    s23.round(6).to_csv(OUT / "t2_2023_series.csv")
    w = s23.loc["2023-08-05":"2023-08-08"]
    print("T2: domain-mean hazard, 5-8 Aug 2023 (rank among 184 May-Oct days of 2023 | percentile 2007-2023):")
    print(w[["haz_rain_rank_2023", "haz_rain_pct_all_years", "haz_rain_api_rank_2023",
             "haz_rain_api_pct_all_years"]].round(4).to_string())
    for c in ("haz_rain", "haz_rain_api"):
        summary.append({"test": "T2 best rank 5-8 Aug 2023 (of 184 days)", "model": c,
                        "n": 4, "best_rank_2023": int(w[c + "_rank_2023"].min()),
                        "max_pct_all_years": w[c + "_pct_all_years"].max()})


def pixel_cells(src):
    tf = Transformer.from_crs(src.crs, 4326, always_xy=True)
    rows, cols = np.mgrid[0:src.height, 0:src.width]
    xs, ys = rasterio.transform.xy(src.transform, rows.ravel(), cols.ravel())
    lon, lat = tf.transform(np.asarray(xs), np.asarray(ys))
    ci, cj = cell_of(lon, lat)
    return ci.reshape(src.height, src.width), cj.reshape(src.height, src.width)


def maps_and_spatial(h):
    with rasterio.open(SUSC) as src:
        susc = src.read(1).astype("float32")
        prof, tfm, crs = src.profile.copy(), src.transform, src.crs
        ci, cj = pixel_cells(src)
    valid = susc > -9999
    ncj, nci = int(cj.max()) + 1, int(ci.max()) + 1
    combos = {}
    for day in MAP_DAYS:
        hd = h[h.date == day]
        grid = np.full((nci + 1, ncj + 1), np.nan, np.float32)
        grid[hd.ci.to_numpy(), hd.cj.to_numpy()] = hd.haz_rain_api.to_numpy()
        hz = grid[np.clip(ci, 0, nci), np.clip(cj, 0, ncj)]
        comb = np.where(valid & np.isfinite(hz), hz * susc, -9999).astype("float32")
        combos[day] = (hz, comb)
        with rasterio.open(OUT / "maps" / f"where_when_{day}.tif", "w", **prof) as dst:
            dst.write(comb, 1)
    print(f"Maps written: {', '.join(MAP_DAYS)}")

    # T3: 2023 inventory vs domain-wide negatives
    pts = pd.read_csv(ROOT / "016__gee_susceptibility_predictors" / "points.csv")
    pts = pts[pts.set.isin(["pos", "neg"])]
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(pts.lon.to_numpy(), pts.lat.to_numpy())
    r, c = rasterio.transform.rowcol(tfm, x, y)
    r, c = np.clip(r, 0, susc.shape[0] - 1), np.clip(c, 0, susc.shape[1] - 1)
    lab = pts.landslide.to_numpy()
    for day in ("2023-08-06", "2023-08-07"):
        hz, comb = combos[day]
        s, hzv, cv = susc[r, c], hz[r, c], comb[r, c]
        ok = (s > -9999) & np.isfinite(hzv)
        res = {k: roc_auc_score(lab[ok], v[ok]) for k, v in
               (("susceptibility", s), ("hazard_day", hzv), ("hazard_x_susceptibility", cv))}
        for k, v in res.items():
            summary.append({"test": f"T3 2023 inventory vs domain negatives, {day}", "model": k,
                            "n": int(ok.sum()), "auc": v})
        print(f"T3 {day}: AUC susceptibility {res['susceptibility']:.3f} | hazard {res['hazard_day']:.3f} | "
              f"hazard x susceptibility {res['hazard_x_susceptibility']:.3f}  (n={ok.sum()})")

    # T4: June 2017 catalogue events, combined map within accuracy radius vs random points
    e = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "events_combined.csv", parse_dates=["date"])
    e = e[e.longitude.between(DOMAIN[0], DOMAIN[2]) & e.latitude.between(DOMAIN[1], DOMAIN[3])
          & e.date.isin(pd.to_datetime(["2017-06-12", "2017-06-13"]))]
    ex, ey = Transformer.from_crs(4326, crs, always_xy=True).transform(e.longitude.to_numpy(), e.latitude.to_numpy())
    rad = np.clip(e.location_accuracy.map(acc_km).fillna(10).to_numpy(), 1, 10) * 1000
    for name, arr_of in (("susceptibility", lambda d: susc), ("hazard_x_susceptibility", lambda d: combos[d][1])):
        vals, nulls = [], []
        for (d_, x_, y_, rr) in zip(e.date.dt.strftime("%Y-%m-%d"), ex, ey, rad):
            a = arr_of(d_)
            pg = np.where(a > -9999, a, np.nan)
            srt = np.sort(pg[np.isfinite(pg)])

            def mean_pct(xx, yy):
                rr_, cc_ = rasterio.transform.rowcol(tfm, xx, yy)
                k = int(np.ceil(rr / 30))
                w = pg[max(0, rr_ - k):rr_ + k + 1, max(0, cc_ - k):cc_ + k + 1]
                w = w[np.isfinite(w)]
                return np.searchsorted(srt, w).mean() / len(srt) if len(w) else np.nan
            vals.append(mean_pct(x_, y_))
            rx = rng.uniform(tfm.c, tfm.c + tfm.a * a.shape[1], 300)
            ry = rng.uniform(tfm.f + tfm.e * a.shape[0], tfm.f, 300)
            nulls.append(np.array([mean_pct(u, v) for u, v in zip(rx, ry)]))
        vals = np.array(vals)
        sims = [np.nanmean([nl[rng.integers(len(nl))] for nl in nulls]) for _ in range(3000)]
        p = (np.sum(np.array(sims) >= np.nanmean(vals)) + 1) / 3001
        summary.append({"test": "T4 June 2017 events (radius-mean percentile)", "model": name,
                        "n": int(np.isfinite(vals).sum()), "mean_percentile": np.nanmean(vals),
                        "random_mean": float(np.nanmean([np.nanmean(nl) for nl in nulls])), "p": p})
        print(f"T4 {name}: mean percentile {np.nanmean(vals):.3f} vs random "
              f"{np.nanmean([np.nanmean(nl) for nl in nulls]):.3f}, p = {p:.4f} (n={np.isfinite(vals).sum()})")


def main():
    m_r, m_ra = train_when()
    h = daily_hazard(m_r, m_ra)
    t1_catalogue(h)
    t2_2023(h)
    maps_and_spatial(h)
    pd.DataFrame(summary).round(4).to_csv(OUT / "summary.csv", index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
