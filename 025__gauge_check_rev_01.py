"""
025__gauge_check_rev_01.py   (new in revision 1)
Compares IMERG and CHIRPS with public NOAA Global Summary of the Day (GSOD)
rain gauges that share a 0.1 deg IMERG cell with a landslide record location,
2007-2018, June-July against August-September.

GSOD 24 h totals are reported in the morning, so the gauge day is compared with
the satellite UTC day at lag 0 and lag 1; one common lag is used for all sites.
Zero values flagged "I" (no precipitation report) or blank are not used.

Input : results/025__gauge_check_rev_01/gsod_raw/<year>_<usaf>.csv, isd-history.csv
        <project>/002 and 010 gee/*.csv (raw daily drivers)
Output: station_table.csv, season_metrics.csv, pooled.csv
"""
import importlib
import os
os.environ.setdefault("LS_PANEL", "combined")
import numpy as np
import pandas as pd
L3 = importlib.import_module("006__pid_synergy_rev_01")
ROOT, OUT = L3.ROOT, L3.RESULTS / "025__gauge_check_rev_01"
HALF = {"Jun-Jul": [6, 7], "Aug-Sep": [8, 9]}


def main():
    g = pd.concat([pd.read_csv(f, dtype={"STATION": str}).assign(usaf=f.stem.split("_")[1])
                   for f in sorted((OUT / "gsod_raw").glob("*.csv"))])
    fl = g.PRCP_ATTRIBUTES.astype(str).str.strip()
    g["date"] = pd.to_datetime(g.DATE)
    g["gauge"] = np.where((g.PRCP < 99) & fl.isin(list("ABCDEFG")), g.PRCP * 25.4, np.nan)
    st = pd.read_csv(OUT / "isd-history.csv", dtype=str)
    st = st[st.USAF.isin(g.usaf.unique()) & (st.WBAN == "99999")].drop_duplicates("USAF").set_index("USAF")
    loc = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "locations_combined.csv")
    pair = {}
    for u, r in st.iterrows():
        la, lo = float(r.LAT), float(r.LON)
        same = loc[(np.floor(loc.lat_r * 10 + 1e-6) == np.floor(la * 10 + 1e-6)) &
                   (np.floor(loc.lon_r * 10 + 1e-6) == np.floor(lo * 10 + 1e-6))]
        d = np.hypot((same.lat_r - la) * 111.2, (same.lon_r - lo) * 111.2 * np.cos(np.radians(la)))
        pair[u] = (same.loc_id[d.idxmin()], d.min())
    ids = {v[0] for v in pair.values()}
    files = [f for k in ("002__extract_daily_rain_soilmoisture", "010__merge_uglc_and_export")
             for f in (ROOT / k / "gee").glob("*.csv")]
    s = pd.concat([(lambda x: x[x.loc_id.isin(ids)])(pd.read_csv(f, usecols=["loc_id", "date", "imerg_mm", "chirps_mm"],
                                                                parse_dates=["date"])) for f in files])
    s = s.drop_duplicates(["loc_id", "date"])
    full = pd.date_range("2007-01-01", "2018-12-31")
    data = {}
    for u in pair:
        a = g[g.usaf == u].drop_duplicates("date").set_index("date").gauge.reindex(full)
        b = s[s.loc_id == pair[u][0]].set_index("date")[["imerg_mm", "chirps_mm"]].reindex(full)
        data[u] = pd.concat([a, b], axis=1)
    lagr = {k: np.mean([d.gauge.corr(d.imerg_mm.shift(k), method="spearman") for d in data.values()]) for k in (0, 1)}
    lag = max(lagr, key=lagr.get)
    print("mean daily Spearman r at lag 0/1:", lagr, "-> lag", lag)
    rows, pool, tab = [], [], []
    for u, d in data.items():
        x = pd.DataFrame({"gauge": d.gauge, "imerg": d.imerg_mm.shift(lag), "chirps": d.chirps_mm.shift(lag)})
        x[x.gauge.isna()] = np.nan
        two, seven = (x.rolling(k, min_periods=k).sum().round(6) for k in (2, 7))     # round: running sums leave errors of 1e-13 that break ties
        mon = x.index.month
        tab.append({"usaf": u, "name": st.loc[u, "STATION NAME"], "lat": st.loc[u, "LAT"], "lon": st.loc[u, "LON"],
                    "elev_m": float(st.loc[u, "ELEV(M)"]), "loc_id": pair[u][0], "dist_km": round(pair[u][1], 1),
                    "gauge_days_JunSep": int(x.gauge[mon.isin([6, 7, 8, 9])].notna().sum())})
        for h, ms in HALF.items():
            t, sv = two[mon.isin(ms)].dropna(), seven[mon.isin(ms)].dropna()
            if len(t) < 60:
                continue
            q = t.gauge.quantile(.95)
            for p in ("imerg", "chirps"):
                rows.append({"usaf": u, "name": st.loc[u, "STATION NAME"], "season": h, "product": p, "n_2day": len(t), "n_7day": len(sv),
                             "rho_2day": t.gauge.corr(t[p], method="spearman"),
                             "rho_7day": sv.gauge.corr(sv[p], method="spearman") if len(sv) >= 40 else np.nan,
                             "ratio_total": t[p].sum() / t.gauge.sum(),
                             "ratio_top5pct": t[p][t.gauge >= q].sum() / t.gauge[t.gauge >= q].sum(),
                             "hit_top10pct_%": 100 * (t[p].rank(pct=True)[t.gauge.rank(pct=True) > .9] > .9).mean()})
    m = pd.DataFrame(rows)
    pd.DataFrame(tab).to_csv(OUT / "station_table.csv", index=False)
    m.round(3).to_csv(OUT / "season_metrics.csv", index=False)
    v = ["rho_2day", "rho_7day", "ratio_total", "ratio_top5pct", "hit_top10pct_%"]
    pooled = m.groupby(["product", "season"])[v].agg(["median", "min", "max"]).round(3)
    pooled.to_csv(OUT / "pooled.csv")
    w = m.pivot(index=["usaf", "product"], columns="season", values=v)
    print(pd.DataFrame(tab).to_string()); print(m.round(2).to_string()); print(pooled.to_string())
    for p in ("imerg", "chirps"):
        for k in v:
            dd = (w[k]["Aug-Sep"] - w[k]["Jun-Jul"]).xs(p, level="product").dropna()
            print(p, k, "late-early median %.3f, stations up %d of %d" % (dd.median(), (dd > 0).sum(), len(dd)))


if __name__ == "__main__":
    main()
