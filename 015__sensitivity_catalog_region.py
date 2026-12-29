"""
015__sensitivity_catalog_region.py
Robustness of the main result to the landslide catalogue: is the June-July
value of short-memory wetness (and its loss in Aug-Sep) an artefact of
poorly located news-based events, of one catalogue, or of one country?

Event subsets (the panel is kept; landslide days of EXCLUDED events are
dropped, not relabelled 0, because they are real events with uncertain
location):
  all        all 699 May-Oct events (reference, = 006/011/013)
  acc<=5km   location accuracy <= 5 km (GLC "exact/1km/5km", UGLC <= 5000 m);
             unknown accuracy excluded
  GLC        NASA Global Landslide Catalog only
  UGLC       new UGLC events only (COOLR + GFLD, not in GLC)
  Bangladesh / India   by the country of the location's events
For each subset, wetness variable (API, A7, sm1, sm3) and season half:
  PID (discrete tail4, IMERG): I_W, I(W;L|R) = I_RW - I_R, II null-corrected;
      late-minus-early dII with a date-cluster bootstrap p-value
  ML  (XGBoost, leave-one-year-out): out-of-sample gain = I(W;L|R) estimate,
      with a date-cluster bootstrap CI; ROC-AUC rain-only vs rain+W

Usage (env 20_water_Landslide_special_issue): set LS_PANEL=combined, then
  python 015__sensitivity_catalog_region.py
Input : 004__build_event_panel/panel_combined.csv.gz
        010__merge_uglc_and_export/events_combined.csv
Output: 015__sensitivity_catalog_region/<run>/sensitivity.csv
"""
import importlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

L3 = importlib.import_module("006__pid_synergy_rev_01")
S11 = importlib.import_module("011__seasonal_switch_test")
X13 = importlib.import_module("013__xgb_shap_interactions")

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem / (L3.RUN or "glc")
OUT.mkdir(parents=True, exist_ok=True)
RAIN = "imerg"
WET = {"API": "API_imerg", "A7": "A7_imerg", "sm1_0-7cm": "sm1_pre", "sm3_28-100cm": "sm3_pre"}
HALVES = {"early_Jun-Jul": [6, 7], "late_Aug-Sep": [8, 9]}
N_BOOT = 300
rng = np.random.default_rng(15)


def acc_km(s):
    s = str(s).strip().lower()
    if s == "exact":
        return 0.0
    m = re.fullmatch(r"(-?[\d.]+)\s*(km|m)", s)
    if not m or float(m.group(1)) < 0:
        return np.nan
    return float(m.group(1)) / (1 if m.group(2) == "km" else 1000)


def event_subsets(ev):
    ev = ev.copy()
    ev["acc_km"] = ev.location_accuracy.map(acc_km)
    ev["src"] = np.where(ev.source.str.startswith("GLC"), "GLC", "UGLC")
    ctry = ev.dropna(subset=["country_name"]).groupby("loc_id").country_name.agg(lambda s: s.mode()[0])
    ev["loc_country"] = ev.loc_id.map(ctry).fillna("")
    keep = {"all": np.ones(len(ev), bool), "acc<=5km": (ev.acc_km <= 5).to_numpy(),
            "GLC": (ev.src == "GLC").to_numpy(), "UGLC": (ev.src == "UGLC").to_numpy(),
            "Bangladesh": (ev.loc_country == "Bangladesh").to_numpy(),
            "India": (ev.loc_country == "India").to_numpy()}
    return ev, keep


def pid_terms(M):
    t = L3.pid_discrete(M.reshape(S11.K, S11.K, 2).astype(float))
    return t["II"], t["I_W"], t["I_RW"] - t["I_R"]


def main():
    t0 = time.time()
    p = pd.read_csv(L3.IN, parse_dates=["date"])
    p = p[p["month"].between(5, 10) & (p["year"] <= L3.MAXYEAR)].reset_index(drop=True)
    ev = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "events_combined.csv", parse_dates=["date"])
    ev, keep = event_subsets(ev)
    rp_all = L3.within_loc_pct(p, f"R2_{RAIN}")
    wp_all = {w: L3.within_loc_pct(p, c) for w, c in WET.items()}
    key = p.loc_id + "|" + p.date.dt.strftime("%Y-%m-%d")
    loc_country = ev.groupby("loc_id").loc_country.first()
    p_country = p.loc_id.map(loc_country).fillna("").to_numpy()

    rows = []
    for sub, k in keep.items():
        kept = set(ev.loc[k, "loc_id"] + "|" + ev.loc[k, "date"].dt.strftime("%Y-%m-%d"))
        is_ev = p.landslide.to_numpy() == 1
        row_ok = ~is_ev | key.isin(kept).to_numpy()            # drop excluded event days
        if sub in ("Bangladesh", "India"):
            row_ok &= p_country == sub                          # region = locations of that country
        y_all = p.landslide.to_numpy()
        n_ev = int(y_all[row_ok].sum())
        print(f"\n[{sub}] {row_ok.sum():,} location-days, {n_ev} events "
              f"(early {int(y_all[row_ok & p.month.isin([6, 7]).to_numpy()].sum())}, "
              f"late {int(y_all[row_ok & p.month.isin([8, 9]).to_numpy()].sum())})")
        for wname in WET:
            res = {"subset": sub, "wetness": wname, "n_events": n_ev}
            boots = {}
            # ---- PID per half ----
            for h, months in HALVES.items():
                m = row_ok & p.month.isin(months).to_numpy()
                rp, wp, y = rp_all[m], wp_all[wname][m], y_all[m]
                M, ii, null, _ = S11.season_block(rp, wp, y, p.date.to_numpy()[m], p.year.to_numpy()[m],
                                                  pd.factorize(p.loc_id[m])[0])
                ii_, iw, iwr = pid_terms(M.sum(0))
                res.update({f"n_ev_{h[:5]}": int(y.sum()), f"pid_IW_{h[:5]}": iw * 1e3,
                            f"pid_IWgivenR_{h[:5]}": iwr * 1e3, f"pid_IIcorr_{h[:5]}": (ii - null) * 1e3})
                bb = []
                for _ in range(N_BOOT):
                    w = np.bincount(rng.integers(0, len(M), len(M)), minlength=len(M))
                    bb.append(S11.ii_counts((w[:, None] * M).sum(0)) - null)
                boots[h] = np.array(bb)
            d = boots["late_Aug-Sep"] - boots["early_Jun-Jul"]
            res["pid_dII"] = res["pid_IIcorr_late_"] - res["pid_IIcorr_early"]
            res["pid_dII_p"] = (np.sum(d <= 0) + 1) / (N_BOOT + 1)

            # ---- ML leave-one-year-out gain per half ----
            idx = np.where(row_ok)[0]
            y = y_all[idx]
            X0 = rp_all[idx, None]
            X1 = np.column_stack([rp_all[idx], wp_all[wname][idx]])
            yrs = p.year.to_numpy()[idx]
            o0 = X13.loyo_oof(X0, y, yrs, [1])
            o1 = X13.loyo_oof(X1, y, yrs, [1, 1])
            for h, months in HALVES.items():
                m = ~np.isnan(o0) & ~np.isnan(o1) & p.month.isin(months).to_numpy()[idx]
                if y[m].sum() < 15:
                    continue
                dl = (X13.ll(o0[m], y[m]) - X13.ll(o1[m], y[m])) / np.log(2)
                dd = pd.factorize(p.date.to_numpy()[idx][m])[0]
                per, cnt = np.bincount(dd, weights=dl), np.bincount(dd)
                bs = []
                for _ in range(N_BOOT):
                    w = np.bincount(rng.integers(0, len(per), len(per)), minlength=len(per))
                    bs.append((w * per).sum() / (w * cnt).sum())
                res.update({f"ml_gain_{h[:5]}": dl.mean() * 1e3,
                            f"ml_gain_lo_{h[:5]}": np.percentile(bs, 2.5) * 1e3,
                            f"ml_gain_hi_{h[:5]}": np.percentile(bs, 97.5) * 1e3,
                            f"ml_gain_p_{h[:5]}": (np.sum(np.array(bs) <= 0) + 1) / (N_BOOT + 1),
                            f"auc_M0_{h[:5]}": roc_auc_score(y[m], o0[m]),
                            f"auc_M1_{h[:5]}": roc_auc_score(y[m], o1[m])})
            rows.append(res)
            print(f"  {wname:13s} PID IW|R early {res['pid_IWgivenR_early']:.3f} late {res['pid_IWgivenR_late_']:.3f} "
                  f"dII {res['pid_dII']:+.3f} (p={res['pid_dII_p']:.3f}) | ML gain early "
                  f"{res.get('ml_gain_early', np.nan):+.3f} (p={res.get('ml_gain_p_early', np.nan):.3f}) late "
                  f"{res.get('ml_gain_late_', np.nan):+.3f}   ({time.time() - t0:.0f}s)")

    out = pd.DataFrame(rows).round(4)
    out.columns = [c.replace("_late_", "_late").replace("late__", "late_") for c in out.columns]
    out.to_csv(OUT / "sensitivity.csv", index=False)
    print(f"\nSaved {OUT / 'sensitivity.csv'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
