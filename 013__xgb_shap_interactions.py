"""
013__xgb_shap_interactions.py
Explainable-AI counterpart of the PID analysis (006/011): does a machine-
learning model gain anything from antecedent wetness once trigger rain is
known, and does that gain change between early (Jun-Jul) and late (Aug-Sep)
monsoon?

Features: within-location percentiles over May-Oct (as in 006), so ML and PID
see exactly the same inputs.
  R  = 2-day trigger rain (IMERG; CHIRPS as check)
  W  = one antecedent wetness variable (sm1, sm2, sm3, API, A7, A30, SMAP rz)

A. Out-of-sample information gain (leave-one-year-out CV, 2007-2018):
   M0 = XGBoost(R)      M1 = XGBoost(R, W)
   gain = mean over location-days of [logloss(M0) - logloss(M1)] / ln 2
        = out-of-sample estimate of I(W; L | R) = UniqueW + Synergy (bits per
          location-day; reported in mbits, same units as PID)
   computed for May-Oct, Jun-Jul and Aug-Sep, with a date-cluster bootstrap CI.
   Also ROC-AUC and average precision (PR-AUC) of M0 and M1.
   PID plug-in comparison: I(R,W;L) - I(R;L) from 006 (same season, same rain).
B. SHAP interaction values (TreeSHAP) of a model trained on all years:
   mean R x W interaction on landslide days, early vs late, and mean |R x W|.
Monotone constraints (+1 on R and W: wetter / more rain never lowers risk)
keep the trees physically plausible; max_depth 3.
SMAP root zone exists only from 2015-04, so its CV uses 2015-2018 only.

Usage (env 20_water_Landslide_special_issue): set LS_PANEL=combined, then
  python 013__xgb_shap_interactions.py
Input : 004__build_event_panel/panel_combined.csv.gz
        results/006__pid_synergy_rev_01/combined/pid_results.csv
Output: 013__xgb_shap_interactions/<run>/info_gain.csv, shap_interactions.csv,
        shap_sample_<rain>_<wetness>.csv.gz (for figures), oof_predictions.csv.gz
"""
import importlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

L3 = importlib.import_module("006__pid_synergy_rev_01")

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem / (L3.RUN or "glc")
OUT.mkdir(parents=True, exist_ok=True)

RAINS = ["imerg", "chirps"]
WET = {"sm1_0-7cm": "sm1_pre", "API": "API_{p}", "A7": "A7_{p}", "sm2_7-28cm": "sm2_pre",
       "A30": "A30_{p}", "sm3_28-100cm": "sm3_pre", "smap_rootzone": "smap_rz_pre"}
HALVES = {"May-Oct": list(range(5, 11)), "early_Jun-Jul": [6, 7], "late_Aug-Sep": [8, 9]}
PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=0.2,
              subsample=0.8, colsample_bytree=1.0, reg_lambda=1.0, tree_method="hist",
              objective="binary:logistic", eval_metric="logloss", n_jobs=-1, random_state=0)
N_BOOT = 500
N_SHAP_NEG = 40000           # negatives per season half for SHAP (all positives kept)
rng = np.random.default_rng(13)


def fit(X, y, mono):
    m = xgb.XGBClassifier(**PARAMS, monotone_constraints=tuple(mono))
    return m.fit(X, y)


def loyo_oof(X, y, years, mono):
    """Leave-one-year-out out-of-fold probabilities."""
    oof = np.full(len(y), np.nan)
    for yr in np.unique(years):
        te = years == yr
        if y[~te].sum() < 20 or y[te].sum() == 0:
            continue
        oof[te] = fit(X[~te], y[~te], mono).predict_proba(X[te])[:, 1]
    return oof


def ll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    t0 = time.time()
    p = pd.read_csv(L3.IN, parse_dates=["date"])
    p = p[p["month"].between(5, 10) & (p["year"] <= L3.MAXYEAR)].reset_index(drop=True)
    print(f"[{L3.RUN or 'GLC'}] May-Oct {len(p):,} location-days, {int(p.landslide.sum())} events")
    y_all = p.landslide.to_numpy()
    yr_all = p.year.to_numpy()
    mo_all = p.month.to_numpy()
    d_all = pd.factorize(p.date)[0]

    pid = pd.read_csv(ROOT / "results" / "006__pid_synergy_rev_01" / (L3.RUN or "") / "pid_results.csv")
    pid = pid[(pid.estimator == "discrete_tail4") & pid.term.isin(["I_RW", "I_R"])] \
        .pivot_table(index=["season", "rain", "wetness"], columns="term", values="value")
    pid_gain = (pid["I_RW"] - pid["I_R"]) * 1e3   # mbits

    gain_rows, shap_rows, oof_store = [], [], {}
    for rain in RAINS:
        rp = L3.within_loc_pct(p, f"R2_{rain}")
        for wname, wcol in WET.items():
            c = wcol.format(p=rain)
            ok = p[c].notna().to_numpy()
            wp = np.full(len(p), np.nan)
            wp[ok] = L3.within_loc_pct(p[ok], c)
            idx = np.where(ok)[0]
            X0, X1 = rp[idx, None], np.column_stack([rp[idx], wp[idx]])
            y, yrs = y_all[idx], yr_all[idx]

            o0 = loyo_oof(X0, y, yrs, [1])
            o1 = loyo_oof(X1, y, yrs, [1, 1])
            oof_store[f"{rain}|{wname}|M0"] = (idx, o0)
            oof_store[f"{rain}|{wname}|M1"] = (idx, o1)
            valid = ~np.isnan(o0) & ~np.isnan(o1)

            for half, months in HALVES.items():
                m = valid & np.isin(mo_all[idx], months)
                yy = y[m]
                if yy.sum() < 20:
                    continue
                dl = (ll(o0[m], yy) - ll(o1[m], yy)) / np.log(2)      # bits per location-day
                dd = pd.factorize(d_all[idx][m])[0]
                per_date = np.bincount(dd, weights=dl)
                n_per_date = np.bincount(dd)
                bs = []
                nd = len(per_date)
                for _ in range(N_BOOT):
                    w = np.bincount(rng.integers(0, nd, nd), minlength=nd)
                    bs.append((w * per_date).sum() / (w * n_per_date).sum())
                bs = np.array(bs)
                pg = pid_gain.get((half, rain, wname), np.nan)
                gain_rows.append({
                    "rain": rain, "wetness": wname, "season": half,
                    "n_days": int(m.sum()), "n_events": int(yy.sum()),
                    "gain_mbits": dl.mean() * 1e3,
                    "gain_ci_lo": np.percentile(bs, 2.5) * 1e3, "gain_ci_hi": np.percentile(bs, 97.5) * 1e3,
                    "p_gain_le0": (np.sum(bs <= 0) + 1) / (N_BOOT + 1),
                    "pid_IWgivenR_mbits": pg,
                    "auc_M0": roc_auc_score(yy, o0[m]), "auc_M1": roc_auc_score(yy, o1[m]),
                    "ap_M0": average_precision_score(yy, o0[m]), "ap_M1": average_precision_score(yy, o1[m]),
                    "base_rate": yy.mean()})

            # ---- B. SHAP interactions, model on all years ----
            model = fit(X1, y, [1, 1])
            mon = mo_all[idx]
            pick = []
            for half in ["early_Jun-Jul", "late_Aug-Sep"]:
                hm = np.isin(mon, HALVES[half])
                pos = np.where(hm & (y == 1))[0]
                neg = np.where(hm & (y == 0))[0]
                neg = rng.choice(neg, min(N_SHAP_NEG, len(neg)), replace=False)
                pick.append(np.r_[pos, neg])
            pick = np.concatenate(pick)
            iv = shap.TreeExplainer(model).shap_interaction_values(X1[pick])
            inter = 2 * iv[:, 0, 1]                     # R x W (both off-diagonal halves)
            samp = pd.DataFrame({"rain_pct": X1[pick, 0], "wet_pct": X1[pick, 1], "landslide": y[pick],
                                 "month": mon[pick], "shap_RxW": inter,
                                 "shap_R": iv[:, 0, 0], "shap_W": iv[:, 1, 1]})
            samp.to_csv(OUT / f"shap_sample_{rain}_{wname}.csv.gz", index=False, compression="gzip")
            for half in ["early_Jun-Jul", "late_Aug-Sep"]:
                s = samp[samp.month.isin(HALVES[half])]
                ev = s[s.landslide == 1]
                shap_rows.append({"rain": rain, "wetness": wname, "season": half, "n_events": len(ev),
                                  "mean_RxW_events": ev.shap_RxW.mean(),
                                  "mean_W_main_events": ev.shap_W.mean(),
                                  "mean_abs_RxW_all": s.shap_RxW.abs().mean(),
                                  "mean_abs_R_main_all": s.shap_R.abs().mean(),
                                  "mean_abs_W_main_all": s.shap_W.abs().mean()})
            g = [r for r in gain_rows if r["rain"] == rain and r["wetness"] == wname]
            print(f"  {rain:6s} {wname:14s} " + "  ".join(
                f"{r['season'][:5]} gain={r['gain_mbits']:+.3f} [{r['gain_ci_lo']:+.3f},{r['gain_ci_hi']:+.3f}] "
                f"pid={r['pid_IWgivenR_mbits']:.3f}" for r in g) + f"   ({time.time() - t0:.0f}s)")

    gain = pd.DataFrame(gain_rows)
    gain.round(5).to_csv(OUT / "info_gain.csv", index=False)
    sh = pd.DataFrame(shap_rows)
    sh.round(5).to_csv(OUT / "shap_interactions.csv", index=False)
    oof = pd.DataFrame({"row": np.arange(len(p)), "loc_id": p.loc_id, "date": p.date, "landslide": y_all})
    for k, (idx, o) in oof_store.items():
        col = np.full(len(p), np.nan)
        col[idx] = o
        oof[k.replace("|", "__")] = col
    oof.to_csv(OUT / "oof_predictions.csv.gz", index=False, compression="gzip")

    ok = gain.dropna(subset=["pid_IWgivenR_mbits"])
    if len(ok) > 3:
        print(f"\nML gain vs PID I(W;L|R): Spearman rho = "
              f"{ok.gain_mbits.corr(ok.pid_IWgivenR_mbits, method='spearman'):.2f} (n={len(ok)})")
    pd.set_option("display.width", 220)
    print("\nInformation gain from wetness (IMERG):")
    print(gain[gain.rain == "imerg"].round(3).to_string(index=False))
    print("\nSHAP R x W interaction (IMERG):")
    print(sh[sh.rain == "imerg"].round(4).to_string(index=False))
    print(f"\nSaved to {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
