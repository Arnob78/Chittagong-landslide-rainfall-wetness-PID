"""
026__xgb_mixed_products_rev_01.py   (new in revision 1)
Out-of-sample information gain of API and A7 over a rain-only XGBoost model
when trigger rain and antecedent rain come from the same or different products.
Settings, percentiles and leave-one-year-out scheme are those of 013.
Output: results/026__xgb_mixed_products_rev_01/combined/info_gain.csv
"""
import importlib
import os
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("LS_PANEL", "combined")
import numpy as np
import pandas as pd
import xgboost as xgb
L3 = importlib.import_module("006__pid_synergy_rev_01")
OUT = L3.RESULTS / "026__xgb_mixed_products_rev_01" / L3.RUN
PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=0.2, subsample=0.8,
              colsample_bytree=1.0, reg_lambda=1.0, tree_method="hist", objective="binary:logistic",
              eval_metric="logloss", n_jobs=4, random_state=0)
N_BOOT = 500
JOBS = [(r, None) for r in ("imerg", "chirps")] + \
       [(r, f"{v}_{w}") for r in ("imerg", "chirps") for w in ("imerg", "chirps") for v in ("API", "A7")]


def load(cols):
    p = pd.read_csv(L3.IN, usecols=["loc_id", "date", "month", "year", "landslide", *cols])
    return p[p.month.between(5, 10)].reset_index(drop=True)


def pct(p, c, seed):
    x = p[c] + np.random.default_rng(seed).uniform(0, 1e-9, len(p))
    return x.groupby(p.loc_id).rank(pct=True).to_numpy()


def ll(q, y):
    q = np.clip(q, 1e-7, 1 - 1e-7)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def loyo(X, y, yr):
    oof = np.full(len(y), np.nan)
    for t in np.unique(yr):
        te = yr == t
        m = xgb.XGBClassifier(**PARAMS, monotone_constraints=(1,) * X.shape[1]).fit(X[~te], y[~te])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return ll(oof, y)


def job(a):
    r, w = a
    p = load([f"R2_{r}"] + ([w] if w else []))
    X = [pct(p, f"R2_{r}", 1)] + ([pct(p, w, 2)] if w else [])
    return loyo(np.column_stack(X), p.landslide.to_numpy(), p.year.to_numpy())


def gain(l0, l1, y, dates, mask, rng):
    dl = (l0 - l1)[mask] / np.log(2) * 1e3
    d = pd.factorize(dates[mask])[0]
    s, n = np.bincount(d, weights=dl), np.bincount(d)
    wt = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), N_BOOT)
    b = (wt @ s) / (wt @ n)
    return dict(n_events=int(y[mask].sum()), gain=dl.mean(), ci_lo=np.percentile(b, 2.5),
                ci_hi=np.percentile(b, 97.5), p_le0=((b <= 0).sum() + 1) / (N_BOOT + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        L = dict(zip(JOBS, ex.map(job, JOBS)))
    p, rng, rows = load([]), np.random.default_rng(26), []
    for (r, w), l1 in L.items():
        if w is None:
            continue
        for h, ms in {"Jun-Jul": [6, 7], "Aug-Sep": [8, 9]}.items():
            rows.append({"rain": r, "wetness": w, "season": h,
                         **gain(L[(r, None)], l1, p.landslide.to_numpy(), p.date.to_numpy(), p.month.isin(ms).to_numpy(), rng)})
    t = pd.DataFrame(rows).round(4)
    t.to_csv(OUT / "info_gain.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
