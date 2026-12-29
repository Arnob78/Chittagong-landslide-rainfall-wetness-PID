"""
017__susceptibility_model.py
Stage "WHERE": 30 m landslide susceptibility, Bandarban - Cox's Bazar hills,
trained on the 6 Aug 2023 event inventory (016).

Why the design below (lesson from a first run): with negatives drawn across
the whole domain, the coarse storm / climate fields (IMERG 0.1 deg, SMAP 9 km,
CHIRPS 0.05 deg) dominated the model - it learned WHERE IT RAINED in 2023, not
which slopes are unstable, and failed on independent 2007-2018 landslides.
So:
  - negatives are drawn inside the AFFECTED ZONE (<= 2 km from a 2023
    landslide, >= 100 m from all of them), where the storm forcing is roughly
    uniform, sampled locally from the 016 stack (3 per landslide)
  - main susceptibility model = terrain + soil-water + surface features only
    ("static"); coarse climate / trigger fields are NOT in the map model
  - the storm's own contribution is quantified separately ("static+trigger")
  - spatial block CV at 5 km and 10 km (random CV shown for contrast)
Models: XGBoost static, XGBoost static+trigger, logistic static (baseline).
Independent check: 2007-2018 GLC/UGLC catalogue landslides in the domain.
Their locations are only known to 1-50 km, so the map value is averaged over
each event's accuracy radius (capped 1-10 km) and compared with the same
statistic at 2,000 random domain points (one-sided rank p-value).

Usage (env 20_water_Landslide_special_issue): python 017__susceptibility_model.py
Input : 016__gee_susceptibility_predictors/points.csv, gee/cht_stack.tif
Output: 017__susceptibility_model/cv_metrics.csv, shap_importance.csv,
        shap_interactions.csv, shap_values_sample.csv.gz, training_points.csv,
        hist_validation.csv, success_rate.csv, summary.csv, maps/susceptibility.tif
"""
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shap
import xgboost as xgb
from rasterio.windows import Window
from shapely.geometry import Point
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
IN = ROOT / "016__gee_susceptibility_predictors"
STACK = IN / "gee" / "cht_stack.tif"
OUT = ROOT / Path(__file__).stem
(OUT / "maps").mkdir(parents=True, exist_ok=True)

TRIGGER = ["ev_rain_mm", "ante30_mm", "smap_rz_pre", "clim_jjas_mm"]   # coarse storm / climate
# Aspect is left out of the map model: in this inventory E/SE-facing slopes have 1.7x and
# W/NW-facing 0.36x the average landslide rate, opposite to the SW monsoon windward side.
# Most likely a mapping (PlanetScope morning illumination / shadow) bias, so it is only
# reported as a sensitivity model ("static+aspect").
ASPECT = ["aspect_sin", "aspect_cos"]
LC = {10: "lc_tree", 20: "lc_shrub", 30: "lc_grass", 40: "lc_crop", 50: "lc_built"}
SOILWATER = ["twi", "hand", "dist_stream", "clay_0_5", "clay_30_60", "sand_0_5", "sand_30_60", "bdod_0_5"]
PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=4, min_child_weight=1, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=0,
              eval_metric="logloss")
ZONE_M, NEG_BUF_M, NEG_RATIO, N_FOLD = 2000, 100, 3, 5
rng = np.random.default_rng(17)


def acc_km(s):
    s = str(s).strip().lower()
    if s == "exact":
        return 0.0
    m = re.fullmatch(r"(-?[\d.]+)\s*(km|m)", s)
    return np.nan if not m or float(m.group(1)) < 0 else float(m.group(1)) / (1 if m.group(2) == "km" else 1000)


def sample_stack(src, xs, ys, bands):
    v = np.array(list(src.sample(zip(xs, ys))), dtype="float64")
    return pd.DataFrame(v, columns=bands)


def features(df):
    X = df.drop(columns=["landcover"]).copy()
    for code, name in LC.items():
        X[name] = (df.landcover == code).astype(float)
    return X


def cv_pred(make, X, y, folds):
    oof = np.full(len(y), np.nan)
    for f in np.unique(folds):
        te = folds == f
        oof[te] = make().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return oof


def block_folds(x, y, size):
    blk = pd.factorize(pd.Series(list(zip((x // size).astype(int), (y // size).astype(int)))))[0]
    return rng.permutation(blk.max() + 1)[blk] % N_FOLD


def main():
    src = rasterio.open(STACK)
    bands = list(src.descriptions)
    crs = src.crs
    pts = pd.read_csv(IN / "points.csv")
    g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs=4326).to_crs(crs)
    pos = g[g.set == "pos"].copy()

    # ---- negatives inside the affected zone ----
    zone = pos.buffer(ZONE_M).union_all()
    excl = pos.buffer(NEG_BUF_M).union_all()
    x0, y0, x1, y1 = zone.bounds
    need, neg = NEG_RATIO * len(pos), []
    while sum(len(n) for n in neg) < need:
        c = gpd.GeoSeries(gpd.points_from_xy(rng.uniform(x0, x1, need), rng.uniform(y0, y1, need)), crs=crs)
        neg.append(c[c.within(zone) & ~c.within(excl)])
    neg = pd.concat(neg).iloc[:need]
    print(f"Affected zone (<= {ZONE_M / 1000:.0f} km from a 2023 landslide): {zone.area / 1e6:.0f} km2; "
          f"{len(pos)} landslides, {len(neg)} negatives")

    tr = pd.concat([sample_stack(src, pos.geometry.x, pos.geometry.y, bands).assign(landslide=1),
                    sample_stack(src, neg.x, neg.y, bands).assign(landslide=0)], ignore_index=True)
    tr["x"] = np.r_[pos.geometry.x, neg.x]
    tr["y"] = np.r_[pos.geometry.y, neg.y]
    ok = tr[bands].notna().all(axis=1) & (tr.landcover != 80)
    tr = tr[ok].reset_index(drop=True)
    tr.round(5).to_csv(OUT / "training_points.csv", index=False)
    y = tr.landslide.to_numpy()
    X = features(tr[bands])
    F_static = [c for c in X.columns if c not in TRIGGER + ASPECT]
    F_aspect = F_static + ASPECT
    F_trig = F_static + TRIGGER
    SOILGRIDS = ["clay_0_5", "clay_30_60", "sand_0_5", "sand_30_60", "bdod_0_5"]
    F_nosoil = [c for c in F_static if c not in SOILGRIDS]
    F_terrain = [c for c in F_static if c not in SOILWATER and c not in ("ndvi", "dist_road")
                 and not c.startswith("lc_")]
    summ = {"zone_km2": zone.area / 1e6}
    print(f"Training: {int(y.sum())} landslides, {int((1 - y).sum())} negatives; "
          f"{len(F_static)} static features (+{len(TRIGGER)} storm/climate)")

    folds = {"spatial_5km": block_folds(tr.x.to_numpy(), tr.y.to_numpy(), 5000),
             "spatial_10km": block_folds(tr.x.to_numpy(), tr.y.to_numpy(), 10000),
             "random": rng.integers(0, N_FOLD, len(y))}
    steep = (tr.slope > 10).to_numpy()
    makers = {"static": (lambda: xgb.XGBClassifier(**PARAMS), F_static),
              "static+aspect": (lambda: xgb.XGBClassifier(**PARAMS), F_aspect),
              "static+trigger": (lambda: xgb.XGBClassifier(**PARAMS), F_trig),
              "static_no_soilgrids": (lambda: xgb.XGBClassifier(**PARAMS), F_nosoil),
              "terrain_only": (lambda: xgb.XGBClassifier(**PARAMS), F_terrain),
              "logistic_static": (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                                  F_static)}
    rows = []
    for cvname, fo in folds.items():
        for name, (mk, cols) in makers.items():
            o = cv_pred(mk, X[cols].to_numpy(), y, fo)
            fa = [roc_auc_score(y[fo == k], o[fo == k]) for k in np.unique(fo)
                  if 0 < y[fo == k].sum() < (fo == k).sum()]
            rows.append({"cv": cvname, "model": name, "auc": roc_auc_score(y, o), "auc_fold_sd": np.std(fa),
                         "ap": average_precision_score(y, o), "auc_slope_gt10": roc_auc_score(y[steep], o[steep])})
            print(f"  {cvname:12s} {name:15s} AUC={rows[-1]['auc']:.3f} (sd {np.std(fa):.3f}) "
                  f"AP={rows[-1]['ap']:.3f} AUC|slope>10={rows[-1]['auc_slope_gt10']:.3f}")
    pd.DataFrame(rows).round(4).to_csv(OUT / "cv_metrics.csv", index=False)

    # ---- final static model, SHAP ----
    model = makers["static"][0]().fit(X[F_static].to_numpy(), y)
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X[F_static].to_numpy())
    imp = pd.DataFrame({"feature": F_static, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp["group"] = imp.feature.map(lambda f: "soil-water" if f in SOILWATER else "surface"
                                   if f.startswith("lc_") or f in ("ndvi", "dist_road") else "terrain")
    imp.round(5).to_csv(OUT / "shap_importance.csv", index=False)
    print("\nSHAP importance (static model):\n" + imp.head(12).round(4).to_string(index=False))
    print("by group:", imp.groupby("group").mean_abs_shap.sum().round(3).to_dict())
    sub = rng.choice(len(y), min(3000, len(y)), replace=False)
    iv = ex.shap_interaction_values(X[F_static].to_numpy()[sub])
    ia = np.abs(iv).mean(0)
    np.fill_diagonal(ia, 0)
    inter = pd.DataFrame([(F_static[i], F_static[j], 2 * ia[i, j]) for i in range(len(F_static))
                          for j in range(i + 1, len(F_static))], columns=["f1", "f2", "mean_abs_interaction"]) \
        .sort_values("mean_abs_interaction", ascending=False)
    inter["soilwater_pair"] = inter.f1.isin(SOILWATER) | inter.f2.isin(SOILWATER)
    inter.round(5).to_csv(OUT / "shap_interactions.csv", index=False)
    print("\nTop SHAP interactions:\n" + inter.head(8).round(4).to_string(index=False))
    pd.DataFrame(sv, columns=F_static).assign(landslide=y, **{c: X[c] for c in F_static}).iloc[sub] \
        .round(5).to_csv(OUT / "shap_values_sample.csv.gz", index=False, compression="gzip")

    # ---- map ----
    prof = src.profile.copy()
    prof.update(count=1, dtype="float32", nodata=-9999, compress="deflate", tiled=True,
                blockxsize=256, blockysize=256, predictor=2, BIGTIFF="IF_SAFER")
    with rasterio.open(OUT / "maps" / "susceptibility.tif", "w", **prof) as dst:
        for r0 in range(0, src.height, 512):
            win = Window(0, r0, src.width, min(512, src.height - r0))
            a = src.read(window=win).reshape(len(bands), -1).T
            df = pd.DataFrame(a, columns=bands)
            ok = np.isfinite(a).all(1) & (df.landcover.to_numpy() != 80)
            res = np.full(len(df), -9999, np.float32)
            if ok.any():
                res[ok] = model.predict_proba(features(df[ok])[F_static].to_numpy())[:, 1]
            dst.write(res.reshape(win.height, win.width), 1, window=win)
    print(f"Map written: {OUT / 'maps' / 'susceptibility.tif'}")

    # ---- success rate (2023, in-sample) + independent historic check ----
    with rasterio.open(OUT / "maps" / "susceptibility.tif") as m:
        full = m.read(1)
        tfm = m.transform
    valid = full > -9999
    srt = np.sort(full[valid].ravel())
    pct_grid = np.full(full.shape, np.nan, np.float32)
    pct_grid[valid] = np.searchsorted(srt, full[valid]) / len(srt)

    def pct_at(xs, ys):
        r, c = rasterio.transform.rowcol(tfm, xs, ys)
        r, c = np.clip(r, 0, full.shape[0] - 1), np.clip(c, 0, full.shape[1] - 1)
        return pct_grid[r, c]

    def mean_pct_radius(x, yy, rad):
        rr, cc = rasterio.transform.rowcol(tfm, x, yy)
        k = int(np.ceil(rad / 30))
        win = pct_grid[max(0, rr - k):rr + k + 1, max(0, cc - k):cc + k + 1]
        return np.nanmean(win) if np.isfinite(win).any() else np.nan

    area = np.linspace(0, 1, 101)
    p23 = pct_at(pos.geometry.x.to_numpy(), pos.geometry.y.to_numpy())
    sr = pd.DataFrame({"area_fraction_top": area, "landslides_2023": [(p23 >= 1 - a).mean() for a in area]})
    sr.round(4).to_csv(OUT / "success_rate.csv", index=False)
    summ.update({"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "n_static_features": len(F_static),
                 "top10_share_2023": (p23 >= .9).mean(), "top20_share_2023": (p23 >= .8).mean(),
                 "success_auc_2023": np.trapezoid(sr.landslides_2023, area)})
    print(f"\n2023 landslides (in-sample): top 10% / 20% of area hold "
          f"{(p23 >= .9).mean():.2f} / {(p23 >= .8).mean():.2f}; AUC(success) {np.trapezoid(sr.landslides_2023, area):.3f}")

    hist = g[g.set == "hist"].copy()
    hist["acc_km"] = hist.location_accuracy.map(acc_km)
    hist["radius_m"] = hist.acc_km.fillna(10).clip(1, 10) * 1000
    hist["pct_point"] = pct_at(hist.geometry.x.to_numpy(), hist.geometry.y.to_numpy())
    hist["pct_radius_mean"] = [mean_pct_radius(p.x, p.y, r) for p, r in zip(hist.geometry, hist.radius_m)]
    rx = rng.uniform(tfm.c, tfm.c + tfm.a * full.shape[1], 6000)
    ry = rng.uniform(tfm.f + tfm.e * full.shape[0], tfm.f, 6000)
    rp = pct_at(rx, ry)
    keep = np.isfinite(rp)
    rx, ry = rx[keep][:2000], ry[keep][:2000]
    null = {}
    for rad in sorted(hist.radius_m.unique()):
        null[rad] = np.array([mean_pct_radius(a, b, rad) for a, b in zip(rx, ry)])
    hist["null_rank_p"] = [(np.sum(null[r] >= v) + 1) / (len(null[r]) + 1) if np.isfinite(v) else np.nan
                           for v, r in zip(hist.pct_radius_mean, hist.radius_m)]
    hist.drop(columns="geometry").round(4).to_csv(OUT / "hist_validation.csv", index=False)
    h = hist.dropna(subset=["pct_radius_mean"])
    exp_rand = np.mean([np.nanmean(null[r]) for r in h.radius_m])
    # one-sided permutation-type test of the mean: compare with means of matched random draws
    sims = [np.mean([null[r][rng.integers(len(null[r]))] for r in h.radius_m]) for _ in range(5000)]
    p_mean = (np.sum(np.array(sims) >= h.pct_radius_mean.mean()) + 1) / 5001
    print(f"Historic 2007-2018 events (n={len(h)}): mean map percentile within accuracy radius = "
          f"{h.pct_radius_mean.mean():.3f} vs random {exp_rand:.3f}, p = {p_mean:.4f}; "
          f"point percentile mean {h.pct_point.mean():.3f}; share in top 20% (point) {(h.pct_point >= .8).mean():.2f}")
    summ.update({"hist_n": len(h), "hist_mean_pct_radius": h.pct_radius_mean.mean(), "hist_random_mean": exp_rand,
                 "hist_p": p_mean, "hist_mean_pct_point": h.pct_point.mean(),
                 "hist_share_top20_point": (h.pct_point >= .8).mean()})
    pd.Series(summ).round(4).to_csv(OUT / "summary.csv", header=["value"])
    src.close()


if __name__ == "__main__":
    main()
