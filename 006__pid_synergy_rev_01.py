"""
006__pid_synergy_rev_01.py
Partial Information Decomposition (PID) of landslide occurrence L into the
information carried by trigger rainfall R and antecedent wetness W:

    I(R,W;L) = Unique(R) + Unique(W) + Redundancy + Synergy

Synergy is the information available only from R and W together. Here it is
the soil-water interaction.

Variables (from 004 panel):
  L = landslide day (0/1)
  R = 2-day trigger rain  R2_<product>
  W = wetness BEFORE the trigger window: ERA5-Land SM layers 1-3, SMAP root
      zone, or antecedent rain (API, A7, A30)
Both R and W are converted to percentiles WITHIN EACH LOCATION (May-Oct days),
so the analysis is purely temporal. It asks *when* a slope fails, not *where*,
and it removes site climate (Cherrapunji vs Cox's Bazar) and the ERA5-Land
saturation ceiling found in 004.

Estimators
  1. Interaction information II = I(R,W;L) - I(R;L) - I(W;L) = Syn - Red.
     It does not depend on the redundancy measure. II > 0 => synergy dominates.
  2. Discrete PID on percentile bins, redundancy = I_min (Williams & Beer 2010)
     and MMI (min of the two MIs).
  3. Gaussian-copula PID (GCMI, Ince et al. 2017, Hum. Brain Mapp. 38:1541),
     class-conditional Gaussian for the binary target, MMI redundancy.

Uncertainty
  - 95% CI from a DATE-CLUSTER bootstrap (whole days resampled with all
    locations, because one storm triggers many landslides on the same day)
  - null: wetness shuffled among days of the same location (breaks any R-W-L
    link and gives the estimator's bias floor for synergy / II)

Input : 004__build_event_panel/panel.csv.gz
Output: results/006__pid_synergy_rev_01/pid_results.csv     (all configurations)
        006__pid_synergy/pid_main_table.csv  (main configurations, % of total info)
"""
from pathlib import Path

import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent      # project root: existing inputs are read from here
RESULTS = Path(__file__).resolve().parent / "results"   # revision outputs
# LS_PANEL=combined -> GLC+UGLC panel; LS_MAXYEAR=2017 -> drop later years
TAG = os.environ.get("LS_PANEL", "")
MAXYEAR = int(os.environ.get("LS_MAXYEAR", "9999"))
RUN = "_".join(x for x in [TAG, f"to{MAXYEAR}" if MAXYEAR < 9999 else ""] if x)
IN = ROOT / "004__build_event_panel" / (f"panel_{TAG}.csv.gz" if TAG else "panel.csv.gz")
OUT = RESULTS / Path(__file__).stem / RUN if RUN else RESULTS / Path(__file__).stem


RNG = np.random.default_rng(42)
N_BOOT = 300
N_NULL = 30
MAIN_RAIN = "imerg"

RAIN_PRODUCTS = ["imerg", "chirps", "era5"]
WET_VARS = {  # name -> column (use {p} for the rain product)
    "sm1_0-7cm": "sm1_pre", "sm2_7-28cm": "sm2_pre", "sm3_28-100cm": "sm3_pre",
    "smap_rootzone": "smap_rz_pre",
    "API": "API_{p}", "A7": "A7_{p}", "A30": "A30_{p}",
}
SEASONS = {"May-Oct": [5, 6, 7, 8, 9, 10], "early_Jun-Jul": [6, 7], "late_Aug-Sep": [8, 9]}
BINS = {"tail4": [0, .5, .8, .95, 1.0],           # resolves the extreme tail
        "q4": [0, .25, .5, .75, 1.0],
        "q6": list(np.linspace(0, 1, 7))}
MAIN_BINS = "tail4"


# ---------------- helpers ----------------
def within_loc_pct(df, col):
    """Percentile within location; tiny jitter breaks ties (e.g. zero-rain days)."""
    x = df[col] + RNG.uniform(0, 1e-9, len(df))
    return x.groupby(df["loc_id"]).rank(pct=True).to_numpy()


def to_bins(pct, edges):
    return np.searchsorted(np.asarray(edges[1:-1]), pct, side="right")


def _mi(pxl):
    pl = pxl.sum(0, keepdims=True)
    px = pxl.sum(1, keepdims=True)
    m = pxl > 0
    return float(np.sum(pxl[m] * np.log2(pxl[m] / (px * pl)[m])))


def _ispec(pxl):
    """Specific information I(L=l; X) for each l (Williams & Beer)."""
    pl = pxl.sum(0)
    px = pxl.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = (pxl / pl) * np.log2((pxl / px) / pl)
    return np.nansum(np.where(pxl > 0, term, 0.0), axis=0)


def pid_discrete(n):
    """n: counts (Kr, Kw, 2). Returns dict of information terms in bits."""
    p = n / n.sum()
    pr, pw, prw = p.sum(1), p.sum(0), p.reshape(-1, 2)
    I_R, I_W, I_RW = _mi(pr), _mi(pw), _mi(prw)
    pl = p.sum((0, 1))
    red_imin = float(np.sum(pl * np.minimum(_ispec(pr), _ispec(pw))))
    out = {"I_R": I_R, "I_W": I_W, "I_RW": I_RW, "II": I_RW - I_R - I_W}
    for tag, red in (("imin", red_imin), ("mmi", min(I_R, I_W))):
        out[f"red_{tag}"] = red
        out[f"uniqR_{tag}"] = I_R - red
        out[f"uniqW_{tag}"] = I_W - red
        out[f"syn_{tag}"] = I_RW - I_R - I_W + red
    return out


def _gauss_ent(X, w):
    """Entropy (bits) of a weighted Gaussian fit to X (n, k)."""
    w = w / w.sum()
    mu = np.sum(w[:, None] * X, axis=0)
    Xc = X - mu
    k = X.shape[1]
    # explicit 1x1 / 2x2 covariance determinant: avoids np.linalg (BLAS DLL
    # crashed in the old 06_BD_Floods_Water env on Windows; kept for portability)
    v = [float(np.sum(w * Xc[:, i] * Xc[:, i])) for i in range(k)]
    det = v[0] if k == 1 else v[0] * v[1] - float(np.sum(w * Xc[:, 0] * Xc[:, 1])) ** 2
    return 0.5 * (k * np.log2(2 * np.pi * np.e) + np.log2(det))


def _gcmi_cd(X, y, w):
    """GCMI between copula-normalised X and binary y (Ince et al. 2017, model_cd)."""
    h = _gauss_ent(X, w)
    for c in (0, 1):
        m = y == c
        h -= (w[m].sum() / w.sum()) * _gauss_ent(X[m], w[m])
    return h


def pid_gcmi(zr, zw, y, w):
    X = np.column_stack([zr, zw])
    I_R = _gcmi_cd(zr[:, None], y, w)
    I_W = _gcmi_cd(zw[:, None], y, w)
    I_RW = _gcmi_cd(X, y, w)
    red = min(I_R, I_W)
    return {"I_R": I_R, "I_W": I_W, "I_RW": I_RW, "II": I_RW - I_R - I_W,
            "red_mmi": red, "uniqR_mmi": I_R - red, "uniqW_mmi": I_W - red,
            "syn_mmi": I_RW - I_R - I_W + red}


def copnorm(pct):
    from scipy.special import ndtri
    return ndtri(np.clip(pct, 1e-6, 1 - 1e-6))


def summarise(point, boots, nulls, meta):
    rows = []
    for k, v in point.items():
        b = np.array([d[k] for d in boots])
        r = {**meta, "term": k, "value": v,
             "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5)}
        if nulls and k in nulls[0]:
            nv = np.array([d[k] for d in nulls])
            r["null_mean"] = nv.mean()
            r["null_p95"] = np.percentile(nv, 95)
        rows.append(r)
    return rows


# ---------------- main ----------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(IN, parse_dates=["date"])
    p = p[p["month"].between(5, 10) & (p["year"] <= MAXYEAR)].reset_index(drop=True)
    print(f"[{RUN or 'GLC'}] May-Oct panel: {len(p):,} location-days, {int(p.landslide.sum())} landslide days")

    pct = {}
    for prod in RAIN_PRODUCTS:
        pct[f"R_{prod}"] = within_loc_pct(p, f"R2_{prod}")
    for name, col in WET_VARS.items():
        for prod in (RAIN_PRODUCTS if "{p}" in col else [None]):
            c = col.format(p=prod) if prod else col
            ok = p[c].notna()
            v = np.full(len(p), np.nan)
            v[ok.to_numpy()] = within_loc_pct(p[ok], c)
            pct[f"W_{name}" + (f"_{prod}" if prod else "")] = v

    date_codes, date_index = np.unique(p["date"].to_numpy(), return_inverse=True)
    y_all = p["landslide"].to_numpy()
    rows = []

    for season, months in SEASONS.items():
        s_mask = p["month"].isin(months).to_numpy()
        for prod in RAIN_PRODUCTS:
            for wname, wcol in WET_VARS.items():
                wkey = f"W_{wname}" + (f"_{prod}" if "{p}" in wcol else "")
                mask = s_mask & ~np.isnan(pct[wkey])
                rp, wp, y, d = pct[f"R_{prod}"][mask], pct[wkey][mask], y_all[mask], date_index[mask]
                _, d = np.unique(d, return_inverse=True)
                n_dates, n_ev = d.max() + 1, int(y.sum())
                if n_ev < 30:
                    continue
                main_cfg = prod == MAIN_RAIN
                bin_sets = BINS if main_cfg else {MAIN_BINS: BINS[MAIN_BINS]}

                for bname, edges in bin_sets.items():
                    K = len(edges) - 1
                    cell = (to_bins(rp, edges) * K + to_bins(wp, edges)) * 2 + y
                    C = K * K * 2
                    M = np.bincount(d * C + cell, minlength=n_dates * C).reshape(n_dates, C)
                    point = pid_discrete(M.sum(0).reshape(K, K, 2).astype(float))
                    boots = []
                    for _ in range(N_BOOT if main_cfg else 100):
                        wts = np.bincount(RNG.integers(0, n_dates, n_dates), minlength=n_dates)
                        boots.append(pid_discrete((wts[:, None] * M).sum(0).reshape(K, K, 2).astype(float)))
                    nulls = []
                    if main_cfg and bname == MAIN_BINS:
                        loc = p["loc_id"].to_numpy()[mask]
                        for _ in range(N_NULL):
                            wsh = pd.Series(wp).groupby(loc).transform(
                                lambda s: s.sample(frac=1, random_state=int(RNG.integers(1e9))).to_numpy()
                            ).to_numpy()
                            cs = (to_bins(rp, edges) * K + to_bins(wsh, edges)) * 2 + y
                            nulls.append(pid_discrete(np.bincount(cs, minlength=C).reshape(K, K, 2).astype(float)))
                    meta = {"season": season, "rain": prod, "wetness": wname, "estimator": f"discrete_{bname}",
                            "n_days": int(mask.sum()), "n_events": n_ev}
                    rows += summarise(point, boots, nulls, meta)

                if main_cfg:   # Gaussian-copula estimator
                    zr, zw = copnorm(rp), copnorm(wp)
                    point = pid_gcmi(zr, zw, y, np.ones(len(y)))
                    boots = []
                    for _ in range(N_BOOT // 3):
                        wd = np.bincount(RNG.integers(0, n_dates, n_dates), minlength=n_dates)
                        boots.append(pid_gcmi(zr, zw, y, wd[d].astype(float)))
                    meta = {"season": season, "rain": prod, "wetness": wname, "estimator": "gcmi",
                            "n_days": int(mask.sum()), "n_events": n_ev}
                    rows += summarise(point, boots, [], meta)
            print(f"  done: {season} / {prod}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "pid_results.csv", index=False)

    # ---- main table: % of total information, discrete tail4 + I_min ----
    sel = res[(res.rain == MAIN_RAIN) & (res.estimator == f"discrete_{MAIN_BINS}")]
    piv = sel.pivot_table(index=["season", "wetness", "n_events"], columns="term", values="value")
    tot = piv["I_RW"]
    tab = pd.DataFrame({
        "I_RW_mbits": tot * 1e3,
        "uniqR_%": 100 * piv["uniqR_imin"] / tot, "uniqW_%": 100 * piv["uniqW_imin"] / tot,
        "red_%": 100 * piv["red_imin"] / tot, "syn_%": 100 * piv["syn_imin"] / tot,
        "II_mbits": piv["II"] * 1e3})
    ii = sel[sel.term == "II"].set_index(["season", "wetness", "n_events"])
    tab["II_ci_lo"] = ii["ci_lo"] * 1e3
    tab["II_ci_hi"] = ii["ci_hi"] * 1e3
    tab["II_null_p95"] = ii["null_p95"] * 1e3
    tab = tab.round(2)
    tab.to_csv(OUT / "pid_main_table.csv")
    print("\nMain results (IMERG trigger rain, tail4 bins, I_min redundancy; mbits = 1e-3 bits)")
    print(tab.to_string())

    g = res[(res.estimator == "gcmi") & (res.term.isin(["II", "syn_mmi", "I_RW"]))]
    g = g.pivot_table(index=["season", "wetness"], columns="term", values="value") * 1e3
    print("\nGaussian-copula check (mbits):")
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
