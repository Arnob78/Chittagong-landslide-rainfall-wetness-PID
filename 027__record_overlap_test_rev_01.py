"""
027__record_overlap_test_rev_01.py   (new in revision 1)
Repeats the seasonal test and the XGBoost gain after removing records that may
describe the same landslide or storm:
  cross : a record of the fatal landslide database is dropped when a COOLR
          record lies within 10 km and one day
  strict: only one record is kept within 10 km and one day, whatever the source
          (order GLC, COOLR, fatal landslide database)
Dropped landslide days leave the panel; they are not relabeled as other days.
Output: results/027__record_overlap_test_rev_01/combined/overlap_test.csv
"""
import importlib
import os
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("LS_PANEL", "combined")
import numpy as np
import pandas as pd
L3 = importlib.import_module("006__pid_synergy_rev_01")
C23 = importlib.import_module("023__pid_components_rev_01")
X26 = importlib.import_module("026__xgb_mixed_products_rev_01")
OUT = L3.RESULTS / "027__record_overlap_test_rev_01" / L3.RUN
K, C, T = C23.K, C23.C, C23.TERMS


def km(a, b, c, d):
    r = np.pi / 180
    x = np.sin((c - a) * r / 2) ** 2 + np.cos(a * r) * np.cos(c * r) * np.sin((d - b) * r / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(x))


def kept(variant):
    e = pd.read_csv(L3.ROOT / "010__merge_uglc_and_export" / "events_combined.csv", parse_dates=["date"])
    e["src"] = np.where(e.source == "GLC", 0, np.where(e.source.str.contains("Coop"), 1, 2))
    e = e.sort_values(["src", "date"]).reset_index(drop=True)
    if variant == "all":
        return e, e
    keep = np.zeros(len(e), bool)
    for i, r in enumerate(e.itertuples()):
        ref = e[keep] if variant == "strict" else e[e.src == 1]
        if variant == "cross" and r.src != 2:
            keep[i] = True
            continue
        c = ref[(ref.date - r.date).abs() <= pd.Timedelta(days=1)]
        keep[i] = not (len(c) and km(r.latitude, r.longitude, c.latitude.to_numpy(), c.longitude.to_numpy()).min() <= 10)
    return e, e[keep]


def job(a):
    variant, w = a
    rng = np.random.default_rng(27)
    p = X26.load(["R2_imerg"] + ([w] if w else []))
    rp, wp = X26.pct(p, "R2_imerg", 1), (X26.pct(p, w, 2) if w else None)
    e, k = kept(variant)
    kk = set(zip(k.loc_id, k.date.dt.strftime("%Y-%m-%d")))
    y = p.landslide.to_numpy()
    ok = np.ones(len(p), bool)
    for i in np.where(y == 1)[0]:
        ok[i] = (p.loc_id[i], str(p.date[i])[:10]) in kk
    y, mo, yr, dt, lc = y[ok], p.month.to_numpy()[ok], p.year.to_numpy()[ok], p.date.to_numpy()[ok], pd.factorize(p.loc_id)[0][ok]
    X = rp[ok][:, None] if w is None else np.column_stack([rp[ok], wp[ok]])
    loss = X26.loyo(X, y, yr)
    comp = {}
    if w:
        for h, ms in {"early": [6, 7], "late": [8, 9]}.items():
            m = np.isin(mo, ms)
            rb, wb = L3.to_bins(rp[ok][m], C23.EDGES) * K, L3.to_bins(wp[ok][m], C23.EDGES)
            d = pd.factorize(dt[m])[0]
            M = np.bincount(d * C + (rb + wb) * 2 + y[m], minlength=(d.max() + 1) * C).reshape(-1, C)
            g, nul = lc[m], []
            o = np.argsort(g, kind="stable")
            for _ in range(50):
                z = np.empty(len(g), int)
                z[o] = wb[np.lexsort((rng.random(len(g)), g))]
                nul.append(C23.terms(np.bincount((rb + z) * 2 + y[m], minlength=C)))
            n0 = np.mean(nul, 0)
            wt = rng.multinomial(len(M), np.full(len(M), 1 / len(M)), 500)
            comp[h] = (C23.terms(M.sum(0)) - n0, np.array([C23.terms(x) for x in wt @ M]) - n0)
    return variant, w, loss, y, dt, mo, comp, len(k)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(v, w) for v in ("all", "cross", "strict") for w in (None, "API_imerg", "A7_imerg")]
    with ProcessPoolExecutor(4) as ex:
        R = {(r[0], r[1]): r for r in ex.map(job, jobs)}
    rows, rng = [], np.random.default_rng(28)
    for (v, w), (_, _, l1, y, dt, mo, comp, nk) in R.items():
        if w is None:
            continue
        l0 = R[(v, None)][2]
        row = {"variant": v, "records": nk, "wetness": w}
        for h, ms in {"early": [6, 7], "late": [8, 9]}.items():
            g = X26.gain(l0, l1, y, dt, np.isin(mo, ms), rng)
            row |= {f"events_{h}": g["n_events"], f"G_{h}": g["gain"], f"pG_{h}": g["p_le0"]}
        for t in ("II", "red_imin", "syn_imin"):
            j = T.index(t)
            b = comp["late"][1][:, j] - comp["early"][1][:, j]
            row |= {f"{t}_early": comp["early"][0][j], f"{t}_late": comp["late"][0][j],
                    f"d_{t}": comp["late"][0][j] - comp["early"][0][j],
                    f"p2_{t}": min(1, 2 * (min((b <= 0).sum(), (b >= 0).sum()) + 1) / 501)}
        rows.append(row)
    t = pd.DataFrame(rows).round(4)
    t.to_csv(OUT / "overlap_test.csv", index=False)
    print(t.T.to_string())


if __name__ == "__main__":
    main()
