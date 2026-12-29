"""
023__pid_components_rev_01.py   (new in revision 1)
All PID components by month and half-season, with a formal late-minus-early
test for redundancy and synergy separately, and with trigger rain
and antecedent rain taken from DIFFERENT products (shared errors).

Same percentiles, bins and I_min redundancy as 006. For every configuration:
  - point value, 95% date-cluster bootstrap CI, shuffle-null mean and p95
  - change late (Aug-Sep) minus early (Jun-Jul) of the null-corrected terms,
    date-cluster and year-block bootstraps, two-sided p-values

Input : <project>/004__build_event_panel/panel_combined.csv.gz
Output: results/023__pid_components_rev_01/combined/components.csv, change_tests.csv
"""
import importlib
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("LS_PANEL", "combined")
import numpy as np
import pandas as pd

L3 = importlib.import_module("006__pid_synergy_rev_01")
OUT = L3.RESULTS / "023__pid_components_rev_01" / L3.RUN
EDGES = L3.BINS["tail4"]
K = len(EDGES) - 1
C = K * K * 2
N_BOOT, N_NULL, WORKERS = 500, 50, 14
SEASONS = {"Jun-Jul": [6, 7], "Aug-Sep": [8, 9], "May": [5], "Jun": [6], "Jul": [7],
           "Aug": [8], "Sep": [9], "Oct": [10]}
TERMS = ["I_R", "I_W", "I_RW", "II", "red_imin", "uniqR_imin", "uniqW_imin", "syn_imin"]
PRODUCTS = ["imerg", "chirps", "era5"]
CONFIGS = ([(r, w, f"{v}_{w}", v) for v in ("API", "A7") for r in PRODUCTS for w in PRODUCTS]
           + [(r, r, f"A30_{r}", "A30") for r in ("imerg", "chirps")]
           + [(r, "model", c, n) for r in ("imerg", "chirps") for n, c in
              (("sm1_0-7cm", "sm1_pre"), ("sm2_7-28cm", "sm2_pre"),
               ("sm3_28-100cm", "sm3_pre"), ("smap_rootzone", "smap_rz_pre"))])


def terms(counts):
    d = L3.pid_discrete(counts.reshape(K, K, 2).astype(float))
    return np.array([d[t] for t in TERMS]) * 1e3          # mbit


def run(job):
    i, (rain, wsrc, col, name) = job
    rng = np.random.default_rng(1000 + i)
    p = pd.read_csv(L3.IN, usecols=["loc_id", "date", "month", "year", "landslide", f"R2_{rain}", col])
    p = p[p.month.between(5, 10) & (p.year <= L3.MAXYEAR)].reset_index(drop=True)
    # as in 006: rain is ranked over all May-Oct days, wetness over the days where it exists
    pct = lambda c: (p[c] + rng.uniform(0, 1e-9, len(p))).groupby(p.loc_id).rank(pct=True).to_numpy()
    rp, wp, ok = pct(f"R2_{rain}"), pct(col), p[col].notna().to_numpy()
    p = p[ok].reset_index(drop=True)
    rb, wb = L3.to_bins(rp[ok], EDGES) * K, L3.to_bins(wp[ok], EDGES)
    y, loc = p.landslide.to_numpy(), pd.factorize(p.loc_id)[0]
    base = dict(rain=rain, wet_source=wsrc, wetness=name)
    rows, store = [], {}
    for s, months in SEASONS.items():
        m = p.month.isin(months).to_numpy()
        ne = int(y[m].sum())
        if ne < 20:
            continue
        cell = (rb[m] + wb[m]) * 2 + y[m]
        dates, d = np.unique(p.date.to_numpy()[m], return_inverse=True)
        M = np.bincount(d * C + cell, minlength=len(dates) * C).reshape(-1, C)
        g = loc[m]
        order = np.argsort(g, kind="stable")
        nulls = []
        for _ in range(N_NULL):
            z = np.empty(len(g), int)
            z[order] = wb[m][np.lexsort((rng.random(len(g)), g))]
            nulls.append(terms(np.bincount((rb[m] + z) * 2 + y[m], minlength=C)))
        nulls = np.array(nulls)
        pt = terms(M.sum(0))
        wt = rng.multinomial(len(M), np.full(len(M), 1 / len(M)), N_BOOT)
        bs = np.array([terms(x) for x in wt @ M])
        store[s] = (M, np.array([int(str(x)[:4]) for x in dates]), pt, nulls.mean(0), bs)
        for j, t in enumerate(TERMS):
            rows.append({**base, "season": s, "n_events": ne, "term": t, "value": pt[j],
                         "ci_lo": np.percentile(bs[:, j], 2.5), "ci_hi": np.percentile(bs[:, j], 97.5),
                         "null_mean": nulls[:, j].mean(), "null_p95": np.percentile(nulls[:, j], 95)})
    tests = []
    if "Jun-Jul" in store and "Aug-Sep" in store:
        (Me, ye, pe, ne_, be), (Ml, yl, pl, nl_, bl) = store["Jun-Jul"], store["Aug-Sep"]
        years = np.unique(np.r_[ye, yl])
        by = []
        while len(by) < N_BOOT:
            cnt = np.zeros(3000)
            np.add.at(cnt, rng.choice(years, len(years)), 1)
            a, b = (cnt[ye] @ Me), (cnt[yl] @ Ml)
            if a[1::2].sum() == 0 or b[1::2].sum() == 0:
                continue
            by.append(np.r_[terms(a), terms(b)])
        by = np.array(by)
        n = len(TERMS)
        null_d = nl_ - ne_
        p2 = lambda v: min(1.0, 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (len(v) + 1))
        for j, t in enumerate(TERMS):
            dd, dy = bl[:, j] - be[:, j] - null_d[j], by[:, n + j] - by[:, j] - null_d[j]
            tests.append({**base, "term": t, "early": pe[j] - ne_[j], "late": pl[j] - nl_[j],
                          "change": pl[j] - pe[j] - null_d[j],
                          "ci_lo": np.percentile(dd, 2.5), "ci_hi": np.percentile(dd, 97.5),
                          "p2_date": p2(dd), "p2_year": p2(dy)})
        # share of the joint information (raw terms)
        for t in ("red_imin", "syn_imin"):
            j, q = TERMS.index(t), TERMS.index("I_RW")
            dd = 100 * (bl[:, j] / bl[:, q] - be[:, j] / be[:, q])
            tests.append({**base, "term": t + "_share_%", "early": 100 * pe[j] / pe[q],
                          "late": 100 * pl[j] / pl[q], "change": 100 * (pl[j] / pl[q] - pe[j] / pe[q]),
                          "ci_lo": np.percentile(dd, 2.5), "ci_hi": np.percentile(dd, 97.5), "p2_date": p2(dd)})
    return rows, tests


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(run, enumerate(CONFIGS)))
    pd.DataFrame([r for a, _ in res for r in a]).round(4).to_csv(OUT / "components.csv", index=False)
    pd.DataFrame([r for _, b in res for r in b]).round(4).to_csv(OUT / "change_tests.csv", index=False)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
