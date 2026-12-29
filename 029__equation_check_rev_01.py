"""
029__equation_check_rev_01.py   (new in revision 1)
Recomputes Equations (1)-(8) exactly as printed in the paper, without importing
any project code, and compares the values with the saved results.

Usage : python 029__equation_check_rev_01.py eq1 | pid_imerg | pid_chirps | ties | eq7 | eq8
Input : raw daily drivers (002, 010), panel (004), results of 006, 011, 013, 023
Output: results/029__equation_check_rev_01/<part>.txt
"""
import sys
from math import log2
from pathlib import Path
import numpy as np
import pandas as pd
P = Path(__file__).resolve().parent
R = Path(__file__).resolve().parent / "results"
OUT = R / Path(__file__).stem
OUT.mkdir(parents=True, exist_ok=True)
part = sys.argv[1]
lines = []
rng = np.random.default_rng(1)
WET = {"API": "API_{p}", "A7": "A7_{p}", "A30": "A30_{p}", "sm1_0-7cm": "sm1_pre", "sm2_7-28cm": "sm2_pre",
       "sm3_28-100cm": "sm3_pre", "smap_rootzone": "smap_rz_pre"}


def say(*a):
    print(*a); lines.append(" ".join(map(str, a)))


def panel(cols):
    m = pd.read_csv(P / "004__build_event_panel/panel_combined.csv.gz", usecols=["loc_id", "month", "landslide", *cols])
    return m[m.month.between(5, 10)].reset_index(drop=True)


def bins(m, c):
    v = (m[c] + rng.uniform(0, 1e-9, len(m))).groupby(m.loc_id).rank(pct=True).to_numpy()
    return (v >= .5).astype(int) + (v >= .8) + (v >= .95)


def eqs(rb, wb, l):
    n = np.bincount((rb * 4 + wb) * 2 + l, minlength=32).reshape(4, 4, 2)
    p = n / n.sum(); pl = p.sum((0, 1))
    def mi(q):                                                                      # Eq. (2)
        return sum(q[i, j] * log2(q[i, j] / (q[i].sum() * q[:, j].sum())) for i in range(len(q)) for j in (0, 1) if q[i, j] > 0)
    def spec(q, j):                                                                 # specific information
        return sum(q[i, j] / pl[j] * log2(q[i, j] / q[i].sum() / pl[j]) for i in range(len(q)) if q[i, j] > 0)
    pr, pw = p.sum(1), p.sum(0)
    a, c, j = mi(pr), mi(pw), mi(p.reshape(16, 2))
    red = sum(pl[k] * min(spec(pr, k), spec(pw, k)) for k in (0, 1))                # Eq. (4)
    ur, uw = a - red, c - red                                                       # Eq. (3)
    syn = j - ur - uw - red
    assert abs((syn - red) - (j - a - c)) < 1e-12 and abs((j - a) - (uw + syn)) < 1e-12   # Eqs. (5), (6)
    return {k: v * 1e3 for k, v in dict(I_R=a, I_W=c, I_RW=j, red_imin=red, uniqR_imin=ur, uniqW_imin=uw, syn_imin=syn, II=j - a - c).items()}


if part == "eq1":
    d = pd.concat([pd.read_csv(f, usecols=["loc_id", "date", "imerg_mm", "chirps_mm"]) for k in
                   ("002__extract_daily_rain_soilmoisture", "010__merge_uglc_and_export") for f in (P / k / "gee").glob("*.csv")])
    d = d.drop_duplicates(["loc_id", "date"]); ids = d.loc_id.unique()[::20]; d = d[d.loc_id.isin(ids)].sort_values(["loc_id", "date"])
    n = pd.read_csv(P / "004__build_event_panel/panel_combined.csv.gz",
                    usecols=["loc_id", "date"] + [f"{v}_{p}" for v in ("API", "A7", "A30", "R2") for p in ("imerg", "chirps")])
    n = n[n.loc_id.isin(ids)]; mx, cnt = dict.fromkeys(("API", "A7", "A30", "R2"), 0.0), 0
    for l, g in d.groupby("loc_id"):
        ix = {t: i for i, t in enumerate(g.date)}; q = n[n.loc_id == l].iloc[::41]; cnt += len(q)
        for p in ("imerg", "chirps"):
            x = g[p + "_mm"].to_numpy()
            for r in q.itertuples():
                D = ix[r.date]; t = D - 2
                for k, v in (("API", np.sum(0.9 ** np.arange(t + 1) * x[t::-1])), ("A7", x[t - 6:t + 1].sum()),
                             ("A30", x[t - 29:t + 1].sum()), ("R2", x[D - 1] + x[D])):
                    mx[k] = max(mx[k], abs(v - getattr(r, f"{k}_{p}")))
    say(f"Eq. (1) summation form, A7, A30 and R against the panel: {len(ids)} locations, {cnt} days, 2 products")
    say("missing rainfall days:", int(d[["imerg_mm", "chirps_mm"]].isna().sum().sum())); say("largest difference (mm):", {k: float(f"{v:.1e}") for k, v in mx.items()})
elif part.startswith("pid_"):
    pr = part[4:]; cols = {k: v.format(p=pr) for k, v in WET.items()}; m = panel([f"R2_{pr}", *cols.values()])
    a = pd.read_csv(P / "results/006__pid_synergy_rev_01/combined/pid_results.csv"); a = a[(a.rain == pr) & (a.estimator == "discrete_tail4")]
    c = pd.read_csv(R / "023__pid_components_rev_01/combined/components.csv"); c = c[(c.rain == pr) & c.wet_source.isin([pr, "model"])]
    rb, y, mo = bins(m, f"R2_{pr}"), m.landslide.to_numpy(), m.month.to_numpy(); da, dc, n, uw = 0, 0, 0, 0
    S = {"May-Oct": range(5, 11), "early_Jun-Jul": [6, 7], "late_Aug-Sep": [8, 9], **{s: [i] for i, s in enumerate(("May", "Jun", "Jul", "Aug", "Sep", "Oct"), 5)}}
    for w, col in cols.items():
        has, wb = m[col].notna().to_numpy(), bins(m, col)
        for s, ms in S.items():
            k = has & np.isin(mo, list(ms)); e = eqs(rb[k], wb[k], y[k])
            for t, dt, nm in ((a, "a", s), (c, "c", s.split("_")[-1])):
                q = t[(t.season == nm) & (t.wetness == w)].set_index("term").value * (1e3 if dt == "a" else 1)
                if len(q):
                    x = max(abs(e[z] - q[z]) for z in e); n += 1
                    if dt == "a": da = max(da, x)
                    else: dc = max(dc, x); uw = max(uw, e["uniqW_imin"])
    say(f"Eqs. (2)-(6), {pr}: {n} comparisons, 8 terms each"); say(f"largest difference (mbit): {da:.4f} against 006, {dc:.4f} against 023; largest unique wetness term in 023: {uw:.4f}")
elif part == "ties":          # spread of the CHIRPS terms when only the random tie-breaking changes
    cols = {k: v.format(p="chirps") for k, v in WET.items()}; m = panel(["R2_chirps", *cols.values()])
    y, mo = m.landslide.to_numpy(), m.month.to_numpy(); z0 = m.R2_chirps.eq(0)
    say(f"dry two-day windows, CHIRPS: {100 * z0.mean():.1f}% of the location-days, {100 * z0[y == 1].mean():.1f}% of the landslide days")
    c = pd.read_csv(R / "023__pid_components_rev_01/combined/components.csv"); c = c[(c.rain == "chirps") & c.wet_source.isin(["chirps", "model"])]
    S = {"Jun-Jul": [6, 7], "Aug-Sep": [8, 9], "May": [5], "Jun": [6], "Jul": [7], "Aug": [8], "Sep": [9], "Oct": [10]}; V = {}
    for _ in range(12):
        rb = bins(m, "R2_chirps")
        for w, col in cols.items():
            has, wb = m[col].notna().to_numpy(), bins(m, col)
            for q, ms in S.items():
                k = has & np.isin(mo, ms)
                for t, x in eqs(rb[k], wb[k], y[k]).items(): V.setdefault((w, q, t), []).append(x)
    c = c.set_index(["wetness", "season", "term"]).value; d = pd.DataFrame(V).T; d.index.names = c.index.names
    j = d.assign(saved=c, lo=d.min(axis=1), hi=d.max(axis=1), sd=d.std(axis=1)).dropna(subset=["saved"])
    zs = ((j.saved - d.mean(axis=1).reindex(j.index)).abs() / j.sd.clip(lower=1e-4))
    say(f"{len(j)} terms, 12 tie draws: largest range {(j.hi - j.lo).max():.4f} mbit; saved value within 3 sd of the draws in {100 * (zs <= 3).mean():.1f}%; largest distance from the mean {(j.saved - d.mean(axis=1).reindex(j.index)).abs().max():.4f} mbit")
    h = j[j.index.get_level_values("season").isin(["Jun-Jul", "Aug-Sep"]) & j.index.get_level_values("wetness").isin(["API", "A7"])]
    say(h.loc[h.index.get_level_values("term").isin(["II", "red_imin", "syn_imin"]), ["saved", "lo", "hi"]].round(4).to_string())
elif part == "eq7":
    m = panel(["R2_imerg", "API_imerg", "A7_imerg", "sm1_pre"]); rb, y, L = bins(m, "R2_imerg"), m.landslide.to_numpy(), pd.factorize(m.loc_id)[0]
    sw = pd.read_csv(P / "011__seasonal_switch_test/combined/seasonal_switch.csv")
    for w, col in (("API", "API_imerg"), ("A7", "A7_imerg"), ("sm1_0-7cm", "sm1_pre")):
        wb, v = bins(m, col), []
        for ms in ([6, 7], [8, 9]):
            k = m.month.isin(ms).to_numpy(); r_, w_, y_, l_ = rb[k], wb[k], y[k], L[k]; o = np.argsort(l_, kind="stable"); nn = []
            for _ in range(50):
                z = np.empty(len(o), int); z[o] = w_[np.lexsort((rng.random(len(o)), l_))]; nn.append(eqs(r_, z, y_)["II"])
            v.append(eqs(r_, w_, y_)["II"] - np.mean(nn))
        q = sw[(sw.rain == "imerg") & (sw.pct_scope == "MayOct") & (sw.wetness == w)].iloc[0]
        say(f"Eq. (7) {w}: early {v[0]:.4f}, late {v[1]:.4f}, change {v[1] - v[0]:.4f} | saved {q.II_early_corr:.4f}, {q.II_late_corr:.4f}, {q.dII:.4f} (shuffles are random)")
elif part == "eq8":
    f = P / "013__xgb_shap_interactions/combined"; g = pd.read_csv(f / "info_gain.csv"); o = pd.read_csv(f / "oof_predictions.csv.gz")
    mo, w = pd.to_datetime(o.date).dt.month, 0
    S = {"May-Oct": range(5, 11), "early_Jun-Jul": [6, 7], "late_Aug-Sep": [8, 9]}
    for r in g.itertuples():
        a, b = o[f"{r.rain}__{r.wetness}__M0"], o[f"{r.rain}__{r.wetness}__M1"]; k = mo.isin(list(S[r.season])) & a.notna() & b.notna(); y = o.landslide[k]
        l0, l1 = [-np.log(np.where(y == 1, q[k], 1 - q[k])) for q in (a, b)]
        assert k.sum() == r.n_days
        w = max(w, abs(((l0 - l1) / np.log(2)).mean() * 1e3 - r.gain_mbits))
    say(f"Eq. (8): {len(g)} values of G recomputed; largest difference {w:.1e} mbit")
(OUT / f"{part}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
