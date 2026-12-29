"""
007__same_period_control.py
Control for 006. SMAP exists only from 2015-04, so its positive interaction
information (II = Syn - Red) could be a PERIOD effect. Here every wetness
variable is evaluated on exactly the same location-days where SMAP is
available, with the same estimator (discrete PID, tail4 bins, I_min), the
date-cluster bootstrap and the within-location shuffle null.

Input : 004__build_event_panel/panel.csv.gz
Output: 007__same_period_control/same_period_II.csv
"""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

L3 = importlib.import_module("006__pid_synergy_rev_01")

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem / L3.RUN if L3.RUN else ROOT / Path(__file__).stem
OUT.mkdir(parents=True, exist_ok=True)
EDGES = L3.BINS["tail4"]
K = len(EDGES) - 1
C = K * K * 2
N_BOOT, N_NULL = 300, 50
rng = np.random.default_rng(7)

p = pd.read_csv(L3.IN, parse_dates=["date"])
p = p[p["month"].between(5, 10) & p["smap_rz_pre"].notna() & (p["year"] <= L3.MAXYEAR)].reset_index(drop=True)
print(f"SMAP-period May-Oct: {len(p):,} location-days, {int(p.landslide.sum())} events")

y = p["landslide"].to_numpy()
_, d = np.unique(p["date"].to_numpy(), return_inverse=True)
nd = d.max() + 1
loc = p["loc_id"].to_numpy()
rows = []
for rain in ["imerg", "chirps"]:
    rb = L3.to_bins(L3.within_loc_pct(p, f"R2_{rain}"), EDGES)
    for wname, col in {"smap_rootzone": "smap_rz_pre", "smap_surface": "smap_sfc_pre",
                       "sm1_0-7cm": "sm1_pre", "sm2_7-28cm": "sm2_pre", "sm3_28-100cm": "sm3_pre",
                       "API": f"API_{rain}", "A7": f"A7_{rain}"}.items():
        wp = L3.within_loc_pct(p, col)
        cell = (rb * K + L3.to_bins(wp, EDGES)) * 2 + y
        M = np.bincount(d * C + cell, minlength=nd * C).reshape(nd, C)
        pt = L3.pid_discrete(M.sum(0).reshape(K, K, 2).astype(float))
        bs = []
        for _ in range(N_BOOT):
            w = np.bincount(rng.integers(0, nd, nd), minlength=nd)
            bs.append(L3.pid_discrete((w[:, None] * M).sum(0).reshape(K, K, 2).astype(float))["II"])
        ns = []
        for _ in range(N_NULL):
            wsh = pd.Series(wp).groupby(loc).transform(
                lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).to_numpy()).to_numpy()
            cs = (rb * K + L3.to_bins(wsh, EDGES)) * 2 + y
            ns.append(L3.pid_discrete(np.bincount(cs, minlength=C).reshape(K, K, 2).astype(float))["II"])
        ns = np.array(ns)
        rows.append({"rain": rain, "wetness": wname, "I_RW_mbits": pt["I_RW"] * 1e3,
                     "syn_%": 100 * pt["syn_imin"] / pt["I_RW"], "red_%": 100 * pt["red_imin"] / pt["I_RW"],
                     "II_mbits": pt["II"] * 1e3, "II_corr_mbits": (pt["II"] - ns.mean()) * 1e3,
                     "II_ci_lo": np.percentile(bs, 2.5) * 1e3, "II_ci_hi": np.percentile(bs, 97.5) * 1e3,
                     "p_vs_null": (np.sum(ns >= pt["II"]) + 1) / (N_NULL + 1)})
res = pd.DataFrame(rows).round(3)
res.to_csv(OUT / "same_period_II.csv", index=False)
print(res.to_string(index=False))
