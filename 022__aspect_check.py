"""
022__aspect_check.py
Landslide frequency ratio by slope aspect in the 2023 training sample of 017
(landslides vs affected-zone negatives). It documents why aspect was left out
of the main susceptibility map (possible mapping bias of the inventory).
Frequency ratio FR = share of landslides in a sector / share of negatives in it.
Also by slope class (<15, 15-25, >25 deg) to check that the pattern is not a
by-product of slope steepness.

Usage (env 20_water_Landslide_special_issue): python 022__aspect_check.py
Input : 017__susceptibility_model/training_points.csv
Output: 022__aspect_check/aspect_frequency_ratio.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem
OUT.mkdir(exist_ok=True)
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

t = pd.read_csv(ROOT / "017__susceptibility_model" / "training_points.csv")
az = np.degrees(np.arctan2(t.aspect_sin, t.aspect_cos)) % 360
t["sector"] = np.array(SECTORS)[(((az + 22.5) % 360) // 45).astype(int)]
t["slope_class"] = pd.cut(t.slope, [-1, 15, 25, 90], labels=["<15", "15-25", ">25"]).astype(str)

rows = []
for cls, g in [("all", t)] + list(t.groupby("slope_class")):
    pos, neg = g[g.landslide == 1], g[g.landslide == 0]
    for s in SECTORS:
        sp, sn = (pos.sector == s).mean(), (neg.sector == s).mean()
        rows.append({"slope_class": cls, "sector": s, "n_landslides": int((pos.sector == s).sum()),
                     "n_negatives": int((neg.sector == s).sum()), "fr": sp / sn if sn > 0 else np.nan})
res = pd.DataFrame(rows)
res.round(3).to_csv(OUT / "aspect_frequency_ratio.csv", index=False)
print(res.pivot(index="sector", columns="slope_class", values="fr").loc[SECTORS].round(2).to_string())
