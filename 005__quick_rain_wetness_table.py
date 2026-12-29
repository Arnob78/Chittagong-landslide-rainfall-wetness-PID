"""
005__quick_rain_wetness_table.py
Landslides per 10,000 location-days by 2-day rain bin x within-location wetness
tercile (May-Oct). Prints only. Set LS_PANEL=combined for the GLC+UGLC panel.
"""
import os
from pathlib import Path

import pandas as pd

TAG = os.environ.get("LS_PANEL", "")
p = pd.read_csv(Path(__file__).parent / "004__build_event_panel"
                / (f"panel_{TAG}.csv.gz" if TAG else "panel.csv.gz"))
m = p[p.month.between(5, 10)].copy()
# soil wetness as percentile within each location (removes soil-type saturation level)
for c in ["sm1_pre", "sm3_pre", "API_imerg"]:
    m[c + "_pct"] = m.groupby("loc_id")[c].rank(pct=True)
m["rain_bin"] = pd.cut(m.R2_imerg, [-1, 10, 30, 60, 100, 1e4], labels=["<10", "10-30", "30-60", "60-100", ">100"])
for c in ["sm1_pre_pct", "sm3_pre_pct", "API_imerg_pct"]:
    m["wet_bin"] = pd.cut(m[c], [0, 1/3, 2/3, 1], labels=["dry third", "middle", "wet third"])
    t = m.groupby(["wet_bin", "rain_bin"], observed=True).landslide.agg(["sum", "count"])
    rate = (t["sum"] / t["count"] * 1e4).unstack().round(1)
    print(f"\nLandslides per 10,000 location-days (May-Oct), wetness = {c}, rows; 2-day IMERG rain (mm), columns")
    print(rate.to_string())
    print("events:", t["sum"].unstack().to_string())
