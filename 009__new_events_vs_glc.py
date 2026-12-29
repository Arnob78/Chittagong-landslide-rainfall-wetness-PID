"""
009__new_events_vs_glc.py
How many UGLC events in the study region are NEW compared with the GLC events
already used (002 events_selected.csv)? A UGLC record counts as a duplicate if
a GLC event lies within 10 km and +-1 day. Restricted to rainfall-triggered,
exact single-day records, and to the same region as 002: Bangladesh, the NE
India states incl. Sikkim (approximated by longitude), and the CHT box.

Input : data/raw/UGLC_point_region.csv (from 008)
        002__extract_daily_rain_soilmoisture/events_selected.csv
Output: 009__new_events_vs_glc/uglc_new_events.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem
OUT.mkdir(exist_ok=True)

u = pd.read_csv(ROOT / "data" / "raw" / "UGLC_point_region.csv", low_memory=False)
u["date"] = pd.to_datetime(u["START DATE"], format="%Y/%m/%d", errors="coerce")
u = u[(u["START DATE"] == u["END DATE"]) & (u.date >= "2007-01-01")
      & u["PHYSICAL FACTORS"].str.contains("rainfall", na=False)]
cht = u.lat.between(20.5, 23.9) & u.lon.between(91.2, 92.8)
nei = (u.COUNTRY == "India") & ((u.lon >= 89.7) | (u.lat.between(27.0, 28.2) & u.lon.between(88.0, 88.95)))
u = u[(u.COUNTRY == "Bangladesh") | nei | cht].copy()

g = pd.read_csv(ROOT / "002__extract_daily_rain_soilmoisture" / "events_selected.csv", parse_dates=["date"])


def km(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = (np.sin((lat2 - lat1) * r / 2) ** 2
         + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


dup = []
for r in u.itertuples():
    c = g[(g.date - r.date).abs() <= pd.Timedelta(days=1)]
    dup.append(bool(len(c)) and km(r.lat, r.lon, c.latitude.to_numpy(), c.longitude.to_numpy()).min() <= 10)
u["dup_of_glc"] = dup
new = u[~u.dup_of_glc]
new.to_csv(OUT / "uglc_new_events.csv", index=False)

smap = new.date >= "2015-04-01"
print(f"UGLC rainfall exact-date records in 002 region: {len(u)} | duplicates of GLC: {u.dup_of_glc.sum()} "
      f"| NEW: {len(new)}")
print("NEW by source:", new["OLD DATASET"].value_counts().to_dict())
print(f"NEW distinct dates: all {new.date.nunique()} | SMAP era (>=2015-04) {new.loc[smap, 'date'].nunique()}")
print("NEW SMAP-era records by year:", new.loc[smap, "date"].dt.year.value_counts().sort_index().to_dict())
print(f"\nCurrent GLC SMAP-era dates: {g.loc[g.date >= '2015-04-01', 'date'].nunique()} "
      f"-> combined: {pd.concat([g.loc[g.date >= '2015-04-01', 'date'], new.loc[smap, 'date']]).nunique()}")
