"""
008__scan_uglc_region.py
Scans the Unified Global Landslide Catalogue (UGLC point, Mancino et al. 2026,
ESSD 18:4697, doi:10.5281/zenodo.18643456, CC BY-NC 4.0) for dated landslides in
the study region (Bangladesh + NE India + adjacent hills, 2007 onward). This
checks whether events after 2017 (the SMAP era) are available beyond the NASA
GLC export.

Usage: python 008__scan_uglc_region.py <path to UGLC_point.csv>
Output: data/raw/UGLC_point_region.csv  (region subset, all dates)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
BOX = dict(lon=(87.5, 97.5), lat=(20.0, 29.5))

df = pd.read_csv(sys.argv[1], sep="|", low_memory=False)
xy = df["WKT_GEOM"].str.extract(r"POINT \(([-\d.eE]+) ([-\d.eE]+)\)").astype(float)
df["lon"], df["lat"] = xy[0], xy[1]
reg = df[df.lon.between(*BOX["lon"]) & df.lat.between(*BOX["lat"])].copy()
reg.to_csv(ROOT / "data" / "raw" / "UGLC_point_region.csv", index=False)

reg["start"] = pd.to_datetime(reg["START DATE"], format="%Y/%m/%d", errors="coerce")
reg["end"] = pd.to_datetime(reg["END DATE"], format="%Y/%m/%d", errors="coerce")
day = reg[(reg.start == reg.end) & (reg.start >= "2007-01-01")].copy()
print(f"UGLC total {len(df):,} | in region {len(reg):,} | exact single-day date since 2007: {len(day):,}")
print("\nRegion records by source:")
print(reg["OLD DATASET"].value_counts().to_string())
print("\nExact-date records since 2007, by source and year:")
print(day.groupby([day["OLD DATASET"], day.start.dt.year]).size().unstack(fill_value=0).to_string())
print("\nTriggers (exact-date, since 2007):", day["PHYSICAL FACTORS"].value_counts().head(8).to_dict())
print("Distinct event dates since 2015:", day.loc[day.start >= "2015-01-01", "start"].nunique())
