"""
018__gee_domain_daily_drivers.py
Daily rain / soil-moisture drivers on a regular 0.1 deg grid (IMERG cell
centres) covering the susceptibility domain of 016/017, 2006-11-01 .. 2023-12-31,
so that the "WHEN" model (rain + antecedent wetness, 013) can be applied to
every cell on every day and combined with the 30 m "WHERE" map (019).
Uses exactly the same GEE extraction as 002 (daily_image / year_table).

Usage (env 20_water_Landslide_special_issue):
  python 018__gee_domain_daily_drivers.py --dry-run
  python 018__gee_domain_daily_drivers.py
Output: 018__gee_domain_daily_drivers/grid_cells.csv, tasks.txt
        Drive/GEE_exports_landslide/domain_drivers_<year>.csv  (-> gee/ via 003)
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

L1 = importlib.import_module("002__extract_daily_rain_soilmoisture")
L1.START, L1.END = "2006-11-01", "2024-01-01"

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem
OUT.mkdir(exist_ok=True)
DOMAIN = (92.00, 21.60, 92.70, 22.75)


def grid():
    lons = np.round(np.arange(DOMAIN[0] + 0.05, DOMAIN[2], 0.1), 2)
    lats = np.round(np.arange(DOMAIN[1] + 0.05, DOMAIN[3], 0.1), 2)
    g = pd.DataFrame([(lo, la) for la in lats for lo in lons], columns=["lon_r", "lat_r"])
    g.insert(0, "loc_id", [f"G{i:03d}" for i in range(len(g))])
    g.to_csv(OUT / "grid_cells.csv", index=False)
    print(f"Grid: {len(lons)} x {len(lats)} = {len(g)} cells (0.1 deg)")
    return g


def main(dry):
    import ee
    ee.Initialize(project=L1.PROJECT_ID)
    g = grid()
    cols = L1.build_collections(ee)
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon_r, r.lat_r]), {"loc_id": r.loc_id})
                                for r in g.itertuples()])
    if dry:
        for day in ["2017-06-12", "2023-08-06"]:
            fc = L1.daily_image(ee, cols, ee.Date(day)).reduceRegions(
                collection=pts.limit(4), reducer=ee.Reducer.first(), scale=L1.SAMPLE_SCALE)
            print(f"\n{day}:\n" + pd.DataFrame([f["properties"] for f in fc.getInfo()["features"]])
                  .to_string(index=False))
        print("\nDry run OK - no tasks submitted.")
        return
    names = []
    for year in range(2006, 2024):
        name = f"domain_drivers_{year}"
        t = ee.batch.Export.table.toDrive(
            collection=L1.year_table(ee, cols, pts, year), description=name, folder=L1.DRIVE_FOLDER,
            fileNamePrefix=name, fileFormat="CSV", selectors=["loc_id", "date"] + L1.DRIVER_BANDS)
        t.start()
        names.append(name)
        print(f"  submitted {name} ({t.id})")
    (OUT / "tasks.txt").write_text("\n".join(names))
    print(f"\nThen: python 003__download_from_drive.py --task-file {OUT.name}/tasks.txt --dest {OUT.name}/gee")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args().dry_run)
