"""
010__merge_uglc_and_export.py
Adds the NEW UGLC landslide records (009: not within 10 km / +-1 day of a GLC
event) to the GLC events of 002, and exports only the missing GEE driver data:
  - existing 276 002 locations : 2018 only (002 already covers 2006-11 .. 2017)
  - new locations               : 2006-11-01 .. 2018-12-31, one task per year
Events kept: 2007-01-01 .. 2018-12-31 (the 2023 Bangladesh inventory is left
for the 30 m susceptibility map). Existing loc_ids are kept unchanged.

Usage (env: 20_water_Landslide_special_issue):
  python 010__merge_uglc_and_export.py --dry-run   # merge + test one day
  python 010__merge_uglc_and_export.py             # merge + submit exports

Input : 002__extract_daily_rain_soilmoisture/events_selected.csv, locations.csv
        009__new_events_vs_glc/uglc_new_events.csv
Output: 010__merge_uglc_and_export/events_combined.csv, locations_combined.csv,
        tasks.txt (task names, read by 003 --task-file)
        Google Drive/GEE_exports_landslide/drivers2_*.csv
"""
import importlib
import argparse
from pathlib import Path

import pandas as pd

L1 = importlib.import_module("002__extract_daily_rain_soilmoisture")

ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem
OUT.mkdir(exist_ok=True)
EV_END = "2018-12-31"
L1.END = "2019-01-01"          # year_table() clamps to this


def merge():
    g = pd.read_csv(L1.OUT / "events_selected.csv", parse_dates=["date"]).assign(source="GLC")
    locs = pd.read_csv(L1.OUT / "locations.csv")
    u = pd.read_csv(ROOT / "009__new_events_vs_glc" / "uglc_new_events.csv",
                    parse_dates=["date"], low_memory=False)
    u = u[u.date.between("2007-01-01", EV_END)].copy()
    u = pd.DataFrame({
        "event_id": "U" + u["ID"].astype(str), "date": u["date"],
        "latitude": u["lat"], "longitude": u["lon"],
        "location_accuracy": u["ACCURACY"].astype(str) + "m",
        "landslide_trigger": u["PHYSICAL FACTORS"], "landslide_category": u["TYPE"],
        "landslide_size": "", "country_name": u["COUNTRY"], "admin_division_name": "",
        "fatality_count": u["FATALITIES"], "event_title": u["NOTES"].str.slice(0, 150),
        "source": "UGLC:" + u["OLD DATASET"].str.slice(0, 40)})
    u["lat_r"], u["lon_r"] = u.latitude.round(L1.LOC_ROUND), u.longitude.round(L1.LOC_ROUND)
    u = u.merge(locs[["loc_id", "lat_r", "lon_r"]], on=["lat_r", "lon_r"], how="left")

    new_xy = u.loc[u.loc_id.isna(), ["lat_r", "lon_r"]].drop_duplicates() \
              .sort_values(["lat_r", "lon_r"]).reset_index(drop=True)
    n0 = len(locs)
    new_xy.insert(0, "loc_id", [f"L{n0 + i:04d}" for i in range(len(new_xy))])
    u = u.drop(columns="loc_id").merge(
        pd.concat([locs[["loc_id", "lat_r", "lon_r"]], new_xy]), on=["lat_r", "lon_r"])

    ev = pd.concat([g, u.drop(columns=["lat_r", "lon_r"])], ignore_index=True).sort_values("date")
    counts = ev.groupby("loc_id").size().rename("n_events")
    allloc = pd.concat([locs.drop(columns="n_events").assign(is_new=False),
                        new_xy.assign(is_new=True)], ignore_index=True)
    allloc = allloc.merge(counts, on="loc_id", how="left").fillna({"n_events": 0})
    ev.to_csv(OUT / "events_combined.csv", index=False)
    allloc.to_csv(OUT / "locations_combined.csv", index=False)

    print(f"GLC {len(g)} + UGLC new {len(u)} = {len(ev)} records on {ev.date.nunique()} dates")
    print("Records by year and source:")
    print(ev.groupby([ev.date.dt.year, ev.source.str.slice(0, 4)]).size().unstack(fill_value=0).to_string())
    sm = ev.date >= "2015-04-01"
    print(f"SMAP era (>=2015-04): {sm.sum()} records, {ev.loc[sm, 'date'].nunique()} dates")
    print(f"Locations: {n0} existing + {len(new_xy)} new")
    return allloc


def run_gee(allloc, dry_run):
    import ee
    ee.Initialize(project=L1.PROJECT_ID)
    cols = L1.build_collections(ee)

    def fc(df):
        return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon_r, r.lat_r]),
                                                {"loc_id": r.loc_id}) for r in df.itertuples()])
    old_pts, new_pts = fc(allloc[~allloc.is_new]), fc(allloc[allloc.is_new])

    if dry_run:
        img = L1.daily_image(ee, cols, ee.Date("2018-06-13"))
        rows = [f["properties"] for f in img.reduceRegions(
            collection=new_pts.limit(5), reducer=ee.Reducer.first(),
            scale=L1.SAMPLE_SCALE).getInfo()["features"]]
        print("\nTest day 2018-06-13, new locations:\n" + pd.DataFrame(rows).to_string(index=False))
        print("\nDry run OK - no tasks submitted.")
        return

    jobs = [("drivers2_old_2018", old_pts, 2018)] + \
           [(f"drivers2_new_{y}", new_pts, y) for y in range(2006, 2019)]
    for name, pts, year in jobs:
        t = ee.batch.Export.table.toDrive(
            collection=L1.year_table(ee, cols, pts, year), description=name,
            folder=L1.DRIVE_FOLDER, fileNamePrefix=name, fileFormat="CSV",
            selectors=["loc_id", "date"] + L1.DRIVER_BANDS)
        t.start()
        print(f"  submitted {name}  ({t.id})")
    (OUT / "tasks.txt").write_text("\n".join(j[0] for j in jobs))
    print(f"\n{len(jobs)} tasks submitted. Then: python 003__download_from_drive.py "
          f"--task-file {OUT.name}/tasks.txt --dest {OUT.name}/gee")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_gee(merge(), a.dry_run)
