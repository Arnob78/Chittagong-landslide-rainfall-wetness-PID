"""
002__extract_daily_rain_soilmoisture.py
Builds the daily rainfall + soil-moisture dataset for the soil-water synergy
(PID) analysis of rainfall-triggered landslides in Bangladesh + NE India.

Step 1 (local): select landslide events from the NASA Global Landslide Catalog
        (Kirschbaum et al. 2015, Geomorphology 249:4-15) and list the unique
        event locations.
Step 2 (GEE)  : for every location and EVERY day 2006-11-01 .. 2017-12-31,
        sample daily drivers. Event days become 1, all other days 0 in 004.
          - CHIRPS daily rainfall           (UCSB-CHG/CHIRPS/DAILY, 0.05 deg)
          - GPM IMERG V07 daily rainfall    (NASA/GPM_L3/IMERG_V07, 0.1 deg)
          - ERA5-Land soil water, 3 layers  (ECMWF/ERA5_LAND/DAILY_AGGR, 0.1 deg)
            + ERA5-Land total precipitation
          - SMAP L4 surface / root-zone SM  (NASA/SMAP/SPL4SMGP/007, 9 km;
            only 2015-03-31 onward, blank before)
        One Drive export task per year (12 tasks) is submitted automatically.

All days are UTC days (GEE products). The GLC dates are local dates
(Bangladesh/India = UTC+5:30..+6); 004 handles this with a +-1 day window.

Usage (env: 20_water_Landslide_special_issue):
  python 002__extract_daily_rain_soilmoisture.py --dry-run   # step 1 + test one day
  python 002__extract_daily_rain_soilmoisture.py             # step 1 + submit exports

Input : data/raw/NASA_GLC_export.csv
Output: 002__extract_daily_rain_soilmoisture/events_selected.csv
        002__extract_daily_rain_soilmoisture/locations.csv
        Google Drive/GEE_exports_landslide/daily_drivers_<year>.csv
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

# ---------------- configuration ----------------
PROJECT_ID = "your-earth-engine-project"
ROOT = Path(__file__).parent
IN_CSV = ROOT / "data" / "raw" / "NASA_GLC_export.csv"
OUT = ROOT / Path(__file__).stem
DRIVE_FOLDER = "GEE_exports_landslide"

START, END = "2006-11-01", "2018-01-01"   # 2 months spin-up for antecedent indices
SMAP_START = "2015-03-31"
SAMPLE_SCALE = 1000                       # m; point sampling of coarse grids
LOC_ROUND = 2                             # decimals (~1 km) to merge duplicate points

NE_INDIA = ["Mizoram", "Tripura", "Meghalaya", "Manipur", "Nagaland",
            "Assam", "Arunachal Pradesh", "Sikkim"]
CHT_BOX = (20.5, 23.9, 91.2, 92.8)        # lat_min, lat_max, lon_min, lon_max
RAIN_TRIGGERS = ["downpour", "rain", "continuous_rain", "monsoon",
                 "tropical_cyclone", "flooding"]

DRIVER_BANDS = ["chirps_mm", "imerg_mm", "era5_tp_mm",
                "swvl1", "swvl2", "swvl3", "smap_sfc", "smap_rz"]


# ---------------- step 1: events and locations ----------------
def select_events():
    df = pd.read_csv(IN_CSV, low_memory=False)
    df["date"] = pd.to_datetime(df["event_date"], errors="coerce", format="mixed").dt.normalize()

    lat, lon = df["latitude"], df["longitude"]
    in_region = (df["country_name"].eq("Bangladesh")
                 | (df["country_name"].eq("India") & df["admin_division_name"].isin(NE_INDIA))
                 | (lat.between(*CHT_BOX[:2]) & lon.between(*CHT_BOX[2:])))
    is_rain = df["landslide_trigger"].fillna("").str.lower().isin(RAIN_TRIGGERS)
    in_time = df["date"].between(pd.Timestamp(START) + pd.Timedelta(days=60),
                                 pd.Timestamp(END) - pd.Timedelta(days=1))

    ev = df[in_region & is_rain & in_time & lat.notna() & lon.notna()].copy()
    ev["lat_r"] = ev["latitude"].round(LOC_ROUND)
    ev["lon_r"] = ev["longitude"].round(LOC_ROUND)

    locs = (ev.groupby(["lat_r", "lon_r"]).size().rename("n_events").reset_index()
              .sort_values(["lat_r", "lon_r"]).reset_index(drop=True))
    locs.insert(0, "loc_id", [f"L{i:04d}" for i in range(len(locs))])
    ev = ev.merge(locs[["loc_id", "lat_r", "lon_r"]], on=["lat_r", "lon_r"])

    keep = ["event_id", "loc_id", "date", "latitude", "longitude", "location_accuracy",
            "landslide_trigger", "landslide_category", "landslide_size",
            "country_name", "admin_division_name", "fatality_count", "event_title"]
    ev = ev[keep].sort_values("date")

    OUT.mkdir(exist_ok=True)
    ev.to_csv(OUT / "events_selected.csv", index=False)
    locs.to_csv(OUT / "locations.csv", index=False)
    print(f"Events: {len(ev)} records, {ev['date'].nunique()} dates, "
          f"{ev['date'].min():%Y-%m-%d} .. {ev['date'].max():%Y-%m-%d}")
    print(f"Locations: {len(locs)} unique points (rounded to {LOC_ROUND} decimals)")
    print("By country:", ev["country_name"].value_counts().to_dict())
    return ev, locs


# ---------------- step 2: GEE daily drivers ----------------
def build_collections(ee):
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select(["precipitation"], ["chirps_mm"])
    imerg = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")
    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(
        ["total_precipitation_sum", "volumetric_soil_water_layer_1",
         "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3"],
        ["era5_tp_m", "swvl1", "swvl2", "swvl3"])
    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/007").select(
        ["sm_surface", "sm_rootzone"], ["smap_sfc", "smap_rz"])
    return chirps, imerg, era, smap


def daily_image(ee, cols, d):
    """All drivers for UTC day d as one multi-band image."""
    chirps, imerg, era, smap = cols
    d1 = d.advance(1, "day")
    c = chirps.filterDate(d, d1).first()
    # IMERG: half-hourly mm/h -> daily total mm
    i = imerg.filterDate(d, d1).sum().multiply(0.5).rename("imerg_mm")
    e = ee.Image(era.filterDate(d, d1).first())
    # ERA5-Land is land-only: coastal points can fall in a masked cell, so fill
    # masked cells with the mean of the surrounding 3x3 native (0.1 deg) cells
    e_fill = e.focalMean(radius=1, kernelType="square", units="pixels") \
              .reproject(e.select("swvl1").projection())
    e = e.unmask(e_fill)
    e_tp = e.select("era5_tp_m").multiply(1000).rename("era5_tp_mm")
    s_col = smap.filterDate(d, d1)
    s_empty = ee.Image.constant([0, 0]).rename(["smap_sfc", "smap_rz"]).updateMask(0)
    s = ee.Image(ee.Algorithms.If(s_col.size().gt(0), s_col.mean(), s_empty))
    img = ee.Image.cat([c, i, e_tp, e.select(["swvl1", "swvl2", "swvl3"]), s])
    return img.set("date", d.format("YYYY-MM-dd"))


def year_table(ee, cols, pts, year):
    start = max(pd.Timestamp(START), pd.Timestamp(f"{year}-01-01"))
    end = min(pd.Timestamp(END), pd.Timestamp(f"{year + 1}-01-01"))
    n_days = (end - start).days
    d0 = ee.Date(start.strftime("%Y-%m-%d"))

    def one_day(k):
        d = d0.advance(k, "day")
        img = daily_image(ee, cols, d)
        date_str = d.format("YYYY-MM-dd")
        return img.reduceRegions(collection=pts, reducer=ee.Reducer.first(),
                                 scale=SAMPLE_SCALE).map(lambda f: f.set("date", date_str))

    return ee.FeatureCollection(ee.List.sequence(0, n_days - 1).map(one_day)).flatten()


def run_gee(locs, dry_run):
    import ee
    ee.Initialize(project=PROJECT_ID)
    print(f"Earth Engine initialized (project {PROJECT_ID})")
    cols = build_collections(ee)
    pts = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([r.lon_r, r.lat_r]), {"loc_id": r.loc_id})
        for r in locs.itertuples()])

    if dry_run:
        test_pts = pts.limit(5)
        for day in ["2010-06-15", "2017-06-13"]:   # pre-SMAP and SMAP-era check
            img = daily_image(ee, cols, ee.Date(day))
            fc = img.reduceRegions(collection=test_pts, reducer=ee.Reducer.first(),
                                   scale=SAMPLE_SCALE)
            rows = [f["properties"] for f in fc.getInfo()["features"]]
            print(f"\nTest day {day}:")
            print(pd.DataFrame(rows)[["loc_id"] + [b for b in DRIVER_BANDS
                                                   if b in pd.DataFrame(rows)]].to_string(index=False))
        print("\nDry run OK - no export tasks submitted.")
        return

    years = range(pd.Timestamp(START).year, pd.Timestamp(END).year)
    for year in years:
        task = ee.batch.Export.table.toDrive(
            collection=year_table(ee, cols, pts, year),
            description=f"daily_drivers_{year}",
            folder=DRIVE_FOLDER,
            fileNamePrefix=f"daily_drivers_{year}",
            fileFormat="CSV",
            selectors=["loc_id", "date"] + DRIVER_BANDS)
        task.start()
        print(f"  submitted daily_drivers_{year}  (task id {task.id})")
    print(f"\nAll tasks submitted. Watch them at https://code.earthengine.google.com/tasks\n"
          f"Then copy the CSVs from Drive/{DRIVE_FOLDER}/ to {OUT / 'gee'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="test one day, submit nothing")
    args = ap.parse_args()
    _, locations = select_events()
    run_gee(locations, args.dry_run)
