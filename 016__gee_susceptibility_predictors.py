"""
016__gee_susceptibility_predictors.py
Stage "WHERE": 30 m landslide susceptibility for the Chittagong Hill Tracts
(Bandarban - Cox's Bazar hills) from the NASA manual inventory of the
6 August 2023 rainfall event (1,811 points, PlanetScope; Vershel et al. 2025
COOLR new inventories, doi:10.6084/m9.figshare.26972467).

Step 1 (local)
  - copies the inventory to data/raw/coolr_bd_2023-08-06.gpkg (durable copy)
  - domain = box lon 92.00-92.70, lat 21.60-22.75 (contains >99% of points;
    the inventory is an event inventory, so negatives are drawn only where the
    mappers looked, not across all of the CHT)
  - positives = inventory points (one per 30 m pixel)
  - negatives = 3x random points in the domain, >= 100 m from any landslide
  - hist = GLC/UGLC catalogue events 2007-2018 inside the domain (independent
    temporal check of the map)
Step 2 (GEE) predictor stack, 30 m, EPSG:32646
  terrain   : elev, slope, aspect_sin, aspect_cos, curv (-Laplacian), tpi150,
              tpi500, relief500 (Copernicus GLO-30 2024_1)
  soil-water: twi, hand, dist_stream (MERIT Hydro), clay_0_5, clay_30_60,
              sand_0_5, sand_30_60, bdod_0_5 (SoilGrids 250 m)
  surface   : landcover (ESA WorldCover 2021), ndvi (Sentinel-2 SR, Jan-Mar 2023,
              pre-monsoon), dist_road (GRIP4)
  climate   : clim_jjas_mm (CHIRPS mean Jun-Sep total 2001-2022)
  trigger   : ev_rain_mm (IMERG V07 1-8 Aug 2023), ante30_mm (IMERG 2-31 Jul 2023),
  (event)     smap_rz_pre (SMAP L4 v008 root zone 29-31 Jul 2023)
  The trigger bands let 017 separate the 2023 storm footprint from static
  susceptibility (trigger-normalised map).
  Exports: points table (CSV) + predictor stack (GeoTIFF, may be split in tiles)

Usage (env 20_water_Landslide_special_issue):
  python 016__gee_susceptibility_predictors.py <inventory .gdb> --dry-run
  python 016__gee_susceptibility_predictors.py <inventory .gdb>
  (after the first run the .gdb argument can be omitted: the gpkg copy is used)
Output: 016__gee_susceptibility_predictors/points.csv, domain.geojson, tasks.txt
        Drive/GEE_exports_landslide/cht_points_sampled.csv, cht_stack*.tif
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

PROJECT_ID = "your-earth-engine-project"
ROOT = Path(__file__).parent
OUT = ROOT / Path(__file__).stem
OUT.mkdir(exist_ok=True)
GPKG = ROOT / "data" / "raw" / "coolr_bd_2023-08-06.gpkg"
DRIVE_FOLDER = "GEE_exports_landslide"
DOMAIN = (92.00, 21.60, 92.70, 22.75)      # lon_min, lat_min, lon_max, lat_max
CRS_M = 32646
NEG_RATIO, NEG_BUFFER_M, SEED = 3, 100, 16
SCALE = 30


# ---------------- step 1: points ----------------
def load_inventory(gdb):
    if not GPKG.exists():
        if gdb is None:
            raise SystemExit("First run needs the path to nasa_coolr_new_events.gdb")
        d = gpd.read_file(gdb, layer="nasa_coolr_events_new_point")
        d = d[d.ev_title.str.contains("Bangladesh, 2023-08-06", na=False)]
        d.to_file(GPKG, driver="GPKG")
        print(f"Saved durable copy: {GPKG} ({len(d)} points)")
    return gpd.read_file(GPKG)


def build_points(inv):
    dom = box(*DOMAIN)
    inv = inv[inv.within(dom)].to_crs(CRS_M)
    pix = inv.geometry.apply(lambda p: (round(p.x / SCALE), round(p.y / SCALE)))
    pos = inv[~pix.duplicated()].copy()
    print(f"Inventory: {len(inv)} points in domain -> {len(pos)} unique 30 m pixels")

    rng = np.random.default_rng(SEED)
    dom_m = gpd.GeoSeries([dom], crs=4326).to_crs(CRS_M).iloc[0]
    x0, y0, x1, y1 = dom_m.bounds
    need = NEG_RATIO * len(pos)
    cand = gpd.GeoDataFrame(geometry=gpd.points_from_xy(rng.uniform(x0, x1, need * 3),
                                                        rng.uniform(y0, y1, need * 3)), crs=CRS_M)
    cand = cand[cand.within(dom_m)]
    near = gpd.sjoin_nearest(cand, pos[["geometry"]], distance_col="d")
    cand = cand.loc[near.loc[near.d >= NEG_BUFFER_M].index.unique()].iloc[:need]

    ev = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "events_combined.csv")
    ev = ev[ev.longitude.between(DOMAIN[0], DOMAIN[2]) & ev.latitude.between(DOMAIN[1], DOMAIN[3])]
    hist = gpd.GeoDataFrame(ev[["event_id", "date", "location_accuracy", "source"]],
                            geometry=gpd.points_from_xy(ev.longitude, ev.latitude), crs=4326)

    pts = pd.concat([
        gpd.GeoDataFrame({"pid": [f"P{i:05d}" for i in range(len(pos))], "set": "pos", "landslide": 1},
                         geometry=pos.geometry.to_crs(4326).values, crs=4326),
        gpd.GeoDataFrame({"pid": [f"N{i:05d}" for i in range(len(cand))], "set": "neg", "landslide": 0},
                         geometry=cand.geometry.to_crs(4326).values, crs=4326),
        hist.assign(pid=[f"H{i:04d}" for i in range(len(hist))], set="hist", landslide=1)
            [["pid", "set", "landslide", "event_id", "date", "location_accuracy", "source", "geometry"]],
    ], ignore_index=True)
    pts["lon"], pts["lat"] = pts.geometry.x.round(6), pts.geometry.y.round(6)
    pts.drop(columns="geometry").to_csv(OUT / "points.csv", index=False)
    (OUT / "domain.geojson").write_text(json.dumps(
        gpd.GeoSeries([dom], crs=4326).__geo_interface__))
    print(f"Points: {len(pos)} positives, {len(cand)} negatives (>= {NEG_BUFFER_M} m), "
          f"{len(hist)} historic catalogue events -> {OUT / 'points.csv'}")
    return pts


# ---------------- step 2: GEE stack ----------------
def build_stack(ee, region):
    proj = ee.Projection(f"EPSG:{CRS_M}").atScale(SCALE)
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").filterBounds(region).select("DEM") \
        .mosaic().setDefaultProjection(proj).rename("elev")
    slope = ee.Terrain.slope(dem)                      # float degrees (Terrain.products rounds)
    asp = ee.Terrain.aspect(dem).multiply(np.pi / 180)
    lap = ee.Kernel.laplacian8(normalize=False)
    curv = dem.convolve(lap).multiply(-1).divide(SCALE * SCALE).rename("curv")
    tpi150 = dem.subtract(dem.focalMean(150, "circle", "meters")).rename("tpi150")
    tpi500 = dem.subtract(dem.focalMean(500, "circle", "meters")).rename("tpi500")
    relief = dem.focalMax(500, "circle", "meters").subtract(dem.focalMin(500, "circle", "meters")).rename("relief500")

    merit = ee.Image("MERIT/Hydro/v1_0_1")
    upa = merit.select("upa")                                            # km2
    tanb = slope.max(0.1).multiply(np.pi / 180).tan()
    twi = upa.multiply(1e6).divide(90).log().subtract(tanb.log()).rename("twi")
    streams = upa.gt(1).selfMask().reproject(proj)
    dist_stream = streams.unmask(0).fastDistanceTransform(256).sqrt().multiply(SCALE).rename("dist_stream")

    def sg(asset, band, name):
        return ee.Image(f"projects/soilgrids-isric/{asset}").select(band).rename(name)
    soil = ee.Image.cat([sg("clay_mean", "clay_0-5cm_mean", "clay_0_5"),
                         sg("clay_mean", "clay_30-60cm_mean", "clay_30_60"),
                         sg("sand_mean", "sand_0-5cm_mean", "sand_0_5"),
                         sg("sand_mean", "sand_30-60cm_mean", "sand_30_60"),
                         sg("bdod_mean", "bdod_0-5cm_mean", "bdod_0_5")])

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().rename("landcover") \
        .reduceResolution(ee.Reducer.mode(), maxPixels=16).reproject(proj)

    def s2mask(im):
        scl = im.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return im.updateMask(ok)
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region) \
        .filterDate("2023-01-01", "2023-04-01").map(s2mask).median()
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("ndvi")

    roads = ee.FeatureCollection("projects/sat-io/open-datasets/GRIP4/South-East-Asia") \
        .filterBounds(region.buffer(20000))
    rimg = ee.Image(0).byte().paint(roads, 1).selfMask().reproject(proj)
    dist_road = rimg.unmask(0).fastDistanceTransform(512).sqrt().multiply(SCALE).rename("dist_road")

    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filter(ee.Filter.calendarRange(6, 9, "month")) \
        .filterDate("2001-01-01", "2023-01-01")
    clim = chirps.sum().divide(22).rename("clim_jjas_mm")
    imerg = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")
    ev_rain = imerg.filterDate("2023-08-01", "2023-08-09").sum().multiply(0.5).rename("ev_rain_mm")
    ante30 = imerg.filterDate("2023-07-02", "2023-08-01").sum().multiply(0.5).rename("ante30_mm")
    smap = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008").filterDate("2023-07-29", "2023-08-01") \
        .select("sm_rootzone").mean().rename("smap_rz_pre")

    return ee.Image.cat([dem, slope, asp.sin().rename("aspect_sin"), asp.cos().rename("aspect_cos"),
                         curv, tpi150, tpi500, relief, twi, merit.select("hnd").rename("hand"),
                         dist_stream, soil, wc, ndvi, dist_road, clim, ev_rain, ante30, smap]).toFloat()


def run_gee(pts, dry_run):
    import ee
    ee.Initialize(project=PROJECT_ID)
    region = ee.Geometry.Rectangle(list(DOMAIN), proj="EPSG:4326", geodesic=False)
    stack = build_stack(ee, region)
    bands = stack.bandNames().getInfo()
    print(f"Stack: {len(bands)} bands: {bands}")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"pid": r.pid})
                               for r in pts.itertuples()])
    if dry_run:
        test = fc.filter(ee.Filter.inList("pid", ["P00000", "P00500", "N00000", "N02000", "H0000"]))
        rows = [f["properties"] for f in stack.sampleRegions(test, scale=SCALE, geometries=False).getInfo()["features"]]
        print(pd.DataFrame(rows).set_index("pid").T.round(3).to_string())
        print("\nDry run OK - no tasks submitted.")
        return
    t1 = ee.batch.Export.table.toDrive(
        collection=stack.sampleRegions(fc, scale=SCALE, geometries=False, tileScale=4),
        description="cht_points_sampled", folder=DRIVE_FOLDER, fileNamePrefix="cht_points_sampled",
        fileFormat="CSV", selectors=["pid"] + bands)
    t2 = ee.batch.Export.image.toDrive(
        image=stack, description="cht_stack", folder=DRIVE_FOLDER, fileNamePrefix="cht_stack",
        region=region, scale=SCALE, crs=f"EPSG:{CRS_M}", maxPixels=1e10, fileFormat="GeoTIFF")
    for t in (t1, t2):
        t.start()
        print(f"  submitted {t.config['description'] if hasattr(t, 'config') else ''} ({t.id})")
    (OUT / "tasks.txt").write_text("cht_points_sampled\ncht_stack")
    print(f"\nThen: python 003__download_from_drive.py --task-file {OUT.name}/tasks.txt --dest {OUT.name}/gee")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gdb", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_gee(build_points(load_inventory(a.gdb)), a.dry_run)
