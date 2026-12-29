"""
003__download_from_drive.py
Waits for the 002 export tasks to finish, then downloads the CSVs straight from
Google Drive (folder GEE_exports_landslide) into
002__extract_daily_rain_soilmoisture/gee/, using the Earth Engine login
(its token already has Drive access). No manual Drive download needed.

Usage (env: 20_water_Landslide_special_issue):
  python 003__download_from_drive.py                       # the 12 002 tasks
  python 003__download_from_drive.py --task-file 010__merge_uglc_and_export/tasks.txt --dest 010__merge_uglc_and_export/gee   # the 010 tasks
"""
import argparse
import time
from pathlib import Path

import ee
import google.auth.transport.requests as gr
import requests

PROJECT_ID = "your-earth-engine-project"
ROOT = Path(__file__).parent
DEST = ROOT / "002__extract_daily_rain_soilmoisture" / "gee"
PREFIX = "daily_drivers_"
YEARS = range(2006, 2018)
POLL_SECONDS = 60


def wait_for_tasks(wanted):
    while True:
        latest = {}
        for t in ee.data.getTaskList():          # newest first
            if t["description"] in wanted and t["description"] not in latest:
                latest[t["description"]] = t["state"]
        failed = {k: v for k, v in latest.items() if v in ("FAILED", "CANCELLED")}
        if failed:
            raise SystemExit(f"Tasks failed: {failed} - rerun 002 for those years.")
        done = sum(v == "COMPLETED" for v in latest.values())
        print(f"{time.strftime('%H:%M:%S')}  {done}/{len(wanted)} tasks completed")
        if done == len(wanted):
            return
        time.sleep(POLL_SECONDS)


def download(wanted, dest):
    creds = ee.data.get_persistent_credentials()
    creds.refresh(gr.Request())
    h = {"Authorization": "Bearer " + creds.token}
    api = "https://www.googleapis.com/drive/v3/files"
    folders = requests.get(api, headers=h, timeout=60, params={
        "q": "name='GEE_exports_landslide' and mimeType='application/vnd.google-apps.folder' "
             "and trashed=false", "fields": "files(id)"}).json()["files"]
    if not folders:
        raise SystemExit("Drive folder GEE_exports_landslide not found.")
    files = requests.get(api, headers=h, timeout=60, params={
        "q": f"'{folders[0]['id']}' in parents and trashed=false",
        "fields": "files(id,name,size,modifiedTime)", "orderBy": "modifiedTime desc",
        "pageSize": 1000}).json()["files"]

    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    for f in files:                       # newest first: keep the latest copy of each name
        if not any(f["name"].split(".")[0].split("-")[0] == w for w in wanted) or f["name"] in seen:
            continue
        seen.add(f["name"])
        # GeoTIFF exports may be split in tiles (name-0000000000-0000000000.tif): prefix match
        with requests.get(f"{api}/{f['id']}", headers=h, params={"alt": "media"},
                          timeout=600, stream=True) as r:
            r.raise_for_status()
            n = 0
            with open(dest / f["name"], "wb") as fh:
                for chunk in r.iter_content(1 << 22):
                    fh.write(chunk)
                    n += len(chunk)
        print(f"  downloaded {f['name']}  ({n / 1e6:.1f} MB)")
    print(f"{len(seen)} files saved to {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-file", help="text file with one task name per line")
    ap.add_argument("--dest", default=str(DEST))
    a = ap.parse_args()
    wanted = (set(Path(a.task_file).read_text().split()) if a.task_file
              else {f"{PREFIX}{y}" for y in YEARS})
    ee.Initialize(project=PROJECT_ID)
    wait_for_tasks(wanted)
    download(wanted, ROOT / a.dest)
