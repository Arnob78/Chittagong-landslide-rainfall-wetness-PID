"""
020__fig_where_when_rev_01.py
Paper figures for the data, the WHERE stage and the WHERE x WHEN case study.
  fig_study_area      regional event locations (GLC vs new UGLC), SMAP-era share,
                      susceptibility domain, 2023 inventory
  fig_susceptibility  30 m susceptibility map (017) with training zone and points,
                      SHAP importance by feature group, success-rate curve
  fig_case_study      (a) domain-mean daily hazard Jun-Sep 2023 (independent year)
                      (b) catalog event-day percentiles 2007-2018 (rain vs rain+API)
                      (c) hazard x susceptibility 2017-06-13 + catalog events
                      (d) hazard x susceptibility 2023-08-07 + inventory
Country borders: USDOS LSIB simple 2017 (GEE), cached in data/raw.

Usage (env 20_water_Landslide_special_issue): python 020__fig_where_when_rev_01.py
Output: results/020__fig_where_when_rev_01/*.png, *.pdf
"""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent      # project root: existing inputs
OUT = Path(__file__).resolve().parent / "results" / Path(__file__).stem
OUT.mkdir(parents=True, exist_ok=True)
BORDERS = ROOT / "data" / "raw" / "borders_lsib_simple.geojson"
DOMAIN = (92.00, 21.60, 92.70, 22.75)
REGION = (87.8, 20.4, 97.6, 29.6)
CRS_M = 32646
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})


def borders():
    if not BORDERS.exists():
        import ee
        ee.Initialize(project="your-earth-engine-project")
        box = ee.Geometry.Rectangle([REGION[0] - 2, REGION[1] - 2, REGION[2] + 2, REGION[3] + 2])
        fc = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filterBounds(box) \
            .map(lambda f: f.setGeometry(f.geometry().intersection(box, 100).simplify(1000)))
        BORDERS.write_text(json.dumps(fc.select(["country_na"]).getInfo()))
        print(f"Cached borders -> {BORDERS}")
    return gpd.read_file(BORDERS)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / name}.png")


# ---------------- figure 1: study area (revision 1: terrain background, clearer symbol sizes) ----------------
def terrain(ax, xlim, ylim):
    """Hillshaded Copernicus GLO-30 elevation sampled at 0.01 deg."""
    from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
    z = np.load(OUT / "dem_region_001deg.npy")
    w, n, r = REGION[0], REGION[3], 0.01
    cm = LinearSegmentedColormap.from_list("t", ["#dfe8d5", "#eee6c8", "#d9c39a", "#b99b78", "#a58f80", "#f5f5f5"])
    norm = Normalize(0, 5000)
    zz = np.sqrt(np.clip(z, 0, 5000) / 5000) * 5000            # spread the low hills
    sh = LightSource(315, 45).hillshade(z, vert_exag=6, dx=1000, dy=1000)
    img = cm(norm(zz))[..., :3] * (0.45 + 0.55 * sh[..., None])
    img[z <= 0] = (0.86, 0.92, 0.96)
    ax.imshow(np.clip(img, 0, 1), extent=[w, w + z.shape[1] * r, n - z.shape[0] * r, n], interpolation="bilinear", zorder=0)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect(1 / np.cos(np.radians(np.mean(ylim))))
    return cm


def fig_study_area(b):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import FuncNorm
    loc = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "locations_combined.csv")
    ev = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "events_combined.csv", parse_dates=["date"])
    inv = gpd.read_file(ROOT / "data" / "raw" / "coolr_bd_2023-08-06.gpkg")
    fig = plt.figure(figsize=(7.4, 5.0))
    ax = fig.add_axes([0.0, 0.06, 0.60, 0.92])
    cm = terrain(ax, (REGION[0], REGION[2]), (REGION[1], REGION[3]))
    b.plot(ax=ax, facecolor="none", edgecolor="#222", lw=0.6, zorder=2)
    classes = [(1, 1, 7, "1"), (2, 3, 30, "2-3"), (4, 99, 95, "4 or more")]
    loc = loc.sort_values("n_events", ascending=False)
    for is_new, col in ((False, "#0b3c8c"), (True, "#e0261b")):
        for lo, hi, sz, _ in classes:
            d = loc[(loc.is_new == is_new) & loc.n_events.between(lo, hi)]
            ax.scatter(d.lon_r, d.lat_r, s=sz, c=col, alpha=0.85, lw=0.35, edgecolor="white", zorder=4 if lo > 1 else 5)
    ax.add_patch(Rectangle(DOMAIN[:2], DOMAIN[2] - DOMAIN[0], DOMAIN[3] - DOMAIN[1], fill=False, ec="k", lw=1.4, zorder=6))
    ax.text(DOMAIN[2] + 0.1, DOMAIN[1] + 0.05, "susceptibility\ndomain (30 m)", fontsize=7, zorder=6)
    for name, (x, y) in {"BANGLADESH": (89.6, 23.9), "INDIA": (93.0, 26.75), "MYANMAR": (95.6, 22.3), "BHUTAN": (90.4, 27.45)}.items():
        ax.text(x, y, name, fontsize=7, color="k", ha="center", zorder=6)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    nk = (loc.is_new == False).sum()
    h = [ax.scatter([], [], s=22, c="#0b3c8c", label=f"GLC ({nk} locations)"),
         ax.scatter([], [], s=22, c="#e0261b", label=f"additional UGLC ({len(loc) - nk} locations)")]
    h += [ax.scatter([], [], s=sz, c="0.35", edgecolor="white", lw=.35, label=t) for *_, sz, t in classes]
    l1 = ax.legend(handles=h[:2], fontsize=6.5, loc="upper left", framealpha=.93); ax.add_artist(l1); l1.set_zorder(8)
    l2 = ax.legend(handles=h[2:], fontsize=6.5, loc="lower left", framealpha=.93, title="Records per location", title_fontsize=6.5)
    l2.set_zorder(8)
    sm = ScalarMappable(norm=FuncNorm((lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: np.square(v)), 0, 5000), cmap=cm)
    cax = ax.inset_axes([0.70, 0.075, 0.27, 0.02], zorder=9)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 500, 2000, 5000])
    cb.ax.tick_params(labelsize=5.5, pad=1); cb.ax.set_title("Elevation (m)", fontsize=6, pad=2)
    ax.set_title("(a) Landslide records 2007-2018", loc="left", fontsize=9)

    ax = fig.add_axes([0.70, 0.60, 0.29, 0.36])
    yr = ev.groupby([ev.date.dt.year, ev.source.str[:4]]).size().unstack(fill_value=0)
    ax.bar(yr.index, yr["GLC"], color="#0b3c8c", label="GLC")
    ax.bar(yr.index, yr["UGLC"], bottom=yr["GLC"], color="#e0261b", label="additional UGLC")
    ax.set_ylim(0, 185)
    ax.axvline(2015.25, color="k", ls="--", lw=0.8); ax.text(2015.4, 168, "SMAP", fontsize=6.5)
    ax.set_ylabel("Records"); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.set_xticks(range(2007, 2019, 3)); ax.tick_params(labelsize=7)
    ax.set_title("(b) Records per year", loc="left", fontsize=9)

    ax = fig.add_axes([0.70, 0.06, 0.29, 0.42])
    terrain(ax, (91.6, 93.1), (21.4, 23.75))
    b.plot(ax=ax, facecolor="none", edgecolor="#222", lw=0.6, zorder=2)
    ax.scatter(inv.geometry.x, inv.geometry.y, s=1.2, c="#e0261b", lw=0, zorder=4, label=f"2023 inventory (n = {len(inv)})")
    ax.add_patch(Rectangle(DOMAIN[:2], DOMAIN[2] - DOMAIN[0], DOMAIN[3] - DOMAIN[1], fill=False, ec="k", lw=1.2, zorder=5))
    ax.set_xlim(91.6, 93.1); ax.set_ylim(21.4, 23.75); ax.tick_params(labelsize=6.5)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.legend(fontsize=6, loc="lower left", markerscale=4, framealpha=.93)
    ax.set_title("(c) 6 August 2023 inventory", loc="left", fontsize=9)
    save(fig, "fig_study_area")


# ---------------- figure 2: susceptibility ----------------
def fig_susceptibility(b):
    with rasterio.open(ROOT / "017__susceptibility_model" / "maps" / "susceptibility.tif") as s:
        a = s.read(1, out_shape=(s.height // 2, s.width // 2)).astype(float)
        bd = s.bounds
    a[a <= -9999] = np.nan
    tr = pd.read_csv(ROOT / "017__susceptibility_model" / "training_points.csv")
    pos = gpd.GeoSeries(gpd.points_from_xy(tr.x[tr.landslide == 1], tr.y[tr.landslide == 1]), crs=CRS_M)
    zone = gpd.GeoSeries([pos.buffer(2000).union_all()], crs=CRS_M)
    hist = pd.read_csv(ROOT / "017__susceptibility_model" / "hist_validation.csv")
    hx = gpd.GeoSeries(gpd.points_from_xy(hist.lon, hist.lat), crs=4326).to_crs(CRS_M)
    imp = pd.read_csv(ROOT / "017__susceptibility_model" / "shap_importance.csv")
    sr = pd.read_csv(ROOT / "017__susceptibility_model" / "success_rate.csv")
    cv = pd.read_csv(ROOT / "017__susceptibility_model" / "cv_metrics.csv")
    sm = pd.read_csv(ROOT / "017__susceptibility_model" / "summary.csv", index_col=0)["value"]

    fig = plt.figure(figsize=(7.4, 6.4))
    ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
    im = ax.imshow(a, cmap="magma_r", vmin=0, vmax=1, extent=[bd.left, bd.right, bd.bottom, bd.top])
    zone.boundary.plot(ax=ax, color="#00a0c0", lw=0.8)
    ax.scatter(pos.x, pos.y, s=0.3, c="#00d0f0", lw=0)
    ax.scatter(hx.x, hx.y, s=26, marker="^", facecolor="#1f3fff", edgecolor="white", lw=0.6, zorder=5)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    cb = fig.colorbar(im, ax=ax, shrink=0.35, location="left", pad=0.02)
    cb.set_label("susceptibility (XGBoost probability)", fontsize=7)
    ax.plot([], [], color="#00a0c0", label="training zone (2 km of 2023 landslides)")
    ax.scatter([], [], s=8, c="#00d0f0", label="2023 inventory")
    ax.scatter([], [], s=26, marker="^", facecolor="#1f3fff", edgecolor="white", lw=0.6, label="catalog events 2007-2018")
    ax.legend(fontsize=6, loc="lower left", frameon=True)
    x0 = bd.left + 3000
    ax.plot([x0, x0 + 20000], [bd.top - 4000] * 2, "k", lw=2)
    ax.text(x0 + 10000, bd.top - 3000, "20 km", ha="center", fontsize=7)
    ax.set_title("(a) 30 m susceptibility, Bandarban - Cox's Bazar", loc="left", fontsize=9)

    ax = fig.add_axes([0.6, 0.55, 0.38, 0.42])
    top = imp.head(12).iloc[::-1]
    gcol = {"terrain": "#7a5c3e", "soil-water": "#3a6ea5", "surface": "#4f9a4f"}
    ax.barh(top.feature, top.mean_abs_shap, color=[gcol[g] for g in top.group])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=g) for g, c in gcol.items()], fontsize=6.5,
              frameon=False, loc="lower right")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("(b) Drivers (SHAP)", loc="left", fontsize=9)

    ax = fig.add_axes([0.6, 0.06, 0.38, 0.36])
    ax.plot(100 * sr.area_fraction_top, 100 * sr.landslides_2023, color="crimson", label="2023 landslides")
    ax.plot([0, 100], [0, 100], "k--", lw=0.6)
    ax.set_xlabel("% of area, ranked by susceptibility"); ax.set_ylabel("% of 2023 landslides")
    s5 = cv[(cv.cv == "spatial_5km") & (cv.model == "static")].auc.iloc[0]
    s10 = cv[(cv.cv == "spatial_10km") & (cv.model == "static")].auc.iloc[0]
    ax.text(97, 12, f"spatial CV AUC: 5 km {s5:.3f}, 10 km {s10:.3f}\n"
                    f"2007-2018 catalog events (n={hist.pct_radius_mean.notna().sum()}):\n"
                    f"map percentile {sm.hist_mean_pct_radius:.3f}\n"
                    f"vs random {sm.hist_random_mean:.3f} (p = {sm.hist_p:.3f})", fontsize=6.3,
            ha="right", va="bottom", bbox=dict(facecolor="white", edgecolor="0.7", lw=0.5, pad=2.5), zorder=6)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.set_title("(c) Success rate", loc="left", fontsize=9)
    save(fig, "fig_susceptibility")


# ---------------- figure 3: case study ----------------
def fig_case_study():
    D = ROOT / "019__where_when_case_study"
    s23 = pd.read_csv(D / "t2_2023_series.csv", parse_dates=["date"]).set_index("date")
    t1 = pd.read_csv(D / "t1_event_day_percentiles.csv", parse_dates=["date"])
    ev = pd.read_csv(ROOT / "010__merge_uglc_and_export" / "events_combined.csv", parse_dates=["date"])
    ev17 = ev[ev.longitude.between(DOMAIN[0], DOMAIN[2]) & ev.latitude.between(DOMAIN[1], DOMAIN[3])
              & ev.date.isin(pd.to_datetime(["2017-06-12", "2017-06-13"]))]
    tr = pd.read_csv(ROOT / "017__susceptibility_model" / "training_points.csv")

    fig = plt.figure(figsize=(7.4, 7.6))
    ax = fig.add_axes([0.08, 0.72, 0.9, 0.24])
    s = s23.loc["2023-06-01":"2023-09-30"]
    ax.plot(s.index, s.haz_rain_api, color="#1f4e79", lw=1, label="rain + API")
    ax.plot(s.index, s.haz_rain, color="#c07a2c", lw=0.8, alpha=0.8, label="rain only")
    ax.axvspan(pd.Timestamp("2023-08-05"), pd.Timestamp("2023-08-09"), color="crimson", alpha=0.15)
    ax.text(pd.Timestamp("2023-08-09"), ax.get_ylim()[1] * 0.85, "6-8 Aug 2023: landslides\n(rank 1 of 184 days)",
            fontsize=7, color="crimson")
    ax.set_ylabel("domain-mean daily hazard")
    ax.set_xticks(pd.date_range("2023-06-01", "2023-10-01", freq="MS"))
    ax.set_xticklabels(["1 Jun", "1 Jul", "1 Aug", "1 Sep", "1 Oct"])
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("(a) WHEN, independent year 2023: daily hazard, Bandarban - Cox's Bazar", loc="left", fontsize=9)

    ax = fig.add_axes([0.08, 0.40, 0.36, 0.24])
    t1 = t1.sort_values("haz_rain_pct").reset_index(drop=True)
    for i, r in t1.iterrows():
        ax.plot([r.haz_rain_pct, r.haz_rain_api_pct], [i, i], color="grey", lw=0.6)
    ax.scatter(t1.haz_rain_pct, t1.index, s=10, color="#c07a2c", label="rain only", zorder=3)
    ax.scatter(t1.haz_rain_api_pct, t1.index, s=10, color="#1f4e79", label="rain + API", zorder=3)
    ax.axvline(0.95, color="k", ls=":", lw=0.6)
    ax.set_xlabel("event-day percentile among May-Oct days"); ax.set_yticks([])
    ax.set_ylabel(f"catalog event-days 2007-2018 (n={len(t1)})")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.set_title("(b) WHEN, hold-out locations", loc="left", fontsize=9)

    for k, (day, pts, label) in enumerate([("2017-06-13", "cat", "(c) 13 Jun 2017"), ("2023-08-07", "inv", "(d) 7 Aug 2023")]):
        ax = fig.add_axes([0.52 + 0.24 * k, 0.02, 0.23, 0.56])
        with rasterio.open(D / "maps" / f"where_when_{day}.tif") as src:
            a = src.read(1, out_shape=(src.height // 3, src.width // 3)).astype(float)
            bd = src.bounds
        a[a <= 0] = np.nan
        im = ax.imshow(a, cmap="inferno_r", norm=LogNorm(vmin=np.nanpercentile(a, 5), vmax=np.nanpercentile(a, 99.9)),
                       extent=[bd.left, bd.right, bd.bottom, bd.top])
        if pts == "cat":
            g = gpd.GeoSeries(gpd.points_from_xy(ev17.longitude, ev17.latitude), crs=4326).to_crs(CRS_M)
            ax.scatter(g.x, g.y, s=22, marker="^", facecolor="none", edgecolor="cyan", lw=1,
                       label=f"catalog events 12-13 Jun (n={len(g)})")
        else:
            p = tr[tr.landslide == 1]
            ax.scatter(p.x, p.y, s=0.3, c="cyan", lw=0, label="2023 inventory")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=5.8, loc="lower left", markerscale=1 if pts == "cat" else 8)
        ax.set_title(label + "\nhazard x susceptibility", loc="left", fontsize=8.5)
    cax = fig.add_axes([0.52, 0.635, 0.47, 0.011])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6)
    cb.set_label("relative where x when hazard (log scale)", fontsize=6.5, labelpad=1)
    cax.xaxis.set_label_position("top")
    save(fig, "fig_case_study")


if __name__ == "__main__":
    b = borders()
    fig_study_area(b)
    fig_susceptibility(b)
    fig_case_study()
