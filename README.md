# Rainfall, antecedent wetness and landslides: Chittagong, Bangladesh and Northeast India

Python code and processed data for the paper "Seasonal Soil–Water Interactions in Rainfall-Triggered
Landslides" (Arnob Bormudoi and Masahiko Nagai, submitted to *Water*, under review).

The code has two parts:

1. **When:** partial information decomposition (PID) and XGBoost tests of trigger rainfall and antecedent
   wetness on landslide days in Bangladesh and Northeast India, 2007-2018.
2. **Where:** a 30 m susceptibility map for the Chittagong Hill Tracts, combined with the daily hazard for
   two landslide disasters (June 2017 and August 2023).

## Setup

```
pip install -r requirements.txt
```

Python 3.11 was used. Run every script from this folder. Set `LS_PANEL=combined` for the analysis scripts
(006, 007, 011-015, 023-030), because the paper uses the combined landslide catalog.

- Bash: `export LS_PANEL=combined`
- PowerShell: `$env:LS_PANEL = "combined"`

The scripts that use Google Earth Engine (002, 003, 010, 016, 018 and the first run of 020) need your own
Earth Engine project. Replace `your-earth-engine-project` in 002, 003, 016 and 020.

## Start here

The daily rainfall and soil moisture series are included, so the analysis can start from script 004 without
Earth Engine. This first step makes the daily table (about 460 MB) that most scripts read:

```
LS_PANEL=combined python 004__build_event_panel.py
```

## Scripts

| Script | Purpose |
|---|---|
| 001 | Counts records in the NASA Global Landslide Catalog (GLC) |
| 002, 003 | Select GLC records, export daily rainfall and soil moisture, download the files |
| 004 | Builds the daily table with API and other wetness measures |
| 005 | Quick table of landslide rate by rainfall and wetness |
| 006 | PID (also imported by later scripts) |
| 007 | Control for the shorter SMAP period |
| 008-010 | Select new records of the Unified Global Landslide Catalogue (UGLC), merge them with the GLC, export their daily series |
| 011 | Test of the change from June-July to August-September |
| 012 | Figure 3 |
| 013 | XGBoost information gain and SHAP interactions |
| 014_rev_01 | Figure 5 |
| 015 | Robustness to catalog, location accuracy and region |
| 016, 017 | Susceptibility predictors and model |
| 018, 019 | Daily series for the hill tracts, daily hazard and case studies |
| 020 | Figures 6 and 7 |
| 020_rev_01 | Figure 1 |
| 022 | Check of slope aspect |
| 023_rev_01 | PID components by month and half-season |
| 024_rev_01 | Figure 2 |
| 025_rev_01 | Satellite rainfall against rain gauges |
| 026_rev_01 | XGBoost gain with mixed rainfall products |
| 027_rev_01 | Test for records that may describe the same landslide twice |
| 028_rev_01 | Figure 4 |
| 029_rev_01, 030_rev_01 | Independent checks of the equations and of the PID function |

Scripts with the suffix `_rev_01` were added or changed during the revision of the paper and write to
`results/`. The other scripts write to a folder with their own name. The two versions of 006 do the same
calculation and differ only in the output folder.

## Files that are not included

| File | How to get it |
|---|---|
| `004__build_event_panel/panel_combined.csv.gz` | Run 004 with `LS_PANEL=combined` |
| `013__xgb_shap_interactions/combined/oof_predictions.csv.gz` | Run 013 with `LS_PANEL=combined` |
| `016__gee_susceptibility_predictors/gee/cht_stack.tif` | Export with 016 (needs the August 2023 inventory) |
| `data/raw/` | Original landslide catalogs, see the links below |

## Data sources

- NASA Global Landslide Catalog: https://catalog.data.gov/dataset/global-landslide-catalog-export
  (save as `data/raw/NASA_GLC_export.csv`)
- Unified Global Landslide Catalogue: https://doi.org/10.5281/zenodo.18643456 (`UGLC_point.csv`, read by 008)
- August 2023 landslide inventory: https://doi.org/10.6084/m9.figshare.26972467 (read by 016)
- Rain gauges, NOAA Global Surface Summary of the Day:
  https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/
- Rainfall (IMERG, CHIRPS), soil moisture (ERA5-Land, SMAP Level 4), terrain, soil and land cover: Google Earth Engine

## License

Scripts: MIT (`LICENSE`). Data and result files: CC BY-NC 4.0 (`LICENSE-DATA.md`).
