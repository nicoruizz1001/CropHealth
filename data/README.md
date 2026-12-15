# Phase 2 data and field inventory

## USDA sources

| Dataset | Release | Local subset |
| --- | --- | --- |
| USDA NASS Crop Sequence Boundaries (CSB), 2018–2025 | March 27, 2026 | `data/raw/usda/csb_2018_2025.geojson` |
| USDA NASS Cropland Data Layer (CDL), 2025, 10 m | February 27, 2026 | `data/raw/usda/cdl_2025_10m.tif` |

The boundary subset comes from layer 0 of the USDA 2018–2025 feature service. It contains whole features that intersect the Ames bounding box, with the source `csbid`, county attributes, and annual crop codes. The subset is in EPSG:4326. The analysis uses NAD83 / Conus Albers (EPSG:5070). [CSB release](https://www.nass.usda.gov/research-and-science/crop-sequence-boundaries) · [USDA feature service](https://pdi.scinet.usda.gov/hosting/rest/services/Hosted/Crop_Sequence_Boundaries_2025/FeatureServer/0)

The raster export locks to the service item named `2025_10m_cdls`. It requests a single band of crop codes in the item's native EPSG:5070 grid with 10 m pixels and nearest neighbor interpolation. The delivered GeoTIFF is 1,303 × 1,327 pixels, with type `uint8` and no explicit nodata tag. The algorithm excludes masked pixels and CDL codes 0 (background) and 81 (clouds or no data). Class 1 is corn and class 5 is soybeans. [CDL release downloads](https://www.nass.usda.gov/research-and-science/cropland/release) · [CDL metadata and class legend](https://www.nass.usda.gov/research-and-science/cropland/metadata/metadata-cdl25-fgdc-std-001-1998) · [USDA imagery service](https://pdi.scinet.usda.gov/image/rest/services/CDL_WM/ImageServer)

## Reproduce

From the repository root with the Phase 1 environment installed, run:

```powershell
.\.venv\Scripts\python.exe -m src.download_usda
.\.venv\Scripts\python.exe -m src.field_selection
```

Open `notebooks/01_field_selection.ipynb` with the project Python environment to inspect the inputs and inventory. The downloader uses public USDA services and queries only the area in `config/aoi.geojson`. Generated data in `data/raw` and `data/processed` are local and ignored by Git.

## Field selection

The initial 10 × 10 km box yielded 39 qualifying fields. The expanded box is 12.6 × 12.7 km (geodesic edge lengths on WGS84) around the same center and uses the same quality thresholds. Of the 720 source features, 597 fell completely inside the AOI after geometry repair, 259 remained after the area and duplicate filters, and 79 passed the raster and overlap checks.

- Use whole CSB polygons and retain fields at least 5 hectares in size. Inset each field by 10 m in EPSG:5070 and require at least 100 interior pixel centers at 10 m resolution.
- Divide corn pixels by valid CDL pixels for `corn_fraction`. Divide valid CDL pixels by all expected interior pixel centers for `cdl_coverage`. Require at least 90% corn and at least 95% coverage. These thresholds measure agreement with the CDL crop classification.
- Keep stable IDs derived from `csbid`. Start the spatial sample with seed 42, then choose the field farthest from those already selected using nearest centroid distance. The first five ranks are the geographically distributed pilot subset. The `cdl2018` through `cdl2025` columns carry the original annual CSB crop codes. The separate 2025 CDL pixel overlay determines inclusion in this inventory.

## Outputs and review

| File | Contents |
| --- | --- |
| `data/processed/fields.gpkg` | Original and inset polygons in the `original` and `interior` layers, both in EPSG:5070 |
| `data/processed/fields.parquet` | Field and source IDs, hectare area, crop code, pixel counts and fractions, WGS84 centroid, annual CSB crop codes, sample rank, and pilot flag |
| `data/processed/fields.geojson` | WGS84 original boundaries and inventory attributes for the dashboard |
| `results/field_selection_map.png` | Overview of the 79 fields against the 2025 CDL |
| `results/pilot_field_alignment.png` | Close inspection of all five pilot fields and their insets |

All 79 exported fields have valid geometries and distinct source IDs. There are no overlapping interiors. Recounting pixels on the full exported CDL grid reproduced all three pixel totals for every selected field. All five pilot panels were visually inspected. They contain 94.5–97.8% corn with full CDL coverage. Some small soybean and other class patches remain along the inset margins. The polygons and crop codes are USDA estimates, and this review measures alignment with the CDL rather than field conditions on the ground.

## Known limitations

- **Pilot 3 is small.** Field `CSB1825-191825001176973` covers 5.87 ha, just above the 5 ha minimum, and has 484 interior pixels. Only five fields in the inventory have fewer. A non-corn notch also sits on its western edge. Its field statistics will be noisier than those of the other pilots, so read its NDVI trajectory with that in mind. The pilot set stays unchanged so the seeded sample remains reproducible.
- **One interior is split.** The 10 m inset divides field `CSB1825-191825002944149` (sample rank 6) into a 47.6 ha main part and a separate 363 m² sliver of about 3–4 pixels where the boundary narrows. Both parts lie inside the original polygon and are counted as one field. The `interior` layer therefore stores every interior as a MultiPolygon.
- **Distances in EPSG:5070.** EPSG:5070 preserves area, so the hectare figures are reliable. It does not preserve distance, which is why the AOI's extent in this CRS (about 12.8 × 13.1 km) is larger than its true size on the ground.

# Phase 3 Sentinel-2 imagery

## Source and access

Sentinel-2 Level-2A surface reflectance (`sentinel-2-l2a`) from the Copernicus Data Space Ecosystem, through the Sentinel Hub Catalog and Process APIs. Authentication uses an OAuth client whose ID and secret live only in the local `.env`. [CDSE Sentinel Hub APIs](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub.html)

```powershell
.\.venv\Scripts\python.exe -m src.catalog            # season catalog -> data/interim/s2_catalog.parquet
.\.venv\Scripts\python.exe -m src.download_imagery   # pilot date; add --date YYYY-MM-DD (repeatable)
.\.venv\Scripts\python.exe -m src.imagery_qa         # checks + results/s2_<date>_qa.png
```

## Catalog and scene selection

A single tile, **T15TVG**, covers the whole AOI from two relative orbits (R069 and R112), imaged by Sentinel-2A, 2B and 2C. The April 1 – October 31, 2025 search returned 106 products, all processing baseline N0511.

- **Coarse cloud screen.** Products above 95% scene cloud cover are dropped (21). Scene cloud cover says little about individual fields, so the limit is deliberately permissive; per-field quality is decided from SCL in Phases 4–5.
- **One observation per date.** On 12 dates two satellites pass about 10 minutes apart on different orbits. The kept product has the largest AOI coverage, then the lowest scene cloud cover, then the earliest sensing time. The other product IDs are recorded as `alternative_product_ids` (9 rows are `same_date_duplicate` after the cloud screen).
- **Split granule.** On 2025-08-05 one R069 pass was delivered as two products, one covering 35% of the AOI. The partial product is excluded (`partial_aoi_coverage`).

Result: **75 dates** with one selected product each. Every row keeps its product ID, sensing time, platform, orbit, tile, scene cloud cover, AOI coverage and footprint.

## Grid and request design

- **Fixed grid.** EPSG:32615 (UTM 15N, the tile's native CRS), 10 m, bounds = AOI + 100 m margin snapped outward to 20 m multiples: origin (440540, 4657020), 1290 × 1298 pixels. Sentinel-2 10 m and 20 m pixel edges fall on these multiples, so nearest-neighbour sampling copies B02–B08 unchanged and each 20 m SCL pixel becomes an exact 2 × 2 block. Upsampling SCL adds no information. Field polygons will be reprojected to this grid in Phase 5.
- **Bands.** `reflectance.tif`: FLOAT32 B02, B03, B04, B08 in reflectance units (0–1), NaN where there is no data. `quality.tif`: UINT8 SCL and dataMask. Separate files keep SCL categorical.
- **Harmonization.** Baseline N0400+ products carry a +1000 DN offset. Requests set `harmonizeValues: true`. A test on the pilot scene showed raw DN of 1177 and harmonized DN of 177 for the same blue pixel, and the reflectance output (0.0177) is harmonized either way.
- **Exactly one acquisition.** The time window is the product's sensing time ± 3 minutes (same-day passes are 10 minutes apart). The evalscript also filters granules to the selected product ID, and the downloader rejects a response whose metadata names any other product.

## Manifest, caching and quota

`data/raw/sentinel2/manifest.json` records per date: product IDs and alternatives, sensing time, platform, orbit, tile, the grid, the full request (minus evalscript) and its SHA-256, processing units spent, granules actually used, service version, file paths with SHA-256 checksums, a value summary (valid fraction, reflectance range, SCL counts) and status/errors. A date is skipped when its previous request was identical, succeeded and both files still match their checksums. Requests retry 429/5xx and connection errors up to five times with exponential backoff (honouring `Retry-After`); a persistent 429 stops the run.

The pilot scene cost **21.3 processing units**, so all 75 dates cost about 1,600. Check the remaining quota in the Sentinel Hub dashboard before scaling up. [CDSE quotas](https://documentation.dataspace.copernicus.eu/Quotas.html) · [Rate limits and millisecond retry intervals](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/RateLimiting.html)

Once the pilot checks pass, run `python -m src.download_imagery --season` against the full season catalog. This makes one request per uncached selected date for the whole grid. Re-run the same command to resume. A persistent rate limit, a rate-limit wait longer than the request timeout or three failures stop the run. Any failed date produces a nonzero exit status.

## Pilot observation (Checkpoint 3)

**2025-07-14**, `S2C_MSIL2A_20250714T165921_N0511_R069_T15TVG_20250714T222410`, 0.13% scene cloud cover.

- Every pixel has data. SCL: vegetation 1,465,396; not vegetated 200,212; unclassified 7,008; water 1,008; dark area 796; no cloud, shadow or cirrus.
- `src/imagery_qa.py` re-opened both files and confirmed CRS, resolution, size, origin, band names and dtypes, product tags, dataMask ∈ {0, 1}, SCL ∈ 1–11 on valid pixels, finite reflectance on valid pixels and NaN elsewhere.
- **Band order and alignment.** The automatic check uses every SCL 4 (vegetation) pixel in the scene, where NIR exceeds red in any season: it requires median NDVI ≥ 0.3 and would fail with swapped red/NIR bands. On the pilot date that median is 0.850. Inside the 79 corn interiors, 222,571 clear vegetation pixels have median NDVI 0.908 and green exceeds red on 99.8% (median B02 0.027, B03 0.044, B04 0.023, B08 0.478), as expected for mid-July corn. These corn statistics depend on crop stage and are reported, not tested. Reflectance outside 0–1.2 fails the check only above a trace (0.01% of valid pixels); 2025-08-01 has 14 such pixels, which Phase 4 masks.
- `results/s2_20250714_qa.png` shows true colour, red, NIR and SCL with all fields and the pilots, plus a 10 m close-up of pilot 1 in which the CSB boundary follows the field edges and road and the 10 m inset stays inside uniform canopy.

# Phase 4 cloud masking and NDVI

```powershell
.\.venv\Scripts\python.exe -m src.download_imagery --date 2025-05-10 --date 2025-07-14 --date 2025-08-01 --date 2025-09-27
.\.venv\Scripts\python.exe -m src.process_ndvi      # analysis_dates in config -> data/interim/ndvi/
```

Then run `notebooks/02_ndvi_processing.ipynb` for the visual comparison and checks below.

After seasonal downloads, `python -m src.process_ndvi --season` processes all successful in-season manifest entries. The pilot notebook continues to use only the four configured analysis dates. A fully masked scene has a null median and still produces a mask and an NDVI raster. The summary is checkpointed after each date. Re-running verifies source and output checksums, inventory, grid and processing settings. The cache key also hashes the source of `cloud_masking.py`, `vegetation_indices.py` and `process_ndvi.py`, so any edit there reprocesses every date. `--force` recalculates regardless.

## Dates

| Date | Platform / orbit | Scene cloud | Role |
| --- | --- | --- | --- |
| 2025-05-10 | S2B R069 | 0.05% | Early: planting, mostly bare soil |
| 2025-07-14 | S2C R069 | 0.13% | Peak canopy (Phase 3 pilot) |
| 2025-08-01 | S2B R112 | 11.4% | Cloud mask test, near peak |
| 2025-09-27 | S2B R069 | 0.0% | Late: senescence / dry-down |

## Valid-pixel mask (`src/cloud_masking.py`)

Each pixel receives one reason code, saved as `MASK_<date>_<tile>_<orbit>.tif`. The first code that applies wins:

| Code | Reason | Rule |
| --- | --- | --- |
| 0 | valid | none of the below |
| 1 | no_data | dataMask = 0 |
| 2 | nonfinite_reflectance | red or NIR is NaN/inf |
| 3 | cloud_or_shadow | SCL 3 (shadow), 8, 9 (cloud medium/high), 10 (cirrus) |
| 4 | excluded_scl_class | any other SCL outside the allowlist {4 vegetation, 5 not vegetated} |
| 5 | reflectance_out_of_range | red or NIR outside 0–1.2: flagged, never clipped |
| 6 | near_cloud_buffer | otherwise valid, within 2 px of code 3 |
| 7 | ndvi_undefined | valid, but NDVI could not be computed (see below) |

- **SCL 5 is kept** so that bare soil at planting and senescent canopy at harvest are not discarded. On 2025-05-10 and 2025-09-27, most corn-interior pixels are SCL 5 (only about 6,000 are SCL 4). Masking class 5 would leave a vegetation-only sample with NDVI biased upward.
- **Dark pixels (SCL 2) are excluded.** They are often terrain or cloud shadow. Across the four dates no SCL 2 pixel falls inside any field interior, so this choice currently costs nothing; recheck it when the full season is processed.
- **Only the cloud/shadow mask is dilated.** Code 6 is evaluated last, so its count is exactly the valid pixels removed by the buffer, and the undilated mask (code 3) stays recoverable.

### Buffer sensitivity

Fraction of field-interior pixels that are valid, and fields with ≥ 80% valid pixels, by buffer size:

| Date | 0 px | 1 px | 2 px | 3 px |
| --- | --- | --- | --- | --- |
| 2025-05-10, 07-14, 09-27 | ≥ 99.98%, 79 fields | same | same | same |
| 2025-08-01 | 96.29%, 72 | 95.89%, 71 | 95.47%, 71 | 94.98%, 71 |

On 2025-08-01, NDVI of valid corn-interior pixels by distance to the nearest cloud or shadow pixel:

| Distance | Pixels | Median NDVI | 10th percentile |
| --- | --- | --- | --- |
| 1 px | 889 | 0.845 | 0.629 |
| 2 px | 932 | 0.852 | 0.671 |
| 3 px | 1,082 | 0.850 | 0.703 |
| 4 px | 1,121 | 0.855 | 0.727 |
| 5–6 px | 2,374 | 0.866 | 0.741 |
| 7–10 px | 4,939 | 0.878 | 0.794 |
| > 20 px | 189,326 | 0.885 | 0.859 |

Pixels next to clouds have a low tail that SCL misses, which would create false low-NDVI anomalies. A **2-pixel (20 m, one native SCL pixel) buffer** removes the worst of it for 0.8% of field pixels on a cloudy date. Contamination fades gradually to about 10 px, so a wider buffer remains an option if Phase 5–6 show cloud-edge artifacts.

## NDVI (`src/vegetation_indices.py`)

`NDVI = (B08 − B04) / (B08 + B04)`, computed in float64 on valid pixels and stored as float32 with NaN as nodata (`NDVI_<date>_<tile>_<orbit>.tif`). A pixel is left undefined and flagged, never clipped, when |B08 + B04| < 0.001 (10 reflectance quantization steps), when an input is not finite, or when |NDVI| > 1. Tests cover the plan's hand calculation (red 0.12, NIR 0.56 → 0.6470588), equal bands, masked pixels, zero and near-zero denominators, shape mismatches and non-finite inputs. No pixel on the four dates triggered an NDVI-level flag. The 14 bright pixels on 2025-08-01 were already caught by the mask (code 5).

Each NDVI and mask raster keeps the Phase 3 grid, CRS and transform and is tagged with the date, product ID, mask settings and the source files' SHA-256. `data/interim/ndvi/ndvi_summary.json` records reason counts for the scene and field interiors, NDVI flags, field NDVI percentiles, SCL counts in fields and the buffer sensitivity.

## Seasonal checks (step 4.7)

| Date | Fields ≥ 80% valid | Median of field medians | 10th–90th percentile |
| --- | --- | --- | --- |
| 2025-05-10 | 79 | 0.211 | 0.195–0.224 |
| 2025-07-14 | 79 | 0.908 | 0.893–0.919 |
| 2025-08-01 | 71 | 0.885 | 0.872–0.895 |
| 2025-09-27 | 79 | 0.231 | 0.192–0.260 |

- Every field peaks in July/August above both its May and September values: low at planting, near 0.9 at full canopy, back near bare soil during dry-down. September has the widest spread, consistent with fields maturing or being harvested at different times.
- **Mixed pixels and alignment.** On 2025-07-14 the 10 m boundary strip removed by the inset has median NDVI 0.881, against 0.907 in the interiors, which supports the inset. In the pilot close-ups the boundaries sit on the same field edges on every date.
- Pilot 1 is only 19% valid on 2025-08-01 and will be rejected as an unreliable field/date observation in Phase 5. Pilot 3's non-corn western notch is visible on the bare-soil dates (see Known limitations). Pilot 4 shows within-field patchiness in September.

Figures: `results/ndvi_overview_dates.png`, `results/ndvi_pilot1_dates.png`, `results/ndvi_pilots_dates.png`, `results/ndvi_field_trajectories.png`.

# Phase 5 field observations and time series

## Reproduce

From the repository root with the project environment active, first run field selection and the four Phase 4 pilot dates. Then run the following commands. The pilot tables are separate under `data/processed/pilot/`.

```powershell
python -m src.field_aggregation --pilot
# After reviewing the pilot, refresh the complete catalog and resume the season.
python -m src.catalog
python -m src.download_imagery --season
python -m src.process_ndvi --season
python -m src.field_aggregation
```

Run `notebooks/03_time_series_eda.ipynb` to reproduce the plots, daily coverage CSV and independent pilot check. The notebook runs offline using the local inventory, imagery, masks and Parquet tables. Large data files remain local and ignored by Git.

## How to read the tables

- **Field observations** in `data/processed/field_observations.parquet` have one row per field and selected UTC acquisition date. The season run checks the selected product IDs against successful downloads. Each row carries the source product list, crop class, original area in hectares and corn fraction. Join geometry separately by `field_id`.
- **Pixel counts** use the inset polygons reprojected from EPSG:5070 to the common EPSG:32615 grid. Rasterio includes pixel centers. The denominator includes all interior centers, even under cloud or absent imagery. The code rejects clipped fields, overlapping pixel sets and misaligned rasters. Interior counts can differ from the original CDL counts because the grids differ.
- **Quality** requires both `minimum_valid_pixel_coverage` (0.80) and `minimum_valid_pixels` (100). The valid pixels have finite NDVI and mask code 0. Failed rows retain `low_coverage`, `too_few_pixels` or both, separated by a vertical bar. The mean, median, population standard deviation and linear 10th and 90th percentiles describe available pixels, even in rejected rows. They are null when none are available.
- **Temporal dips** (`temporal_dip`) mark passing observations whose median is more than `temporal_dip_drop` (0.10) below both nearest passing observations of the same field, each within `temporal_dip_window_days` (10). Crop growth and senescence cannot fall and recover that fast, so these are treated as clouds or haze missed by SCL. Flagged rows keep `quality_pass` and all statistics; only the composites exclude them. First and last passing dates, and dips spanning two consecutive dates, are not detected.
- **Ten-day composites** in `data/processed/field_timeseries.parquet` span April 1–October 31 inclusive. The 22nd interval is October 28–31. Each field's composite is the median of passing acquisition medians, excluding temporal dips (below). `observations` counts all dates, `valid_observations` counts those used and `flagged_observations` counts excluded dips. Mean and maximum valid fractions include rejected dates so cloud losses remain visible. No acquisitions gives null coverage. No passing dates gives null NDVI. No gaps are filled.

**Pilot verification.** Shapely point-in-polygon tests independently reproduced pixel counts and all five statistics across 20 field/dates. Nineteen passed. On August 1 only 278 of 1,481 centers in pilot 1 were usable (18.8%). Its median remained in the diagnostics and was excluded from the composite.

## 2025 results

All 75 selected dates downloaded and processed successfully. The manifest records 1,596.85 Process API units, including the four pilot scenes. Across the season only 16 field pixel observations were classified as SCL 2 and excluded.

| Measure | Result |
| --- | --- |
| Passing field observations | 2,847 of 5,925 (48.1%) |
| Rejected observations | 971 for coverage alone, 2,107 for both thresholds |
| Usable dates per field | 27–48, median 36 |
| Dates with all / no fields passing | 17 / 16 |
| Measured field periods | 1,516 of 1,738 (87.2%) |
| Measured periods per field | 16–21, median 19 |

Regional median NDVI rose from 0.195 in the first interval to a peak of 0.909 over June 30–July 9. It fell to 0.208 over October 18–27. No field passed in the four-day final interval. The 222 missing field periods include all 79 fields in that interval. Cloud losses vary by date, so regional medians sometimes represent different subsets of fields.

**Imagery review.** Both extreme changes over five days or less involved July 17. Sample rank 46 dropped from 0.907 on July 14 to 0.500 on July 17. Bright clouds visibly overlap its low-NDVI area even though the mask reports 100% valid coverage. Rank 56 rose from 0.584 on July 17 (80.2% valid) to 0.877 two days later. Cloud streaks extend beyond the masked pixels. Both are flagged as temporal dips. Across the season 15 passing field/dates are flagged: 7 on July 17, 3 each on June 27 and July 19, and one each on July 9 and July 29. Excluding them changes 15 field periods (by up to 0.20) and two regional-median periods, and empties none. Undetected artifacts can remain, so a passing mask still cannot confirm an unobstructed view or diagnose crop health.

See the [daily coverage table](../results/season_coverage.csv), [trajectories and distributions](../results/season_ndvi.png), [coverage and peak timing](../results/season_coverage.png) and [imagery review](../results/season_jump_review.png). Contains modified Copernicus Sentinel data (2025) and USDA NASS field and crop estimates.

# Phase 6 peer comparisons and alerts

Five fields had unusually low NDVI relative to other corn fields in both June 10–19 and June 20–29. All five were greening up. The [field trajectories](../results/anomaly_trajectories.png) show why later development is a plausible explanation.

## Reproduce offline

Run these commands from the repository root after Phase 5 with the project environment active.

```powershell
python -m src.anomaly_detection
python -m src.anomaly_report
```

The first command uses the field inventory and ten-day time series. It writes all 1,738 field periods to `data/processed/field_alerts.parquet` and one row per episode to [ranked_alerts.csv](../results/ranked_alerts.csv). The second uses the local field interiors, observations, manifest, source imagery, NDVI rasters and masks to reproduce the figures. Field numbers in figures refer to `sample_rank`. Use `field_id` to join tables.

The alert Parquet metadata stores a SHA-256 hash covering the anomaly rules, thresholds, crop, season, field inventory (`fields.parquet` and `fields.gpkg`), observations and ten-day time series. The report checks this hash before rendering and rejects older files without it. After changing upstream thresholds, regenerate the affected inputs first. Then rerun both commands above. The check compares the current files with those present at detection time and does not verify individual source rasters.

The figures show up to five persistent fields, the highest-ranked watch from a field with no persistent episode, and up to three randomly sampled fields with normal scores throughout the active season. The report renders in a temporary directory before replacing figures. A successful run removes obsolete `alert_review_YYYYMMDD.png` files, including all dated reviews when there are no episodes.

## How to interpret a row

Each field has one vote. For each period, exclude the target and take all other measured corn fields in the compact Ames study area. The table retains the Phase 5 measurements and coverage columns. The additional columns use the `anomaly_detection` settings in [project.yaml](../config/project.yaml).

- `peer_count` counts measured peers. At least 15 are required to report `peer_median` and `mad`, the median absolute deviation of peers from their median. A missing target can still have a baseline.
- `anomaly` is observed `ndvi_median` minus `peer_median`, in NDVI units. `robust_z` is 0.67449 × anomaly / MAD. A provisional MAD floor of 0.001 avoids dividing by tiny spreads. At or below the floor, the raw difference remains available and the score is null. The smallest measured MAD this season exceeded 0.006.
- `quality_status` records missing observation, insufficient peers, unstable MAD or ok. Unscorable rows have `alert_status` of insufficient data. A scored period outside the active window is marked outside window.
- `season_stage` uses the midpoint of the inclusive period. Midpoints in June through August qualify, so May 31–June 9 is active and August 29–September 7 is late. `below_thresholds` records whether both provisional limits hold in any stage (anomaly ≤ −0.15 and robust Z ≤ −2).
- During active growth a qualifying period starts a watch. The second consecutive qualifying period starts a persistent negative anomaly. `persistence` counts periods so far, including the first watch. A normal, unavailable, omitted or out-of-window period breaks the streak. Phase 5 uses later observations to screen temporal dips, so this analysis is retrospective.

The ranking groups each streak into one episode, including its initial watch. Persistent episodes come first. Within each class, larger `cumulative_deficit` (sum of peer minus field NDVI across the streak) ranks higher, then longer duration, field ID and start date. `worst_anomaly` gives the most negative single difference. These measures prioritize inspection and cannot identify a cause or estimate disease probability.

## 2025 results and visual review

| Period group | Scored | Unavailable | Met both thresholds |
| --- | ---: | ---: | ---: |
| Early | 436 | 38 | 0 |
| Active | 688 | 23 | 24 |
| Late | 392 | 161 | 0 |

The [nine active period maps](../results/anomaly_map.png) show the 23 missing observations in gray on July 20–29. Twelve fields entered watch on June 10–19, each based on June 19 alone. Five persisted for the next period using two or three observations each. Seven more watches started August 19–28, the last active period. That gives 19 episodes, including 14 single-period watches. The early minimum difference was −0.070. Late differences reached −0.274, but none also met the robust Z limit.

**[June imagery and masks](../results/alert_review_20250610.png).** The five persistent fields in rank order were 4, 6, 52, 67 and 41. All had 100% valid interiors June 19 and 22. On those dates the low values extend across the fields. Field 4 rose from 0.350 to 0.497 across the two composites against peer medians of 0.828 and 0.885. Its cloudy June 27 observation had only 24% coverage and was excluded. By July 10–19 all five measured 0.871–0.903. Later planting or emergence could explain this pattern.

Fields 6, 52 and 67 cluster in the east. Shared local conditions or management could influence all three. The irregular edges of 6 and 67 and the narrow extension of 41 leave some uncertainty about mixed pixels. Cloud edges near 6 and 67 on June 27 could affect even retained observations. The clear earlier views argue against cloud alone explaining the full pattern. A decline shared across the whole area could escape the peer comparison.

For comparison, the report randomly sampled three fields scored normal in every active period, using seed 42. Fields 73, 46 and 47 had June 19 medians of 0.829, 0.744 and 0.848. All showed greener interiors than the five persistent fields. Field 47 lost both June 26 and 27 to poor coverage. A small bright patch in 46 on June 26 coincides with lower local NDVI despite a passing mask. Normal scores do not guarantee clear imagery or healthy crops.

**[August watch](../results/alert_review_20250819.png).** Field 8 fell from 0.850 to 0.406. All three retained acquisitions show broad browning with greener strips inside the boundary and 100% valid coverage. Early maturity or harvest timing could contribute. The next two periods lack measurements, so persistence remains unknown. No independent crop health labels were available for this review.

Contains modified Copernicus Sentinel data (2025) and USDA NASS field and crop estimates.
