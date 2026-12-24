> **Versions.** Sections for Phases 1–8.5 describe the original v1 run, frozen at Git tag `benchmark-v1` with its outputs directly under `results/`. The current code applies the v2 corrections in [Phase 8.6–8.7](#phase-8687-corrections-uncertainty-and-decision) and writes only to `results/v2/`. To replay v1, check out the tag and copy the local snapshot in `data/processed/benchmark_v1/` back into `data/processed/`.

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

The alert Parquet metadata stores a SHA-256 hash covering the detection code, anomaly rules, thresholds, crop, season, field inventory (`fields.parquet` and `fields.gpkg`), observations and ten-day time series. The report checks this hash before rendering and rejects older files without it. After changing upstream thresholds, regenerate the affected inputs first. Then rerun both commands above. The report checks the NDVI processing key for every acquisition in the observations table. For each displayed date it verifies the reflectance, NDVI and mask checksums. It also compares the displayed field statistics with the verified pixels before rendering.

The figures show up to five persistent fields, the highest-ranked watch from a field with no persistent episode, and up to three randomly sampled fields with normal scores throughout the active season. The report renders in a temporary directory before replacing figures. A successful run removes obsolete `alert_review_YYYYMMDD_YYYYMMDD.png` files (start and end dates) and legacy single-date reviews, including all dated reviews when there are no episodes.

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

**[June imagery and masks](../results/alert_review_20250610_20250629.png).** The five persistent fields in rank order were 4, 6, 52, 67 and 41. All had 100% valid interiors June 19 and 22. On those dates the low values extend across the fields. Field 4 rose from 0.350 to 0.497 across the two composites against peer medians of 0.828 and 0.885. Its cloudy June 27 observation had only 24% coverage and was excluded. By July 10–19 all five measured 0.871–0.903. Later planting or emergence could explain this pattern.

Fields 6, 52 and 67 cluster in the east. Shared local conditions or management could influence all three. The irregular edges of 6 and 67 and the narrow extension of 41 leave some uncertainty about mixed pixels. Cloud edges near 6 and 67 on June 27 could affect even retained observations. The clear earlier views argue against cloud alone explaining the full pattern. A decline shared across the whole area could escape the peer comparison.

For comparison, the report randomly sampled three fields scored normal in every active period, using seed 42. Fields 73, 46 and 47 had June 19 medians of 0.829, 0.744 and 0.848. All showed greener interiors than the five persistent fields. Field 47 lost both June 26 and 27 to poor coverage. A small bright patch in 46 on June 26 coincides with lower local NDVI despite a passing mask. Normal scores do not guarantee clear imagery or healthy crops.

**[August watch](../results/alert_review_20250819_20250828.png).** Field 8 fell from 0.850 to 0.406. All three retained acquisitions show broad browning with greener strips inside the boundary and 100% valid coverage. Early maturity or harvest timing could contribute. The next two periods lack measurements, so persistence remains unknown. No independent crop health labels were available for this review.

Contains modified Copernicus Sentinel data (2025) and USDA NASS field and crop estimates.

# Phase 7.1–7.3 benchmark protocol and period-end data

Run `python -m src.benchmark` offline after Phase 5. It reads the 2025 inventory and field observations, writes separate Parquet files under `data/processed/benchmark/` and records the [split plan](../results/benchmark_splits.json) and [candidate counts](../results/benchmark_counts.csv). The JSON includes exact field IDs and dates, seed, thresholds and SHA-256 hashes of the inputs. Keep this split fixed across methods and preserve the plan with any later evaluation.

## Comparison defined before training

Test whether Isolation Forest finds more injected NDVI declines than the Phase 6 rule at a comparable review workload. Use the same eligible rows, same-period development peers excluding the target, minimum peer count, MAD safeguards and persistence rule for both methods. Recompute the statistical baseline on the period-end data in step 7.4. The retrospective Phase 6 alert file uses different inputs.

1. Fit preprocessing and the model only on training rows. Use validation alone to choose the model and cutoff. Compare the share of unmodified validation rows flagged for review by either a watch or a persistent alert. Choose the ML cutoff closest to the statistical rule's workload, favoring fewer alerts on ties. If the rule produces zero validation alerts, report that calibration is limited and show the workload alongside detection results. Freeze settings before either test. Never use reserved fields as reference peers or for tuning.
2. In step 7.5, pair each original eligible trajectory with a copy where one target drops by 0.05, 0.10 or 0.20 NDVI for one, two or three consecutive measured periods. Use separate copies for each start and magnitude. Recompute downstream features. Never bridge gaps, cross split boundaries or fit on injections. Keep training data, real alerts and dashboard data separate. Use only common eligible windows and report exclusions by reason.
3. Count each event once per method and endpoint. Measure first warning (any qualifying negative period) and persistence (two consecutive qualifying periods starting within the event) separately. A one-period event cannot establish persistence. Score detections through the last injected period. Divide detected events by evaluable events for each magnitude and duration. Record delay from onset in ten-day steps, with zero for an immediate warning. Report misses separately.
4. Report the same endpoints on paired originals, how many paired originals already triggered, and newly detected events among previously unflagged pairs. Count each unmodified field period once for workload. Report the two holdouts separately. Overlapping windows share data. Synthetic detection rates and unmodified alert rates cannot establish actual disease detection accuracy.

## Splits and measured windows

Sample 16 of 79 sorted field IDs without replacement using NumPy's default generator and seed 42. Reserve these fields across all dates. Assign the other 63 fields by the Phase 6 midpoint calendar. The `split` column identifies the role of each row. `context` rows outside active growth may supply earlier history only. The `reserved_field` flag applies even to context rows.

| Split | 2025 dates inclusive | Fields | Measured / total | Two-period windows | Three-period windows |
| --- | --- | ---: | ---: | ---: | ---: |
| train | May 31–July 19 | 63 | 315 / 315 | 252 | 189 |
| validation | July 20–August 8 | 63 | 108 / 126 | 45 | 0 |
| time_test | August 9–28 | 63 | 126 / 126 | 63 | 0 |
| field_test | May 31–August 28 | 16 | 139 / 144 | 118 | 97 |

These counts require measured composites after quality filtering. Peer and feature checks in later steps may reduce them. Training counts describe data availability only. The August holdout checks later dates. The reserved fields test transfer across fields during the same season, including dates seen in training. Only the field holdout can evaluate three-period declines. Neither holdout establishes performance in a new year.

## What was available at each cutoff

The benchmark rebuilds `field_observations.parquet` from acquisition statistics and discards the retrospective dip flags. At each inclusive period end, it checks for passing neighbours using dates through that day, including up to ten days of prior history. It records new dip flags only for the closing period. The separate `field_timeseries.parquet` uses those flags and retains gaps. A recovery in the next period cannot revise an earlier median.

Only two of 15 retrospective dips had a confirming recovery by their cutoff. Both occurred July 17 and recovered July 19. Retaining the other 13 observations changes 11 training composites, one validation composite and one reserved-field composite. This leaves more potential cloud artifacts in the experiment. Acquisition date stands in for imagery availability, and the USDA field inventory remains retrospective.

The cutoff regression test changes later imagery-derived observations and compares earlier composites, lagged changes, robust Z-scores and a fixed linear test score. Repeat this check with the actual fitted model once it exists in step 7.7.

## Phase 7.4 statistical baseline

Run `python -m src.benchmark` then `python -m src.benchmark_baseline` with the Phase 6 alerts available for comparison. The second command verifies the saved composite hash, split labels, source inputs, quality settings and baseline rules. It writes `data/processed/benchmark/field_alerts.parquet` separately from the retrospective alerts. Use its peer statistics for the later model comparison.

Each target uses measured development fields in its own period. Excluding the target leaves at most 62 peers for a development field and 63 for a reserved field. Reserved fields never contribute to the reference distribution. The Phase 6 minimum of 15 peers, MAD floor of 0.001 and both negative thresholds apply. Persistence resets across missing or unscorable periods and between development splits. Reserved fields have one continuous active-season test window.

The [split summary](../results/benchmark_baseline.csv) counts field periods. Of 711 active rows, 688 scored and 23 lacked a measurement. The smallest active peer pool contained 44 fields. None of the 108 scored validation rows triggered a watch or persistent alert. Matching that zero workload alone cannot distinguish useful model cutoffs. Report this limitation alongside synthetic detection and workload in step 7.8.

The [episode comparison](../results/benchmark_episodes.csv) matches by field and exact start and end dates. All five June 10–29 persistent episodes kept their rank order (4, 6, 52, 67, 41). Fields 6 and 41 belong to the reserved group. The remaining three belong to training. All 14 original single-period watches remained, and two more appeared.

- Field 29, June 10–19. The peer median rose from 0.827780 to 0.833449. The field median stayed at 0.682868. Its anomaly crossed the −0.15 threshold from −0.144912 to −0.150581.
- Field 51, July 10–19. The July 17 dip could only be confirmed after the cutoff. Retaining that observation lowered the composite from 0.901229 to 0.700859, producing an anomaly of −0.201050. Residual cloud is a possible explanation.

The 21 watch rows include the first period of each of the five persistent episodes. This leaves 16 single-period episodes. The agreement on the five persistent cases measures sensitivity to these processing choices and does not establish crop health.

## Phase 7.5 paired synthetic declines

Run `python -m src.benchmark` and `python -m src.benchmark_baseline` first, then `python -m src.benchmark_injection`. It uses the same checks of the saved plan, composites and inputs as step 7.4 and runs offline in about two minutes.

**Windows.** Each candidate window covers one to three consecutive active periods of one target field inside one holdout: validation, `time_test` or the reserved-field `field_test`. Training periods and context rows are never targets. A window needs a measured composite and a scorable baseline (at least 15 peers and MAD above the floor) in every period, so it never bridges a gap. The [window table](../results/benchmark_injection_windows.csv) lists candidates and exclusions by reason. Of 762 candidates, 66 lacked a measurement and none failed the peer or MAD checks, leaving 696. These match the step 7.2 counts. Only the reserved fields span three periods (97 windows).

**Copies.** Each of the 2,088 events (696 windows × 0.05, 0.10 and 0.20) lowers one target's composite NDVI by the magnitude in each window period. A uniform drop moves the composite median by exactly that amount. The whole copy is then rescored with the development reference fields. The unmodified series, scored once, is the paired original. Each copy is rebuilt from `data/processed/benchmark/injection_events.parquet`. The target's original and injected rows are saved in `injection_scores.parquet`. Neither file feeds training, the real alerts or the dashboard. A reserved target never affects another field's score. A development target can shift its peers' medians only within its own window. Step 7.8 uses these target scores and the paired features to build separate comparison tables for both methods. Only windows both methods can score will be compared.

**Endpoints.** Each event is scored through its last injected period. A first warning is any watch or persistent period. Persistence needs two consecutive qualifying periods inside the event, so one-period events show NaN. Delays count ten-day steps from onset. The [summary](../results/benchmark_injection_summary.csv) reports detections, misses and delays, with the same endpoints on paired originals and new detections among originals that had not flagged. The [workload table](../results/benchmark_injection_workload.csv) counts each unmodified holdout field period once. The rule flagged 0 of 108 scorable validation rows, 5 of 126 `time_test` rows and 7 of 139 reserved-field rows.

| Holdout | Decline | First warning, 1 period | New warnings among unflagged originals | Persistent, 2 periods | Persistent, 3 periods |
| --- | ---: | ---: | ---: | ---: | ---: |
| validation | 0.20 | 108 / 108 | 108 / 108 | 45 / 45 | — |
| time_test | 0.20 | 93 / 126 | 88 / 121 | 30 / 63 | — |
| field_test | 0.20 | 116 / 139 | 109 / 132 | 95 / 118 | 97 / 97 |
| validation | 0.10 | 3 / 108 | 3 / 108 | 0 / 45 | — |
| time_test | 0.10 | 14 / 126 | 9 / 121 | 0 / 63 | — |
| field_test | 0.10 | 11 / 139 | 4 / 132 | 4 / 118 | 5 / 97 |
| all | 0.05 | 13 / 373 | 1 / 361 | 2 / 226 | 4 / 97 |

The rule requires an anomaly of −0.15 or less, so a 0.05 or 0.10 decline alerts only when the field already trailed its peers. Most of those warnings come from originals that had already flagged. A single 0.05 decline flagged one field that had not. Detection of 0.20 declines depends on the season stage, not the holdout. Every 0.20 one-period decline was flagged from June 10 to August 18. The misses all fell in May 31–June 9 (2 of 16 reserved targets flagged) and August 19–28 (37 of 79 flagged across both holdouts). In those periods the median peer MAD was 0.10 and 0.07, compared with 0.007–0.043 elsewhere. Green-up and early senescence spread the peers enough that a 0.20 drop fails the robust Z limit. Persistence then needs a second qualifying period, so its delay is at least one step. The `time_test` holdout ends in that August period, which lowers its persistence rate.

These are synthetic benchmark results on one season. Overlapping windows and the three magnitudes reuse the same fields and periods, so events are not independent. A uniform composite shift leaves within-field spread unchanged, unlike patchy real stress. Paired originals are not guaranteed healthy, and detection of injected declines cannot establish disease detection accuracy.

## Phase 7.6 features and seasonality

Run `python -m src.features` after step 7.5. It verifies the benchmark inputs and injection metadata, rebuilds the period-end dip flags from the acquisition data and writes two tables in `data/processed/benchmark/`. Use `features.parquet` for original rows, filtering to `eligible` and `split == "train"` before fitting. Keep `injection_features.parquet` for paired evaluation only. It contains the original and injected target rows for all 2,088 events (6,696 rows including multi-period events).

Use `model_inputs(rows, variant)` to select the predictors in the [feature schema](../results/feature_schema.json). The relative set has four columns.

| Predictor | Definition |
| --- | --- |
| `anomaly` | Field NDVI minus the same-period development peer median, excluding the target |
| `anomaly_change` | Current anomaly minus the anomaly exactly ten days earlier |
| `trailing_anomaly_std` | Population standard deviation of the current anomaly and the two preceding ten-day anomalies |
| `within_field_spread` | Median of the acquisition-level NDVI P90 minus P10 across passing dates retained at period close |

The augmented set adds `ndvi_median` and `season_day` (days from April 1 to the period start). Identifiers, split labels, event details, peer counts and coverage stay outside both predictor sets. Coverage includes rejected acquisitions so cloud loss remains visible.

Earlier context and earlier splits can supply history for the same field. Missing calendar periods stay missing. Earlier rows never use later measurements. Each injection changes the target anomaly by the specified decline because the target is excluded from its own reference group. Only history inside that same event changes. A uniform shift preserves the within-field spread.

**[Coverage](../results/feature_coverage.csv).** Eligibility requires an active period, a scorable baseline, measured NDVI and a finite spread. The two history features remain optional and unimputed. Of 688 eligible original rows, 577 have complete history. Training has 264 complete rows out of 315, validation 90 of 108, the time holdout 108 of 126 and the reserved fields 115 of 139. Any later imputer must learn from training rows only.

**[Seasonality check](../results/feature_seasonality.csv).** On identical complete training and validation rows, standardize each predictor using its training mean and population standard deviation. Use the mean squared standardized distance from the training center as a diagnostic score. The share columns give each added predictor's fraction of total squared distance within a period. The two test sets play no role.

For July 20–29 and July 30–August 8, the calendar term alone accounted for 64.8% and 81.8% of the augmented distance. Raw NDVI contributed 5.4% and 2.2%. Mean relative distance fell from 0.469 to 0.375 while mean augmented distance rose from 1.051 to 1.563. Squared distance grows as dates move farther beyond the training range. The fitted trees behave differently once the date passes their last split, as the validation check below shows.

## Phase 7.7 Isolation Forest training

After step 7.5, run these commands from the repository root in the project environment.

```powershell
python -m pip install -r requirements.txt
python -m src.features
python -m src.train_isolation_forest
```

The training command checks the feature schema, file checksum and saved split assignments. Both pipelines use the same 315 original training rows from 63 development fields over May 31–July 19. They exclude inactive or unscorable rows and require finite NDVI, peer anomaly, within-field spread and season day. For the 23 missing anomaly changes and 51 missing trailing standard deviations, the pipelines learned training medians of −0.001776 and 0.026935 respectively. This retained all 51 rows with incomplete history. Synthetic copies never enter the training command.

Each pipeline contains its own median imputer and a 200-tree Isolation Forest with seed 42 and 256 samples per tree. The local file `data/processed/benchmark/isolation_forest.joblib` contains both pipelines keyed by `relative` and `augmented`. The [model configuration](../results/isolation_forest.json) records the column order, missingness policy, learned values, package versions and checksums. The training command reloads the saved pipelines and checks exact agreement on eligible validation rows.

The [validation comparison](../results/isolation_forest_validation.csv) uses the negative of scikit-learn's `score_samples`, so larger values indicate more unusual observations in either direction. Across the same 108 eligible validation rows the relative median was 0.3904 and the augmented median was 0.4374. The score distributions alone cannot establish detection quality. Step 7.8 chooses the model and cutoff using validation data before scoring either test set. The statistical baseline produced no validation alerts, limiting calibration by workload alone.

**Calendar sensitivity.** Training spans season days 60–100. With all other validation predictors held fixed, replacing days 110 and 120 with 100, 110 or 999 gave identical augmented scores for every row. Setting the day to 80 instead reduced the median from 0.4374 to 0.4108. The trees route later dates through the same calendar branches as day 100 (July 10). The augmented training median for that period was already 0.4303. The August holdout can test transfer to later observations, but the calendar feature cannot distinguish growth stages beyond the training range. Raw NDVI and the other predictors can still change the scores.

**[Missing history](../results/isolation_forest_history.csv).** All 18 validation rows with incomplete history fall in July 30–August 8. Their median relative score was 0.3664 versus 0.3915 for the 45 complete rows in that same period (0.3934 for all 90 complete validation rows). This association alone cannot establish whether imputation hides declines. Retain the trained medians and report detection separately by history completeness at event onset, using the paired original's history before imputation. This avoids making the presence of a gap itself an anomaly predictor.

**Scoring contract.** After `load_benchmark`, use `load_models(project, plan)` to verify current feature and model checksums, schema, settings and training code before loading the local pipelines. Filter with `valid_inputs` and retain excluded rows as unavailable. `anomaly_scores` rejects a whole batch containing an ineligible row or a non-finite required value. Missing optional history remains valid. The highest relative validation score accompanied a +0.114 recovery in peer difference. Another high score accompanied a within-field spread of 0.242. Step 7.8 separates negative anomalies from recoveries, unusual high values and spread alone before assigning alerts.

## Phase 7.8 validation and frozen holdout scores

Run these commands in order after training. If the saved selection and its inputs are current, the second command alone reproduces the holdout tables.

```powershell
python -m src.score_isolation_forest calibrate
python -m src.score_isolation_forest score
```

**Direction.** The forest score measures unusualness in either direction. The configured rules label a field at least 0.05 NDVI above its peers as high. Otherwise a rise of at least 0.05 in peer difference takes priority as a recovery. A remaining field at least 0.05 below its peers is negative. The 0.05 margin matches the smallest planned injection. With no previous measurement, recovery is unknown and the current difference still applies. Remaining rows above the training 95th percentile of within-field spread (0.213) are labeled wide spread, with other rows near peers. Only negative rows above the forest cutoff qualify. The statistical rule retains its own NDVI and robust Z criteria. Both issue a watch on the first qualifying period and a persistent alert on the second consecutive period. Gaps, unavailable rows, split boundaries and new event copies reset the count.

**Selection.** Calibration uses the original validation rows once each to set the review budget. Each model chooses the closest attainable count to the statistical rule, preferring fewer reviews on ties. Scores equal to the cutoff stay together and do not qualify. When the budget is zero, the cutoff is the maximum score among negative candidates. Only three of 108 eligible validation rows met the direction rule, so this estimate has little support.

The [validation comparison](../results/validation_comparison.csv) uses 459 paired synthetic events. Within each endpoint, average detection rates equally across the [magnitude and duration groups](../results/validation_injections.csv) that can be evaluated. Give first warning and persistence equal weight. At equal workload prefer the higher combined rate, then the relative variant on a tie.

| Method | Original reviews | Mean warning rate | Mean persistence rate |
| --- | ---: | ---: | ---: |
| Statistical rule | 0 / 108 | 34.9% | 33.3% |
| Relative forest | 0 / 108 | 76.2% | 56.3% |
| Augmented forest | 0 / 108 | 72.5% | 51.1% |

The [frozen decision](../results/isolation_forest_selection.json) selects the relative forest with score strictly greater than 0.41460485953530496. Scoring checks the decision, configuration, code and artifact hashes and verifies the paired features against the event definitions. These validation rates informed model selection and cannot estimate performance on unseen data.

**Phase 8 inputs.** Under `data/processed/benchmark/`, `holdout_scores.parquet` contains the original field periods and `holdout_injection_scores.parquet` contains the target rows for 1,629 paired events. Each table includes both methods. Use field ID, period start and method for originals, or event ID, version, offset and method for the paired rows. The paired streak starts at event onset. Use the original version at offset zero for history completeness before imputation. Unavailable rows have null scores. The statistical score is negative robust Z and the forest score is negative `score_samples`. Compare alerts, since their score scales differ.

Among 126 later-date observations the forest flagged 18 and the rule flagged 5. Among 139 eligible reserved-field observations the counts were 12 and 7. Five more reserved-field rows were unavailable for both methods. The zero-review match on validation did not carry over to either holdout. Keep the decision frozen and report this workload difference alongside detection results in Phase 8.

## Phase 8.1 benchmark checks

After building the Phase 7.8 holdout tables, run the tests and the read-only audit from the project root.

```powershell
python -m pytest -q
python -m src.validate_benchmark
```

The tests run a small benchmark in a temporary directory and compare checksums of the original observations, time series, alerts and ranked CSV before and after the run. They also exercise missing periods, altered predictions and mismatched evaluation rows.

The audit rebuilds each active period using only acquisitions available by its closing date. It checks the ten-day history, all split boundaries (including excluded measurements), and each target's peer count, median and median absolute deviation (MAD). Phase 6 records the raw MAD and requires it to exceed the configured floor for a robust Z score. The audit checks that same rule. It also verifies the paired windows, frozen decision and identical evaluation inputs. It replays the saved model without fitting or tuning and requires an exact match on scores and alert labels. It writes no outputs.

For the 2025 run, all nine active cutoffs matched. The frozen forest used 315 training rows. Each method had 270 original holdout rows and 5,508 target rows across 1,629 paired events. Target rows include each offset in both the original and injected versions.

## Phase 8.2 separate holdout comparisons

Run `python -m src.evaluate_holdouts` after Phase 7.8. It runs the Phase 8.1 checks and uses the verified saved predictions. The model choice, cutoff and persistence rules stay frozen.

### [Coverage and exclusions](../results/evaluation_coverage.csv)

| Holdout | Eligible fields | Eligible ten-day periods | Eligible field periods | Eligible windows | Paired events |
|---|---:|---:|---:|---:|---:|
| Later dates, Aug 9–28 | 63/63 | 2/2 | 126/126 | 189/189 | 567 |
| Reserved fields, May 31–Aug 28 | 16/16 | 9/9 | 139/144 | 354/384 | 1,062 |

The later dates test the same development fields later in the 2025 season. Only one- and two-period windows fit. The reserved fields test transfer to different fields and include five periods used to train on development fields. A field or period counts as eligible if at least one of its field periods was scorable.

Five missing reserved-field observations excluded 30 overlapping windows. Each eligible window generated three paired events, one per decline magnitude. Both methods could score both versions of every generated event. These events reuse fields and dates.

### [Frozen results](../results/evaluation_holdouts.csv)

**The headline is the pooled rate within each holdout.** It gives each eligible event one vote and shows the fraction of actual benchmark events that triggered a warning. The later dates have no three-period events, while the reserved fields include them. The pooled rates therefore reflect different mixes of durations and are not directly comparable across holdouts. Compare methods within each holdout.

A warning means at least one qualifying period during a window. A net-new warning requires a warning on the injected copy and none on its paired original. The net-new rate uses only pairs whose original did not warn for that method. The two methods can therefore have different denominators. The CSV also gives `net_new_share_all` using all eligible events. An original warning refers to the unmodified copy during the same window.

| Holdout | Method | Original periods flagged | Injected warnings | Original warnings | Net-new warnings | Persistent injections | Persistent originals |
|---|---|---:|---:|---:|---:|---:|---:|
| Later dates | Rule | 5/126 | 196/567 | 30/567 | 166/537 | 30/189 | 0/189 |
| Later dates | Forest | 18/126 | 425/567 | 108/567 | 317/459 | 90/189 | 0/189 |
| Reserved fields | Rule | 7/139 | 402/1,062 | 84/1,062 | 318/978 | 207/645 | 18/645 |
| Reserved fields | Forest | 12/139 | 802/1,062 | 126/1,062 | 676/936 | 352/645 | 12/645 |

Each original field period counts once for review workload. Persistence requires two consecutive qualifying periods within the window. The persistence columns exclude 378 later-date and 417 reserved-field events that lasted only one period.

### Rates and 95% confidence intervals

The tables below show percentages, with 95% intervals in brackets. For each holdout we drew whole fields with replacement 2,000 times using project seed 42. Each draw kept all periods, overlapping windows, magnitudes and both versions for each sampled field. Both methods used the same fields with the same multiplicities. Each replicate recomputed the rate from its total numerator and denominator. Bounds are the 2.5th and 97.5th percentiles of defined replicates. These intervals describe variation across fields in one season. Nearby fields can be correlated, and the reserved group contains only 16 fields.

| Holdout | Method | Flagged periods | Injected warnings | Net-new warnings | Injected persistence |
|---|---|---:|---:|---:|---:|
| Later dates | Rule | 4.0 [0.8, 7.1] | 34.6 [30.2, 39.0] | 30.9 [27.8, 34.2] | 15.9 [11.6, 20.1] |
| Later dates | Forest | 14.3 [8.7, 19.8] | 75.0 [70.9, 79.0] | 69.1 [65.6, 72.6] | 47.6 [38.1, 56.1] |
| Reserved fields | Rule | 5.0 [1.4, 9.6] | 37.9 [33.1, 43.3] | 32.5 [31.0, 34.5] | 32.1 [29.3, 35.8] |
| Reserved fields | Forest | 8.6 [4.3, 12.9] | 75.5 [71.8, 79.1] | 72.2 [68.1, 76.2] | 54.6 [48.9, 59.5] |

[Forest minus rule](../results/evaluation_differences.csv) in percentage points, with 95% intervals calculated from the paired differences in each draw.

| Holdout | Flagged periods | Injected warnings | Net-new warnings | Injected persistence |
|---|---:|---:|---:|---:|
| Later dates | +10.3 [5.6, 15.9] | +40.4 [37.6, 43.4] | +38.2 [34.4, 41.8] | +31.7 [25.4, 37.6] |
| Reserved fields | +3.6 [1.4, 6.4] | +37.7 [31.4, 43.1] | +39.7 [35.2, 43.8] | +22.5 [14.1, 29.2] |

### [Equal weighting by decline magnitude and duration](../results/evaluation_cells.csv)

For comparison with Phase 7.8, average the rates across evaluable magnitude × duration cells separately for warnings and persistence. Give these two means equal weight in the selection objective. A cell with no evaluable denominator has a blank rate. The intervals above apply to the pooled rates.

| Holdout | Method | Warnings pooled / equal-cell | Persistence pooled / equal-cell | Phase 7.8 objective |
|---|---|---:|---:|---:|
| Later dates | Rule | 34.6% / 36.9% | 15.9% / 15.9% | 0.2639 |
| Later dates | Forest | 75.0% / 76.3% | 47.6% / 47.6% | 0.6197 |
| Reserved fields | Rule | 37.9% / 38.5% | 32.1% / 32.5% | 0.3549 |
| Reserved fields | Forest | 75.5% / 76.4% | 54.6% / 54.8% | 0.6559 |

The forest detected more injected declines and flagged more original field periods in both checks. These results do not establish an advantage at equal workload. The paired originals can contain real anomalies, so their warning rate cannot measure the real-world false positive rate.

The evaluator stages all evaluation CSVs before replacing them and publishes the [manifest](../results/evaluation_manifest.json) last. Before using the tables, check its decision key, feature key and model checksum against the current frozen inputs and verify every CSV checksum. Reject incomplete or mismatched sets.

## Phase 8.3 detection, delay and history at onset

Run `python -m src.evaluate_holdouts` to regenerate these results together with Phase 8.2. The [event table](../results/evaluation_events.csv) contains one row per method and paired event. Match the two methods using `split` and `event_id`. The 1,629 events share fields, start dates and overlapping windows. A warning on an unmodified copy can reflect a real anomaly, so the paired original rate cannot establish a real-world false positive rate.

### [Detection by decline magnitude and duration](../results/evaluation_cells.csv)

Each rate pair lists **statistical rule / relative forest**. A drop of 0.10 lowers the target field's composite NDVI by 0.10 in every period of the event. Duration is in ten-day periods. A dash means the window ends before persistence can be assessed.

| Holdout | NDVI drop | Duration | Events | Injected warning | Original warning | Injected persistence |
|---|---:|---:|---:|---:|---:|---:|
| Later dates | 0.05 | 1 | 126 | 4.8% / 34.9% | 4.0% / 14.3% | — |
| Later dates | 0.05 | 2 | 63 | 9.5% / 41.3% | 7.9% / 28.6% | 0.0% / 17.5% |
| Later dates | 0.10 | 1 | 126 | 11.1% / 81.7% | 4.0% / 14.3% | — |
| Later dates | 0.10 | 2 | 63 | 22.2% / 100.0% | 7.9% / 28.6% | 0.0% / 54.0% |
| Later dates | 0.20 | 1 | 126 | 73.8% / 100.0% | 4.0% / 14.3% | — |
| Later dates | 0.20 | 2 | 63 | 100.0% / 100.0% | 7.9% / 28.6% | 47.6% / 71.4% |
| Reserved fields | 0.05 | 1 | 139 | 5.0% / 25.9% | 5.0% / 8.6% | — |
| Reserved fields | 0.05 | 2 | 118 | 8.5% / 38.1% | 8.5% / 11.9% | 1.7% / 5.9% |
| Reserved fields | 0.05 | 3 | 97 | 11.3% / 55.7% | 11.3% / 16.5% | 4.1% / 9.3% |
| Reserved fields | 0.10 | 1 | 139 | 7.9% / 82.7% | 5.0% / 8.6% | — |
| Reserved fields | 0.10 | 2 | 118 | 12.7% / 92.4% | 8.5% / 11.9% | 3.4% / 64.4% |
| Reserved fields | 0.10 | 3 | 97 | 17.5% / 93.8% | 11.3% / 16.5% | 5.2% / 71.1% |
| Reserved fields | 0.20 | 1 | 139 | 83.5% / 98.6% | 5.0% / 8.6% | — |
| Reserved fields | 0.20 | 2 | 118 | 100.0% / 100.0% | 8.5% / 11.9% | 80.5% / 86.4% |
| Reserved fields | 0.20 | 3 | 97 | 100.0% / 100.0% | 11.3% / 16.5% | 100.0% / 91.8% |

On reserved fields, every rule warning for a 0.05 drop also occurred on the paired original. The forest added 93 warnings across those three durations. For a 0.20 drop lasting three periods, both methods warned on all 97 events. The rule reached persistence on all 97 and the forest on 89.

### [Declines labelled as recoveries](../results/evaluation_recovery.csv)

The frozen forest checks for recovery before it checks for a negative anomaly. When the peer difference improves by at least 0.05 in one step, the recovery label can block an alert even if the field is still at least 0.05 below its peers. The table counts eligible periods that met both conditions and scored strictly above the frozen cutoff. Counts refer to periods, so a single event can contribute more than one. The unmodified copies repeat field periods across events.

| Holdout | Observed originals | Paired originals | Injected copies |
|---|---:|---:|---:|
| Later dates | 0/126 | 0/756 | 19/756 |
| Reserved fields | 3/139 | 51/1,998 | 95/1,998 |

For the three-period 0.20 declines on reserved fields, recovery blocked 22 of 291 injected periods. Their mean peer difference was −0.225. In all eight events that missed persistence, the middle period was one of these recoveries. That broke the two-period streak despite a warning at onset. Giving a continuing deficit priority over recovery is a candidate for testing after Phase 8. The frozen results retain the original ordering.

### [When alerts first appeared](../results/evaluation_holdouts.csv)

Delay counts ten-day steps from onset through the last injected period. Zero means the first affected composite triggered a warning. The mean includes only detected events. Missed warnings have a blank delay. A persistence miss means a window was long enough for two consecutive qualifying periods but never reached that threshold. A warning miss can also be a persistence miss.

| Holdout | Method | Warning at onset | One step later | Two steps later | Mean delay (steps) | Warning misses | Persistence misses / evaluable | Too short |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Later dates | Rule | 176 | 20 | 0 | 0.102 | 371 | 159/189 | 378 |
| Later dates | Forest | 415 | 10 | 0 | 0.024 | 142 | 99/189 | 378 |
| Reserved fields | Rule | 348 | 46 | 8 | 0.154 | 660 | 438/645 | 417 |
| Reserved fields | Forest | 729 | 54 | 19 | 0.115 | 260 | 293/645 | 417 |

The event table distinguishes three ways an alert may already exist.

- `prior_warning` checks the immediately preceding period for that field and method in the same holdout. A blank means the preceding period was unavailable or outside the holdout. Of 189 later-date events with an eligible prior period, neither method flagged any beforehand. Of 873 such reserved-field events, the rule flagged 42 and the forest flagged 54.
- `prior_rule_status_full_season` looks back exactly ten days in the verified statistical benchmark across split boundaries. It supplies a status for all 567 previously blank rule events. The 378 later-date events had a normal validation period immediately before onset. Of the 189 reserved-field events, 108 had insufficient data and 81 were outside the active window. Only the 378 normal statuses establish that a scorable predecessor did not warn. The forest has no frozen scores outside the holdouts, so its missing prior warnings remain blank.
- `original_warning_at_onset` checks the paired original at offset zero. The rule and forest already warned on 15 and 54 later-date events and 51 and 72 reserved-field events, respectively.
- `original_warning` covers the entire unmodified window. It determines which events can count as net-new warnings in Phase 8.2. A warning before onset does not extend an injected streak.

### [History at onset](../results/evaluation_history.csv)

History is complete when the paired original at offset zero has both anomaly change and trailing anomaly variability before imputation. Each event keeps that classification through its final offset. The [history breakdown by magnitude and duration](../results/evaluation_history_cells.csv) gives counts, paired original rates, delays and misses for all 60 observed groups.

| Holdout | Method | Complete history, warnings | Incomplete history, warnings | Complete history, persistent | Incomplete history, persistent |
|---|---|---:|---:|---:|---:|
| Later dates | Rule | 154/459 (33.6%) | 42/108 (38.9%) | 21/135 | 9/54 |
| Later dates | Forest | 342/459 (74.5%) | 83/108 (76.9%) | 61/135 | 29/54 |
| Reserved fields | Rule | 315/861 (36.6%) | 87/201 (43.3%) | 159/516 | 48/129 |
| Reserved fields | Forest | 666/861 (77.4%) | 136/201 (67.7%) | 296/516 | 56/129 |

On reserved fields, the forest's warning rate was 9.7 percentage points lower with incomplete history. On later dates it was 2.3 points higher. The mix of fields, dates and durations differs between history groups, so these comparisons cannot isolate the effect of imputation.

## Phase 8.4 review workload and sensitivity

Run `python -m src.evaluate_holdouts` and then `python -m src.compare_alerts` after Phase 7.8. Both verify the frozen inputs and replay the saved models without refitting or recalibration. The [evaluation manifest](../results/evaluation_manifest.json) and [comparison manifest](../results/comparison_manifest.json) record CSV checksums and a combined hash of the four evaluation scripts. Settings are explored only on validation. The matched-workload analysis below is a separate post-hoc description.

### [Review workload and score distributions](../results/evaluation_workload.csv)

Each qualifying field period counts as one review, even if a field was flagged earlier. Percentiles include all eligible original scores, including recoveries. The rule score is negative robust Z. The forest score measures unusualness in either direction. Their numerical scales differ. The rule also requires a sufficiently large NDVI deficit and the forest requires a negative direction.

| Holdout | Method | Reviews / eligible | Fields flagged | Watch / persistent | P10 | Median | P90 | P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Later dates | Rule | 5/126 (4.0%) | 5 | 5 / 0 | −0.941 | 0.014 | 1.709 | 2.614 |
| Later dates | Forest | 18/126 (14.3%) | 18 | 18 / 0 | 0.364 | 0.397 | 0.518 | 0.570 |
| Reserved fields | Rule | 7/139 (5.0%) | 4 | 5 / 2 | −0.812 | 0.018 | 1.697 | 3.497 |
| Reserved fields | Forest | 12/139 (8.6%) | 9 | 10 / 2 | 0.366 | 0.397 | 0.543 | 0.606 |

### [Alert overlap](../results/evaluation_overlap.csv) and [individual cases](../results/evaluation_cases.csv)

Match by field and period. Agreement on an alert includes a watch from one method and a persistent alert from the other. Jaccard overlap divides shared alerts by field periods flagged by either method. Unavailable periods are excluded from both the overlap and the normal comparison pool.

| Holdout | Both | Rule only | Forest only | Neither | Unavailable | Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| Later dates | 5 | 0 | 13 | 108 | 0 | 27.8% |
| Reserved fields | 5 | 2 | 7 | 125 | 5 | 35.7% |

- All later-date alerts occurred August 19–28. The forest flagged the same five fields as the rule plus fields 1, 10, 11, 20, 23, 31, 35, 37, 46, 47, 48, 50 and 69. All 13 additional fields fell short of the rule's robust Z requirement.
- On reserved fields 6 and 41, the forest warned May 31 and reached persistence June 10. The rule first warned June 10 and reached persistence June 20. On June 20 the forest scores exceeded the cutoff, but both peer differences had improved by more than 0.05. The recovery label took priority even though NDVI still trailed peers by 0.198 and 0.180 respectively. This explains both rule-only periods.
- The remaining forest-only cases were field 36 on July 20 and fields 2, 18, 57 and 66 on August 19. Each deficit was smaller than the rule's 0.15 NDVI threshold.

Field numbers refer to `sample_rank` and dates to composite starts. The case table includes both scores, statuses, direction and history completeness for the Phase 8.5 imagery review. Disagreement alone cannot establish which alerts reflect a real crop problem.

### [Post-hoc comparison at matched review volume](../results/evaluation_matched_workload.csv)

At the same number of original reviews, the forest warned **less often on later dates** and **more often on reserved fields**. The reserved-field advantage for first warnings did not clearly extend to persistent alerts. This description uses the holdouts after scoring. It does not select settings or replace the frozen comparison.

For each holdout, rank eligible negative-direction original periods by descending forest score. Keep as many as the rule reviewed, five of 126 later-date periods or seven of 139 reserved-field periods. Break score ties by field ID and then date. Apply the same rank boundary and negative-direction requirement to both versions of every event in that holdout. Two consecutive qualifying periods are still required for persistence. Net-new rates exclude windows where that method already warned on its paired original.

Rates are percentages. Differences are forest minus rule in percentage points. Brackets give 95% intervals from the same 2,000 paired whole-field draws as Phase 8.2, conditional on each observed rank boundary. No draw selects a new boundary. The intervals describe field variation within one season.

| Holdout | Endpoint | Rule | Forest | Difference |
|---|---|---:|---:|---:|
| Later dates | Warning | 34.6 [30.2, 39.0] | 28.2 [23.1, 33.9] | −6.3 [−9.2, −3.5] |
| Later dates | Net-new warning | 30.9 [27.8, 34.2] | 24.2 [19.6, 28.9] | −6.7 [−10.0, −3.3] |
| Later dates | Persistent | 15.9 [11.6, 20.1] | 7.9 [4.8, 11.1] | −7.9 [−12.2, −4.2] |
| Reserved fields | Warning | 37.9 [33.1, 43.3] | 56.2 [51.0, 61.7] | +18.4 [12.0, 24.1] |
| Reserved fields | Net-new warning | 32.5 [31.0, 34.5] | 52.7 [47.9, 57.7] | +20.2 [14.6, 25.8] |
| Reserved fields | Persistent | 32.1 [29.3, 35.8] | 32.7 [28.7, 37.0] | +0.6 [−5.8, 6.2] |

### [Validation-only sensitivity checks](../results/validation_sensitivity.csv)

Change one setting at a time on the 63 development fields for July 20–August 8, except for the explicit joint threshold check. Earlier acquisitions supply only the dip detector's lookback and two lags. For measurement and peer changes, rebuild composites, peer differences and history at period close. Changing the NDVI of one target leaves its own reference peers unchanged, so each injected target can be rescored against those same peers. The default replay must reproduce the Phase 7 validation scores, statuses and paired outcomes before trying alternatives. Before varying the field inset, the configured inset must reproduce the median, P10, P90, valid fraction and valid pixel count exactly.

The reference has 108 eligible original periods, zero reviews for both methods, and 459 paired decline events. The rule warned on 159 and the forest on 341. Every eligible event contributes once, matching the pooled Phase 8.2 definition. Workload includes newly eligible original periods. Detection uses only the original event list, excluding an entire pair if an offset becomes unavailable. Compare against `matched_baseline_rate` on the same remaining events. The table reports warning gains and losses separately. Persistence comparisons use windows long enough under both settings. Blank rates have no evaluable denominator.

| Setting changed | Validation finding |
|---|---|
| Usable pixels per acquisition, 80% default | At 70%, five original periods became eligible and the forest added one review. At 90%, four periods and 24 events were lost. The forest flagged two original periods and warned on 317/435 events, versus 323/435 on the same events at baseline. This varies coverage after masking, with the cloud mask fixed. |
| Minimum corn fraction, 90% default | Filtering the existing inventory to 95% and 98% retained 357 and 183 events. At 98%, the forest lost three warnings on matched events. Both the target and peer populations change. |
| Field inset, 10 m default | Sampling the checked NDVI rasters inside 5 m and 20 m insets of the original polygons kept field membership fixed. The rule retained 159 warnings. The forest produced 336 and 351 warnings and required one and two original reviews, respectively. |
| Minimum peers, 15 default | At 30, results were unchanged. At 45, the first validation period became unscorable. Only 189 one-period events remained. The forest lost 41 warnings on these events, and no persistence rate could be estimated. |
| Feature choice | The saved augmented forest at the relative forest's numeric cutoff warned on 390/459 events and flagged three original periods. This changes workload because the models have different score distributions. The Phase 7.8 validation comparison reports separately calibrated cutoffs. |
| Alert thresholds | Changing the rule's NDVI threshold to −0.13 or −0.20 produced 179 or 86 warnings. Robust Z cutoffs of −1.5 and −2.5 left the 159 warnings unchanged. Forest cutoffs of 0.40 and 0.45 produced 368 and 285 warnings and required three and zero original reviews. |
| Persistence, two periods by default | Of 135 two-period events, 48 rule and 109 forest warnings occurred at least once. Requiring two consecutive hits reduced these to 45 and 76. Three-period persistence cannot be assessed with two validation periods. |

**Why robust Z mattered on the holdout.** Both the NDVI deficit and robust Z conditions must pass. On validation, every injected period meeting the −0.15 NDVI threshold had robust Z at or below −6.23. Moving the Z cutoff between −1.5 and −2.5 therefore had no effect. Jointly relaxing the NDVI and Z thresholds to −0.13 and −1.5 yielded the same 179 warnings as changing NDVI to −0.13 alone. In the unmodified August holdout, the most negative robust Z among the 13 forest-only cases was −1.526. None passed −2, and 12 also missed the NDVI threshold.

**Recovery and spread.** The current policy checks improvement before the remaining deficit. A validation-only option applied recovery only when the peer difference was above −0.05. That produced 343 warnings and 89 persistent detections, up from 341 and 76. Raising the recovery-change threshold from 0.05 to 0.08 yielded the same counts. Lowering it to 0.03 yielded 341 warnings and 61 persistent detections. All three alternatives kept zero original reviews. Moving the training spread quantile from 0.95 to 0.90 or 0.99 left detection unchanged because the spread label comes after the negative-direction check. Testing a revised recovery rule is a candidate for after Phase 8. No alternative was applied to the frozen predictions.

### [Validation operating curve](../results/validation_operating_curve.csv)

The sweep uses the same 108 eligible original periods, 459 paired events and 135 persistence-evaluable events at every point. It varies only the NDVI threshold for the rule, holding robust Z at −2, or the score cutoff for the forest, keeping its direction requirement. Net-new rates condition on the paired original having no warning at that point. Only three original validation rows had negative forest direction, so the forest cannot exceed three reviews here even at a permissive cutoff.

| Method | Threshold or cutoff | Original reviews | Warnings | Persistent detections |
|---|---:|---:|---:|---:|
| Rule, frozen | −0.15 | 0 | 159 | 45 |
| Forest, frozen | 0.414605 (rounded) | 0 | 341 | 76 |
| Rule | −0.08 | 1 | 320 | 82 |
| Forest | 0.414 | 1 | 344 | 77 |
| Rule | −0.04 | 3 | 416 | 104 |
| Forest | 0.400 | 3 | 368 | 83 |

Several thresholds can have the same review count but different detection rates. For example, at one review the rule warned on 320 events at −0.08 and 365 at −0.06. The grid illustrates this uncertainty and does not choose a replacement cutoff.

These are sensitivity checks on one season. The added forest detections came with more original reviews in both holdouts. Keep the frozen comparison and the statistical dashboard default unchanged.

## Phase 8.5 imagery review

The [case review](../results/imagery_review/review.csv) covers 14 original field periods on 10 fields. With project seed 42, the script sorts by field ID and period start, then samples up to two eligible periods without replacement from each holdout and agreement category. It shuffles the selected periods and hides method labels, scores and field numbers on the panels. The sample includes every rule-only case. No later-date case met that definition.

| Holdout | Both flagged | Rule only | Forest only | Neither flagged |
|---|---|---|---|---|
| Later dates | [R10](../results/imagery_review/R10.png), [R11](../results/imagery_review/R11.png) | None available | [R01](../results/imagery_review/R01.png), [R13](../results/imagery_review/R13.png) | [R02](../results/imagery_review/R02.png), [R03](../results/imagery_review/R03.png) |
| Reserved fields | [R07](../results/imagery_review/R07.png), [R12](../results/imagery_review/R12.png) | [R04](../results/imagery_review/R04.png), [R14](../results/imagery_review/R14.png) | [R05](../results/imagery_review/R05.png), [R09](../results/imagery_review/R09.png) | [R06](../results/imagery_review/R06.png), [R08](../results/imagery_review/R08.png) |

Each row of a panel shows the original Sentinel-2 RGB reflectance with a fixed display stretch, masked NDVI and the quality mask. Black traces the estimated USDA field boundary and dashed cyan traces the 10 m inset used for measurement. The [acquisition log](../results/imagery_review/acquisitions.csv) counts cloud or shadow pixels and buffer pixels inside that inset. Of 59 in-period views, 35 contributed to the composites and 24 failed quality checks. Each panel also shows the closest usable observation before and after the period. These 28 context views are retrospective. Only the rows marked **Used** determine the displayed period's composite.

### What the images show

- **Cloud can mimic an alert.** Both methods flagged field 51 in R07. On July 17, bright cloud crosses the field and neighboring land even though the mask accepted the entire interior. Median NDVI fell from 0.901 on July 14 to 0.500 on July 17. Those two images gave a composite of 0.701. The next usable view on July 27 measured 0.929. Residual cloud is a plausible explanation. The later image was unavailable at the July 19 cutoff.
- **Green-up helps explain disagreement.** In R04 and R14, fields 41 and 6 were greening in late June while remaining 0.180 and 0.198 below peers. The rule still flagged both. The forest classified both as recoveries. Field 6 also looked largely bare on two clear early June dates in R09. The sequence is consistent with different emergence timing, but planting dates are unknown.
- **Late August browning varies in extent.** In R10 and R11, both methods flagged broad changes that were visible on August 25 and 26 with fully valid interiors. Adjacent blocks stayed greener. In forest-only R13, browning extended beyond the stepped northwest boundary. Crop maturation and management remain possible explanations. The images cannot identify a harvest date or diagnose stress.
- **Unflagged periods can have limited evidence.** R03 and R08 each relied on one acquisition. In R08, a dark patch crosses the field in RGB despite full mask validity. The narrow southern extension of field 41 also makes edge mixing plausible in R04, R08 and R12.

The same five questions guided every AI-assisted visual assessment. Does cloud or shadow reach the field? Could boundary pixels mix different surfaces? Does the outline follow visible land cover? Is the sequence consistent with planting or harvest timing? Does the pattern continue into nearby fields? Local clustering refers to visible patterns in the surrounding 250 m margin. The observations are qualitative, and the stratified sample overrepresents rare disagreements. Neither agreement nor an unflagged period establishes crop health. The review leaves all predictions and thresholds unchanged.

### Reproducing the review

Run `python -m src.review_imagery` after Phase 8.4. It checks the frozen decision and case table, replays the period-end dip policy, verifies the selected raster checksums and checks the composite medians. It joins the [visual notes](imagery_review_notes.csv) by case ID and an evidence key covering the field, dates, geometry, image checksums and roles. The [manifest](../results/imagery_review/manifest.json) records the seed and output checksums.

For a fresh assessment, `python -m src.review_imagery --prepare` writes unlabeled panels and keys under `data/processed/imagery_review/`. Review those panels before joining method labels. Changed evidence or incomplete notes stop publication.

# Phase 8.6–8.7 corrections, uncertainty and decision

**Decision.** Keep the statistical rule as the dashboard default and do not adopt Isolation Forest. At equal review workload it found fewer injected declines than each simple check at the primary 5% budget. These v2 results are exploratory because the 2025 holdouts had already been inspected. Confirmation needs another season (Phase 9).

## Corrections in v2

- **Haze check.** SCL misses thin cloud. `field_aggregation` now computes B02 − 0.5 × B04 on accepted pixels, which stays low over bare soil and canopy but rises under white haze. A field fails with reason `haze` when its 90th percentile is more than 0.025 above the clear quarter of passing fields on that date. The reference is capped at 0.03 for scenes that are hazy everywhere. All statistics are retained.
- **Choosing the limit.** A seeded, blinded, AI-assisted review of [36 images](../results/v2/haze_review.csv) preceded the choice. The rule caught 12 of 15 images judged hazy and flagged 1 of 10 judged clear. Eleven were ambiguous. It rejected 161 observations that passed in v1, including 14 of the 15 retrospective temporal dips.
- **Recovery.** A field still at least 0.05 below its peers is now negative even while improving. The former recovery table no longer applies.
- **Provenance.** Field tables record the code, thresholds, settings and field geometry that built them, and the composites are tied to the exact observations. Later stages refuse a mismatch. Geometry is hashed by content, so rewriting an unchanged GeoPackage no longer invalidates anything.
- **Alert evidence.** Alerts list the first and last contributing image, the days between them and the image count. A watch is `not assessable` when no scorable active period follows.
- **Notebook 03.** Its coverage assertion had been failing since temporal dips were excluded. It now runs.

## Effect on Phase 6 alerts

Seventeen field periods [changed status](../results/v2/alert_changes.csv): eight from the corrections and nine from the looser threshold below. There are now nine persistent episodes instead of five.

From the corrections:

- Fields 56 and 15 became persistent in June after partly cloudy June 27 images were removed.
- Field 52 now starts May 31. Its robust Z moved from −1.92 to −2.02, so this is a borderline change.
- Fields 28, 65 and 71 lost their only July 20–29 image to cloud and are now unavailable.
- Field 43 dropped from watch to normal in late August. It was visibly browning, but its composite is now the median of one image before the decline (0.74) and one after (0.47). Composites can hide a fast decline when few images remain.

From the threshold:

- Fields 3 and 63 became persistent in June, and field 4 stayed persistent for a third period.
- Fields 14, 17, 19, 29, 32 and 62 went on watch for June 10–19 only. Each rests on one image.
- The added June 20–29 alerts for fields 3 and 63 and the June 30–July 9 alert for field 4 each depend on one image. Dropping it would bring the gap within 0.10. For field 4 that image is partly cloudy and passed just under the haze limit ([case study](../docs/case_study.md)).

The field 51 alert for July 10–19 in the v1 benchmark is gone, consistent with cloud. Persistence still means two ten-day periods, not twenty days of evidence. Seven of the nine persistent episodes rest on images 3–8 days apart. The six late August watches cannot be followed up inside the active window.

## Alert threshold

The NDVI gap limit moved from −0.15 to −0.10. The robust Z limit stays at −2. Results for the rule on the block benchmark:

| Gap limit | Reviews | Net-new warnings | Persistent | Drops of 0.10 caught | Real alert periods |
| --- | ---: | ---: | ---: | ---: | ---: |
| −0.15 (before) | 24 | 37.3% | 33.7% | 19% | 26 |
| **−0.10 (now)** | 34 | 51.1% | 43.5% | 55% | 35 |
| −0.075 | 41 | 64.8% | 59.5% | 86% | 42 |
| −0.05 | 54 | 74.4% | 66.4% | 87% | 57 |

The gain in net-new warnings over −0.15 is 12 to 18 points (95% block interval). Looser limits catch more injected declines but add alerts for smaller gaps that may be ordinary variation, and no stress labels exist to tell them apart. The limit was chosen on 2025 data, so it is provisional until another season tests it.

## Block cross-validation

Run `python -m src.block_benchmark` after `src.benchmark`. Fields within 50 m form 31 blocks, held out together in five folds. Peers, models and cutoffs use only the other folds. Forest cutoffs use inner folds. There are 685 eligible field periods and 5,220 injected events. The rule for keeping the forest was written into the code before any result was computed.

At the primary budget of 5% (34 reviews each), with 95% intervals from resampling whole blocks:

| Method | Net-new warnings | Persistent |
| --- | ---: | ---: |
| Robust Z only | 71.5% [69.9, 75.7] | 56.8% [53.0, 65.6] |
| Rule, NDVI cutoff adjusted to the budget | 55.5% [53.8, 59.8] | 46.4% [42.9, 54.5] |
| Peer gap only | 38.5% [37.0, 40.7] | 36.0% [34.1, 40.5] |
| Isolation Forest | 32.2% [30.4, 36.0] | 25.1% [22.0, 31.5] |
| Current rule, 34 reviews | 51.1% [49.0, 56.4] | 43.5% [40.1, 51.5] |

The forest trailed robust Z at every budget. It beat the rule and the gap at 2.5% and the gap at 10%. See the [comparison](../results/v2/block_comparison.csv), [differences](../results/v2/block_differences.csv), [magnitudes and durations](../results/v2/block_cells.csv) and [combined v1 and v2 table](../results/v2/evaluation.csv).

**Why v1 looked better for the forest.** The v1 rule required a 0.15 deficit while two of three injected magnitudes were smaller, and the forest reviewed more original periods. Its cutoff came from three negative rows and a zero budget. Rerunning the v1 protocol on corrected data also selected the other forest variant, so that choice was unstable.

**Robust Z is not yet a replacement.** When peers are nearly identical, a tiny gap gives a large Z. At the 5% budget, 12 of its 34 reviews had gaps smaller than 0.10 NDVI and 5 were smaller than 0.05. The current rule already combines a gap with a Z limit.

## Limits on what can be concluded

- **One season.** 2025 tuned, tested and corrected this pipeline. The intervals cover field variation, not other years.
- **Dependent fields.** One block holds 35 of the 79 fields, so there are few independent units and block intervals are approximate. Fields within 700 m had anomalies correlated at about 0.44. The v1 reserved fields mostly bordered development fields.
- **Synthetic declines.** Uniform drops in composites are cleaner than patchy stress. Unmodified fields may contain real problems, so review counts are not false positive rates.
- **Cloud gaps.** 233 of 1,738 field periods have no measurement. The haze check misses some thin, scene-wide haze and its limit was chosen on this season.
- **NDVI saturation.** Dense canopy sits near 0.9, where NDVI responds weakly to further change.
- **Boundaries and crops.** CSB polygons are estimates and CDL classes contain errors. The 2025 inventory is retrospective.
- **Region-wide change.** A decline shared by all fields is invisible to peer comparison.
- **No health labels.** Neither imagery review nor USDA classes confirm stress. Late planting and early maturity explain many alerts equally well.

## Reproduce v2 offline

`python run_pipeline.py` runs every offline stage in order and skips those already up to date. See the [main README](../README.md#run).

The v1 imagery review was not repeated. Its notes are tied to v1 evidence, so `src.review_imagery` needs a new `--prepare` review before it can publish v2 panels.

# Phase 9 other seasons and forecasting

Criteria and departures: [`docs/phase9_protocol.md`](../docs/phase9_protocol.md). Results: `results/seasons/`. Each earlier season keeps its own copy of the data layout in `data/seasons/<year>/`, which Git ignores.

## Inputs

| Season | Crop map | Fields | Matched to a 2025 field | Image dates |
| --- | --- | ---: | ---: | ---: |
| 2022 | 30 m | 88 | 14 | 73 |
| 2023 | 30 m | 80 | 49 | 66 |
| 2024 | None (see below) | 72 | 17 | 68 |
| 2025 | 10 m | 79 | 79 | 75 |

- **Crop map check.** The downloader compares the map with USDA's own codes for corn and soybean fields and rejects it below 70% agreement. The faulty 2024 map scored 27%. The 2022, 2023 and saved 2025 maps scored 84–90%.
- **2024 fields.** A field counts as corn when USDA's boundary release codes it as corn for 2024, and at least 90% of its pixels were a single crop, corn or soybeans, in both 2023 and 2025. This uses a later map, so the 2024 field list could not have been made during 2024.
- **Matching.** Few fields match because crops rotate. Matching is used for reporting only.

## Outputs

| File | Contents |
| --- | --- |
| `decision.json`, `forecast_decision.json` | Verdicts against the protocol |
| `alerts_by_season.csv` | Real alerts per season with the 2025 settings |
| `rule_by_season.csv` | Benchmark per season. `rule_frozen` uses the fixed thresholds. The other methods are set to 5% workload, except `rule_old_threshold` (−0.15) |
| `rule_without_suspect_fields.csv` | The same, without fields that look less than 80% corn and soybeans in the 2025 map. Exploratory |
| `forest_by_season.csv` | Isolation Forest trained on earlier seasons only |
| `area_baseline.csv` | Median NDVI of all corn fields per period, against earlier seasons |
| `field_matches.csv` | Field matches with 2025 |
| `forecast_*.csv` | Tuning, errors by period and field, error differences and the alert comparison |

## Reading the results

- **Area-wide shortfalls.** The marker appears in one 2024 period (from September 8) and three 2025 periods (from August 29, September 8 and September 18). All fall when corn matures and is harvested. The 2025 crop also greened up earlier than in the other seasons, so an early finish is a plausible cause. The data cannot confirm it.
- **Thin baselines.** `baseline_min_fields` gives the fewest fields behind any season in the baseline. The September 18 period of 2022 has two.
- **Forecast inputs.** Features use only values known when the current period ends. Settings were chosen on 2024, then the model was refitted on 2022–2024. 2025 had been studied in earlier phases, and the model's settings were not chosen on it. An unseen season is still needed for independent confirmation.
