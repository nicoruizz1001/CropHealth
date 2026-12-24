# Data dictionary

`data/sample/` holds the five pilot fields as CSV and GeoJSON. The full tables have the same columns in Parquet under `data/processed/`, except that `sample_rank` is added to the sample and `product_ids` is left out. Fractions run from 0 to 1. Dates are calendar dates.

## Fields (`fields.geojson`)

| Column | Meaning |
| --- | --- |
| `field_id` | Stable ID built from the USDA boundary ID |
| `source_id` | Original USDA `csbid` |
| `area_ha` | Area in hectares |
| `crop_class`, `cdl2018`–`cdl2025` | USDA crop codes. 1 is corn, 5 is soybeans |
| `corn_fraction` | Corn pixels ÷ valid crop pixels in the inset field |
| `cdl_coverage` | Valid crop pixels ÷ all pixels in the inset field |
| `corn_pixels`, `valid_cdl_pixels`, `interior_pixels` | The counts behind those fractions |
| `centroid_lon`, `centroid_lat` | Field center in WGS84 |
| `sample_rank` | Field number used in figures and text |
| `is_pilot` | One of the five pilot fields |

## Observations (`observations.csv`), one row per field and image

| Column | Meaning |
| --- | --- |
| `acquisition_date` | Image date |
| `total_pixels`, `valid_pixels`, `valid_fraction` | Pixels in the field, clear pixels, and their ratio |
| `ndvi_mean`, `ndvi_median`, `ndvi_std`, `ndvi_p10`, `ndvi_p90` | NDVI over clear pixels |
| `haze_median`, `haze_p90` | Haze index, B02 − 0.5 × B04, over clear pixels |
| `haze_excess` | `haze_p90` above that date's clear reference |
| `haze` | `haze_excess` is over the limit |
| `quality_pass` | Passed the coverage, pixel count and haze checks |
| `rejection_reason` | Failed checks, separated by a vertical bar |
| `temporal_dip` | Sudden one-image drop, likely missed cloud. Left out of ten-day values |

`crop_class`, `area_ha` and `corn_fraction` repeat the field values.

## Alerts (`alerts.csv`), one row per field and ten-day period

| Column | Meaning |
| --- | --- |
| `period_start`, `period_end` | First and last day, inclusive |
| `ndvi_median` | Median of the period's usable image medians. Empty when there are none |
| `valid_observations`, `observations`, `flagged_observations` | Usable images, all images, and temporal dips |
| `first_image`, `last_image` | Dates of the first and last usable image |
| `mean_valid_fraction`, `max_valid_fraction` | Clear share across the period's images |
| `peer_count`, `peer_median`, `mad` | Other fields measured, their median NDVI, and their median absolute deviation |
| `anomaly` | Field NDVI minus peer median |
| `robust_z` | 0.67449 × `anomaly` ÷ `mad` |
| `quality_status` | `ok`, `missing observation`, `insufficient peers` or `unstable MAD` |
| `season_stage` | `early`, `active` or `late`. Only `active` periods can alert |
| `below_thresholds` | Both alert limits were met |
| `persistence` | Flagged periods in a row so far |
| `alert_status` | `normal`, `watch`, `persistent negative anomaly`, `insufficient data` or `outside window` |
| `evidence_start`, `evidence_end` | First and last image behind the alert so far |
| `image_span_days`, `image_count` | Days between those images, and how many there are |
| `persistence_check` | `confirmed`, `assessed`, or `not assessable` when no usable period follows |

## Scene list (`data/scenes.csv`), one row per image date

| Column | Meaning |
| --- | --- |
| `product_id`, `sensing_time`, `platform`, `relative_orbit` | The Sentinel-2 product used |
| `scene_cloud_cover` | Cloud cover of the whole scene, in percent |
| `request_sha256` | Hash of the download request |
| `reflectance_sha256`, `quality_sha256` | Hashes of the downloaded files |
