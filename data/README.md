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
