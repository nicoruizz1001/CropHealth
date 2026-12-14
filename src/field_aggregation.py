"""Summarize NDVI by field and build season-anchored ten-day composites."""

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from src.catalog import CATALOG_TABLE
from src.download_imagery import Grid, load_manifest, sha256
from src.field_selection import PROCESSED, ROOT, read_project
from src.process_ndvi import SUMMARY, downloaded_dates, field_pixels, processing_key


def interior_indices(fields, grid):
    """Index pixel centers once, including every missing or obscured interior pixel."""
    if fields.empty or fields.field_id.isna().any() or not fields.field_id.is_unique:
        raise ValueError("Expected nonempty inventory with unique field IDs.")
    indices, _ = field_pixels(fields.to_crs(grid.crs), (grid.height, grid.width), grid.transform)
    return dict(zip(fields.field_id, indices, strict=True))


def pixel_stats(pixels, thresholds):
    """Use population spread and linear quantiles. Retain diagnostics on rejected rows."""
    values = pixels[np.isfinite(pixels)].astype(float)
    fraction = values.size / pixels.size if pixels.size else 0.0
    reasons = []
    if fraction < thresholds["minimum_valid_pixel_coverage"]:
        reasons.append("low_coverage")
    if values.size < thresholds["minimum_valid_pixels"]:
        reasons.append("too_few_pixels")
    p10, median, p90 = np.percentile(values, [10, 50, 90]) if values.size else (np.nan,) * 3
    return {
        "total_pixels": pixels.size, "valid_pixels": values.size, "valid_fraction": fraction,
        "ndvi_mean": values.mean() if values.size else np.nan, "ndvi_median": median,
        "ndvi_std": values.std() if values.size else np.nan, "ndvi_p10": p10, "ndvi_p90": p90,
        "quality_pass": not reasons, "rejection_reason": "|".join(reasons) or None,
    }


def read_ndvi(record, grid, root=ROOT):
    arrays = {}
    for name, band in (("ndvi", "NDVI"), ("mask", "mask_reason")):
        item = record["files"][name]
        path = root / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        with rasterio.open(path) as src:
            if (src.crs != grid.crs or src.transform != grid.transform
                    or src.shape != (grid.height, grid.width)):
                raise ValueError(f"Misaligned grid for {path.name}")
            tags = src.tags()
            if (src.descriptions != (band,) or tags["acquisition_date"] != record["date"]
                    or tags["product_ids"] != ",".join(record["product_ids"])):
                raise ValueError(f"Incorrect metadata for {path.name}")
            arrays[name] = src.read(1)
    if not np.array_equal(np.isfinite(arrays["ndvi"]), arrays["mask"] == 0):
        raise ValueError("NDVI and quality mask disagree.")
    return arrays["ndvi"]


def aggregate(fields, records, grid, thresholds):
    indices = interior_indices(fields, grid)
    rows = []
    for record in records:
        date = record["date"]
        image = read_ndvi(record, grid)
        passed = 0
        for field in fields.itertuples():
            stats = pixel_stats(image.flat[indices[field.field_id]], thresholds)
            rows.append({
                "field_id": field.field_id, "acquisition_date": pd.Timestamp(date),
                "product_ids": record["product_ids"], "crop_class": field.crop_class,
                "area_ha": field.area_ha, "corn_fraction": field.corn_fraction, **stats,
            })
            passed += stats["quality_pass"]
        print(f"{date}: {passed} passed, {len(fields) - passed} rejected")
    return pd.DataFrame(rows)


def composites(observations, start, end):
    """Include empty periods and clip the final inclusive end to the season."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    data = observations.copy()
    dates = pd.to_datetime(data.acquisition_date).dt.normalize()
    if not dates.between(start, end).all():
        raise ValueError("Acquisition outside season.")
    data["acquisition_date"] = dates
    if data.duplicated(["field_id", "acquisition_date"]).any():
        raise ValueError("Duplicate field/date after catalog selection.")
    data["period_start"] = start + pd.to_timedelta((dates - start).dt.days // 10 * 10, unit="D")
    data["usable"] = data.ndvi_median.where(data.quality_pass)
    keys = ["field_id", "period_start"]
    periods = pd.date_range(start, end, freq="10D")
    index = pd.MultiIndex.from_product([data.field_id.unique(), periods], names=keys)
    result = data.groupby(keys).agg(
        ndvi_median=("usable", "median"), valid_observations=("usable", "count"),
        observations=("quality_pass", "size"), mean_valid_fraction=("valid_fraction", "mean"),
        max_valid_fraction=("valid_fraction", "max"),
    ).reindex(index).reset_index()
    for col in ("observations", "valid_observations"):
        result[col] = result[col].fillna(0).astype(int)
    result.insert(2, "period_end", (result.period_start + pd.Timedelta(days=9)).clip(upper=end))
    return result


def check_selection(catalog, manifest, season):
    """Prevent partial runs or obsolete same-day products from replacing season tables."""
    selected = catalog[catalog.selected & catalog.date.between(season["start"], season["end"])]
    if selected.empty or selected.date.duplicated().any():
        raise ValueError("Expected one selected product per acquisition date.")
    dates = downloaded_dates(manifest, season)
    if set(dates) != set(selected.date):
        raise ValueError(f"Catalog and downloads differ on {sorted(set(dates) ^ set(selected.date))}. "
                         "Check the season catalog and resume src.download_imagery --season.")
    for row in selected.itertuples():
        if manifest["observations"][row.date]["product_ids"] != [row.product_id]:
            raise ValueError(f"Wrong product for {row.date}. Resume src.download_imagery --season.")
    return dates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use pilot fields and analysis_dates.")
    args = parser.parse_args(argv)
    project = read_project()
    fields = gpd.read_file(PROCESSED / "fields.gpkg", layer="interior")
    manifest = load_manifest()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    season = project["season"]
    if args.pilot:
        fields = fields[fields.is_pilot]
        dates = project["analysis_dates"]
    else:
        dates = check_selection(pd.read_parquet(CATALOG_TABLE), manifest, season)
    if not dates:
        raise SystemExit("No downloaded acquisitions in season.")
    inventory_hash = sha256(PROCESSED / "fields.gpkg")
    for date in dates:
        source = manifest["observations"].get(date, {})
        if (date not in summary or summary[date]["date"] != date or source.get("status") != "ok"
                or summary[date].get("processing_key") != processing_key(source, project, inventory_hash)
                or summary[date]["product_ids"] != source["product_ids"]):
            raise SystemExit(f"Missing or stale NDVI for {date}. Run src.process_ndvi.")
    observations = aggregate(fields, [summary[d] for d in dates], Grid(**manifest["grid"]),
                             project["thresholds"])
    series = composites(observations, **season)
    output = PROCESSED / "pilot" if args.pilot else PROCESSED
    output.mkdir(exist_ok=True)
    observations.to_parquet(output / "field_observations.parquet", index=False)
    series.to_parquet(output / "field_timeseries.parquet", index=False)
    print(f"{len(observations)} field/dates, {len(series)} field/periods in {output}")


if __name__ == "__main__":
    main()
