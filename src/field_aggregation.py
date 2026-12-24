"""Summarize NDVI by field and build season-anchored ten-day composites."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from src.catalog import CATALOG_TABLE
from src.download_imagery import Grid, load_manifest, sha256
from src.field_selection import PROCESSED, ROOT, inventory_hash, read_project
from src.process_ndvi import (
    CODE_FILES, SUMMARY, code_version, downloaded_dates, field_pixels, processing_key,
)


TABLES = ("field_observations.parquet", "field_timeseries.parquet")
TABLE_THRESHOLDS = ("minimum_valid_pixel_coverage", "minimum_valid_pixels", "temporal_dip_drop",
                    "temporal_dip_window_days", "haze_excess_max", "haze_reference_ceiling")


def provenance(project, processed):
    """Everything besides the checksummed imagery that determines the two field tables."""
    return {
        "code": code_version([*CODE_FILES, Path(__file__)]),
        "thresholds": {name: project["thresholds"][name] for name in TABLE_THRESHOLDS},
        "settings": {name: project[name] for name in ("season", "crop", "masking", "ndvi")},
        "inventory": inventory_hash(processed / "fields.gpkg"),
    }


def write_tables(observations, series, project, output, processed=None):
    """Bind the composites to the exact observations they were built from."""
    paths = [output / name for name in TABLES]
    made = provenance(project, processed or output)
    observations.attrs = {"provenance": made}
    observations.to_parquet(paths[0], index=False)
    series.attrs = {"provenance": made, "observations_sha256": sha256(paths[0])}
    series.to_parquet(paths[1], index=False)


def load_tables(project, processed):
    """Refuse tables built with other code, settings, fields or observations."""
    paths = [processed / name for name in TABLES]
    if not all(path.exists() for path in paths):
        raise SystemExit("Missing field tables. Run python -m src.field_aggregation.")
    observations, series = (pd.read_parquet(path) for path in paths)
    expected = provenance(project, processed)
    if (any(frame.attrs.get("provenance") != expected for frame in (observations, series))
            or series.attrs.get("observations_sha256") != sha256(paths[0])):
        raise SystemExit("Stale field tables. Run python -m src.process_ndvi --season "
                         "then python -m src.field_aggregation.")
    observations.attrs, series.attrs = {}, {}
    return observations, series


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


def read_blue_red(entry, grid, root=ROOT):
    item = entry["files"]["reflectance"]
    path = root / item["path"]
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    with rasterio.open(path) as src:
        if src.descriptions != ("B02", "B03", "B04", "B08") or src.transform != grid.transform:
            raise ValueError(f"Unexpected bands or grid for {path.name}")
        return src.read(1), src.read(3)


def haze_stats(blue, red):
    """Haze is white, so blue rises with red. Soil is red and keeps B02 - 0.5 * B04 low."""
    index = np.asarray(blue, dtype=float) - 0.5 * np.asarray(red, dtype=float)
    median, p90 = np.percentile(index, [50, 90]) if index.size else (np.nan, np.nan)
    return {"haze_median": median, "haze_p90": p90}


def flag_haze(observations, thresholds):
    """Reject fields much hazier than the clear quarter of passing fields on the same date.

    Rejected rows keep every statistic. The reference is capped because a scene that is hazy
    everywhere has no clear fields to compare with.
    """
    data = observations.copy()
    passing = data.haze_median.where(data.quality_pass.astype(bool))
    reference = passing.groupby(data.acquisition_date).transform(lambda x: x.quantile(0.25))
    reference = reference.clip(upper=thresholds["haze_reference_ceiling"])
    data["haze_excess"] = data.haze_p90 - reference
    data["haze"] = data.haze_excess.gt(thresholds["haze_excess_max"])
    data["quality_pass"] = data.quality_pass.astype(bool) & ~data.haze
    data["rejection_reason"] = [
        "|".join(filter(None, [reason if isinstance(reason, str) else None, "haze" if haze else None])) or None
        for reason, haze in zip(data.rejection_reason, data.haze)]
    data["rejection_reason"] = data.rejection_reason.astype(object).where(data.rejection_reason.notna(), None)
    return data


def aggregate(fields, records, grid, thresholds, sources):
    indices = interior_indices(fields, grid)
    rows = []
    for record in records:
        date = record["date"]
        image = read_ndvi(record, grid)
        blue, red = read_blue_red(sources[date], grid)
        day = []
        for field in fields.itertuples():
            index = indices[field.field_id]
            pixels = image.flat[index]
            clear = index[np.isfinite(pixels)]
            stats = pixel_stats(pixels, thresholds) | haze_stats(blue.flat[clear], red.flat[clear])
            day.append({
                "field_id": field.field_id, "acquisition_date": pd.Timestamp(date),
                "product_ids": record["product_ids"], "crop_class": field.crop_class,
                "area_ha": field.area_ha, "corn_fraction": field.corn_fraction, **stats,
            })
        day = flag_haze(pd.DataFrame(day), thresholds)
        rows.append(day)
        passed = day.quality_pass.sum()
        print(f"{date}: {passed} passed, {len(fields) - passed} rejected ({day.haze.sum()} hazy)")
    return pd.concat(rows, ignore_index=True)


def flag_temporal_dips(observations, thresholds):
    """Flag passing medians that drop sharply below both nearest passing neighbours.

    Masked clouds and haze that SCL misses pull a field median down for a single date, after
    which NDVI recovers. Crop growth or senescence cannot fall and recover by more than
    ``temporal_dip_drop`` within ``temporal_dip_window_days`` on each side, so such dips are
    treated as likely artifacts. Rejected rows are never flagged and are not used as
    neighbours; the first and last passing dates of a field cannot be flagged.
    """
    drop, window = thresholds["temporal_dip_drop"], thresholds["temporal_dip_window_days"]
    flags = pd.Series(False, index=observations.index)
    passing = observations[observations.quality_pass.astype(bool)]
    passing = passing.sort_values(["field_id", "acquisition_date"])
    for _, group in passing.groupby("field_id"):
        dates = pd.to_datetime(group.acquisition_date)
        medians = group.ndvi_median
        before, after = medians.shift(1), medians.shift(-1)
        close = ((dates - dates.shift(1)).dt.days <= window) & \
                ((dates.shift(-1) - dates).dt.days <= window)
        dip = close & (medians < before - drop) & (medians < after - drop)
        flags[group.index[dip.to_numpy()]] = True
    return flags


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
    if "temporal_dip" not in data:
        data["temporal_dip"] = False
    use = data.quality_pass & ~data.temporal_dip
    data["usable"] = data.ndvi_median.where(use)
    data["used_date"] = dates.where(use)
    keys = ["field_id", "period_start"]
    periods = pd.date_range(start, end, freq="10D")
    index = pd.MultiIndex.from_product([data.field_id.unique(), periods], names=keys)
    result = data.groupby(keys).agg(
        ndvi_median=("usable", "median"), valid_observations=("usable", "count"),
        first_image=("used_date", "min"), last_image=("used_date", "max"),
        observations=("quality_pass", "size"), flagged_observations=("temporal_dip", "sum"),
        mean_valid_fraction=("valid_fraction", "mean"),
        max_valid_fraction=("valid_fraction", "max"),
    ).reindex(index).reset_index()
    for col in ("observations", "valid_observations", "flagged_observations"):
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
    if not SUMMARY.exists():
        raise SystemExit("No NDVI summary. Run src.process_ndvi.")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    season = project["season"]
    if args.pilot:
        fields = fields[fields.is_pilot]
        dates = project["analysis_dates"]
    else:
        dates = check_selection(pd.read_parquet(CATALOG_TABLE), manifest, season)
    if not dates:
        raise SystemExit("No downloaded acquisitions in season.")
    inventory = inventory_hash(PROCESSED / "fields.gpkg")
    code_hash = code_version()
    for date in dates:
        source = manifest["observations"].get(date, {})
        if (date not in summary or summary[date]["date"] != date or source.get("status") != "ok"
                or summary[date].get("processing_key") != processing_key(source, project, inventory, code_hash)
                or summary[date]["product_ids"] != source["product_ids"]):
            raise SystemExit(f"Missing or stale NDVI for {date}. Run src.process_ndvi.")
    observations = aggregate(fields, [summary[d] for d in dates], Grid(**manifest["grid"]),
                             project["thresholds"], manifest["observations"])
    observations["temporal_dip"] = flag_temporal_dips(observations, project["thresholds"])
    print(f"{observations.temporal_dip.sum()} passing field/dates flagged as temporal dips")
    series = composites(observations, **season)
    output = PROCESSED / "pilot" if args.pilot else PROCESSED
    output.mkdir(exist_ok=True)
    write_tables(observations, series, project, output, PROCESSED)
    print(f"{len(observations)} field/dates, {len(series)} field/periods in {output}")


if __name__ == "__main__":
    main()
