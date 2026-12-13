"""Mask clouds and compute NDVI for downloaded observations on the fixed grid.

For each date this writes, under data/interim/ndvi/:

* ``NDVI_<date>_<tile>_<orbit>.tif``: FLOAT32 NDVI, NaN where undefined.
* ``MASK_<date>_<tile>_<orbit>.tif``: UINT8 reason code per pixel (0 = valid; see tags).

and records per-date statistics, including a cloud-buffer sensitivity test over the field
interiors, in ``ndvi_summary.json``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask

from src import cloud_masking as cm
from src.download_imagery import load_manifest, sha256
from src.field_selection import PROCESSED, ROOT, read_project
from src.vegetation_indices import compute_ndvi

OUTPUT_DIR = ROOT / "data/interim/ndvi"
SUMMARY = OUTPUT_DIR / "ndvi_summary.json"
SENSITIVITY_BUFFERS = (0, 1, 2, 3)


def read_observation(entry, root=ROOT):
    paths = {name: root / item["path"] for name, item in entry["files"].items()}
    for name, item in entry["files"].items():
        if sha256(paths[name]) != item["sha256"]:
            raise ValueError(f"{paths[name].name} does not match its manifest checksum.")
    with rasterio.open(paths["reflectance"]) as src:
        if src.descriptions != ("B02", "B03", "B04", "B08"):
            raise ValueError(f"Unexpected band order {src.descriptions}")
        red, nir = src.read(3), src.read(4)
        profile = src.profile
    with rasterio.open(paths["quality"]) as src:
        if src.descriptions != ("SCL", "dataMask"):
            raise ValueError(f"Unexpected band order {src.descriptions}")
        scl, data_mask = src.read(1), src.read(2)
    return red, nir, scl, data_mask, profile


def mask_options(project, buffer_pixels=None):
    masking = project["masking"]
    return {
        "valid_scl": tuple(masking["valid_scl"]),
        "obstruction_scl": tuple(masking["obstruction_scl"]),
        "buffer_pixels": masking["cloud_buffer_px"] if buffer_pixels is None else buffer_pixels,
        "reflectance_range": tuple(masking["reflectance_range"]),
    }


def field_pixels(interiors, shape, transform):
    """Pixel-center masks for every interior, plus their union."""
    masks = [geometry_mask([g], shape, transform, invert=True) for g in interiors.geometry]
    return masks, np.logical_or.reduce(masks)


def buffer_sensitivity(red, nir, scl, data_mask, project, masks, union, threshold):
    rows = []
    for pixels in SENSITIVITY_BUFFERS:
        valid = cm.build_mask(scl, data_mask, red, nir, **mask_options(project, pixels)).valid
        per_field = np.array([valid[m].mean() for m in masks])
        rows.append({
            "buffer_px": pixels,
            "scene_valid_fraction": float(valid.mean()),
            "field_valid_fraction": float(valid[union].mean()),
            "fields_meeting_coverage": int((per_field >= threshold).sum()),
        })
    return rows


def process_date(date, entry, project, interiors, output_dir=OUTPUT_DIR, root=ROOT):
    red, nir, scl, data_mask, profile = read_observation(entry, root)
    mask = cm.build_mask(scl, data_mask, red, nir, **mask_options(project))
    result = compute_ndvi(red, nir, mask.valid, project["ndvi"]["min_denominator"])
    reason = mask.reason.copy()
    reason[result.undefined] = cm.NDVI_UNDEFINED

    stem = f"{date.replace('-', '')}_{entry['tile_id']}_{entry['relative_orbit']}"
    ndvi_path = output_dir / f"NDVI_{stem}.tif"
    mask_path = output_dir / f"MASK_{stem}.tif"
    options = mask_options(project)
    tags = {
        "acquisition_date": date,
        "sensing_time": entry["sensing_time"],
        "product_ids": ",".join(entry["product_ids"]),
        "source_reflectance_sha256": entry["files"]["reflectance"]["sha256"],
        "source_quality_sha256": entry["files"]["quality"]["sha256"],
        "valid_scl": ",".join(map(str, options["valid_scl"])),
        "obstruction_scl": ",".join(map(str, options["obstruction_scl"])),
        "cloud_buffer_px": str(options["buffer_pixels"]),
        "reflectance_range": ",".join(map(str, options["reflectance_range"])),
        "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    base = {k: v for k, v in profile.items() if k in ("crs", "transform", "width", "height")}
    output_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ndvi_path, "w", driver="GTiff", count=1, dtype="float32", nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True, **base) as dst:
        dst.write(result.ndvi, 1)
        dst.descriptions = ("NDVI",)
        dst.update_tags(**tags, formula="(B08 - B04) / (B08 + B04)",
                        min_denominator=str(project["ndvi"]["min_denominator"]))
    with rasterio.open(mask_path, "w", driver="GTiff", count=1, dtype="uint8", nodata=None,
                       compress="deflate", tiled=True, **base) as dst:
        dst.write(reason, 1)
        dst.descriptions = ("mask_reason",)
        dst.update_tags(**tags, **{f"code_{k}": v for k, v in cm.REASONS.items()})

    masks, union = field_pixels(interiors.to_crs(profile["crs"]), scl.shape, profile["transform"])
    values = result.ndvi[union & (reason == cm.VALID)]
    threshold = project["thresholds"]["minimum_valid_pixel_coverage"]
    return {
        "date": date,
        "product_ids": entry["product_ids"],
        "files": {
            "ndvi": {"path": ndvi_path.relative_to(root).as_posix(), "sha256": sha256(ndvi_path)},
            "mask": {"path": mask_path.relative_to(root).as_posix(), "sha256": sha256(mask_path)},
        },
        "mask_options": {k: list(v) if isinstance(v, tuple) else v for k, v in options.items()},
        "scene_reasons": {k: v for k, v in _counts(reason).items()},
        "field_reasons": {k: v for k, v in _counts(reason, union).items()},
        "ndvi_flags": result.counts(),
        "field_ndvi": {
            "pixels": int(values.size),
            "median": float(np.median(values)) if values.size else None,
            "p10": float(np.percentile(values, 10)) if values.size else None,
            "p90": float(np.percentile(values, 90)) if values.size else None,
        },
        "scl_in_fields": {int(k): int(v) for k, v in zip(*np.unique(scl[union], return_counts=True))},
        "buffer_sensitivity": buffer_sensitivity(red, nir, scl, data_mask, project, masks, union,
                                                 threshold),
    }


def _counts(reason, where=None):
    codes = reason if where is None else reason[where]
    found = dict(zip(*[x.tolist() for x in np.unique(codes, return_counts=True)]))
    return {name: int(found.get(code, 0)) for code, name in cm.REASONS.items()}


def main(argv=None):
    project = read_project()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", action="append",
                        help="Date to process (repeatable). Default: analysis_dates in config.")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    dates = args.date or project["analysis_dates"]
    interiors = gpd.read_file(PROCESSED / "fields.gpkg", layer="interior")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    failed = []
    for date in dates:
        entry = manifest["observations"].get(date)
        if not entry or entry.get("status") != "ok":
            print(f"{date}: not downloaded; run src.download_imagery --date {date}")
            failed.append(date)
            continue
        record = process_date(date, entry, project, interiors)
        summary[date] = record
        field = record["field_reasons"]
        print(f"{date}: field pixels valid {field['valid'] / sum(field.values()):.2%}, "
              f"median field NDVI {record['field_ndvi']['median']:.3f}, flags {record['ndvi_flags']}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(dict(sorted(summary.items())), indent=2), encoding="utf-8")
    print(f"Saved {SUMMARY.relative_to(ROOT)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
