"""Download Sentinel-2 L2A observations on the fixed AOI grid with the Process API.

Each selected acquisition produces two GeoTIFFs under data/raw/sentinel2/:

* ``S2L2A_<date>_<tile>_<orbit>_reflectance.tif``: FLOAT32 B02, B03, B04, B08 surface
  reflectance (0-1, harmonized across processing baselines).
* ``S2L2A_<date>_<tile>_<orbit>_quality.tif``: UINT8 SCL and dataMask.

A JSON manifest records every request, its result and the files' checksums, so unchanged
files are never fetched twice.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import tarfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.transform import from_origin

from src.catalog import CATALOG_TABLE
from src.field_selection import ROOT, read_project
from src.sentinelhub_api import PROCESS_URL, QuotaError, post_with_retries

OUTPUT_DIR = ROOT / "data/raw/sentinel2"
MANIFEST = OUTPUT_DIR / "manifest.json"
REFLECTANCE_BANDS = ("B02", "B03", "B04", "B08")
QUALITY_BANDS = ("SCL", "dataMask")
MAX_PIXELS_PER_SIDE = 2500  # Process API output limit

EVALSCRIPT_TEMPLATE = """//VERSION=3
const PRODUCT_IDS = __PRODUCT_IDS__;

function setup() {
  return {
    input: [{bands: ["B02", "B03", "B04", "B08", "SCL", "dataMask"]}],
    output: [
      {id: "reflectance", bands: 4, sampleType: "FLOAT32"},
      {id: "quality", bands: 2, sampleType: "UINT8"}
    ],
    mosaicking: "TILE"
  };
}

// Keep only granules of the selected product, so neighbouring passes cannot leak in.
function preProcessScenes(collections) {
  collections.scenes.tiles = collections.scenes.tiles.filter(
    tile => PRODUCT_IDS.includes(tile.productId)
  );
  return collections;
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
  outputMetadata.userData = {
    tiles: scenes.tiles.map(tile => ({
      productId: tile.productId, date: tile.date, cloudCoverage: tile.cloudCoverage
    })),
    normalizationFactor: inputMetadata.normalizationFactor,
    serviceVersion: inputMetadata.serviceVersion
  };
}

// Optical bands arrive in the default REFLECTANCE units (0-1).
function evaluatePixel(samples) {
  for (const s of samples) {
    if (s.dataMask === 1) {
      return {reflectance: [s.B02, s.B03, s.B04, s.B08], quality: [s.SCL, 1]};
    }
  }
  return {reflectance: [NaN, NaN, NaN, NaN], quality: [0, 0]};
}
"""


@dataclass(frozen=True)
class Grid:
    crs: str
    left: float
    top: float
    resolution: float
    width: int
    height: int

    @property
    def bounds(self):
        return (
            self.left, self.top - self.height * self.resolution,
            self.left + self.width * self.resolution, self.top,
        )

    @property
    def transform(self):
        return from_origin(self.left, self.top, self.resolution, self.resolution)


def analysis_grid(aoi_wgs84, crs, resolution, snap, margin):
    """Snap the AOI bounds plus a margin outward to multiples of ``snap`` in ``crs``."""
    if snap % resolution:
        raise ValueError("grid_snap_m must be a multiple of resolution_m.")
    left, bottom, right, top = gpd.GeoSeries([aoi_wgs84], crs=4326).to_crs(crs).total_bounds
    left = math.floor((left - margin) / snap) * snap
    bottom = math.floor((bottom - margin) / snap) * snap
    right = math.ceil((right + margin) / snap) * snap
    top = math.ceil((top + margin) / snap) * snap
    width, height = round((right - left) / resolution), round((top - bottom) / resolution)
    if max(width, height) > MAX_PIXELS_PER_SIDE:
        raise ValueError(f"Grid {width} x {height} exceeds one Process API request; tile it.")
    return Grid(crs, float(left), float(top), float(resolution), width, height)


def evalscript(product_ids):
    return EVALSCRIPT_TEMPLATE.replace("__PRODUCT_IDS__", json.dumps(sorted(product_ids)))


def process_request(grid, product_ids, sensing_time, window_minutes, collection):
    """Build a Process API body restricted to one acquisition on the fixed grid."""
    half = timedelta(minutes=window_minutes)
    as_text = lambda moment: moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    epsg = grid.crs.split(":")[1]
    return {
        "input": {
            "bounds": {
                "bbox": list(grid.bounds),
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"},
            },
            "data": [{
                "type": collection,
                "dataFilter": {"timeRange": {
                    "from": as_text(sensing_time - half), "to": as_text(sensing_time + half),
                }},
                # Grid is aligned to the native 10/20 m pixels, so nearest neighbour copies
                # reflectance unchanged and keeps SCL and dataMask categorical.
                "processing": {
                    "upsampling": "NEAREST", "downsampling": "NEAREST", "harmonizeValues": True,
                },
            }],
        },
        "output": {
            "width": grid.width,
            "height": grid.height,
            "responses": [
                {"identifier": "reflectance", "format": {"type": "image/tiff"}},
                {"identifier": "quality", "format": {"type": "image/tiff"}},
                {"identifier": "userdata", "format": {"type": "application/json"}},
            ],
        },
        "evalscript": evalscript(product_ids),
    }


def request_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tar(content):
    with tarfile.open(fileobj=io.BytesIO(content)) as archive:
        members = {Path(m.name).name: archive.extractfile(m).read() for m in archive.getmembers()}
    expected = {"reflectance.tif", "quality.tif", "userdata.json"}
    if set(members) != expected:
        raise ValueError(f"Process API returned {sorted(members)}, expected {sorted(expected)}.")
    return members


def check_scenes(userdata, product_ids):
    """Fail unless the response was built from exactly the requested product(s)."""
    used = {tile["productId"] for tile in userdata.get("tiles", [])}
    if not used:
        raise ValueError("No Sentinel-2 granules matched the request window.")
    if used - set(product_ids):
        raise ValueError(f"Unexpected products in response: {sorted(used - set(product_ids))}")
    return sorted(used)


def write_raster(content, path, grid, descriptions, dtype, tags):
    """Verify the returned GeoTIFF against the grid, then save it with band metadata."""
    with rasterio.MemoryFile(content) as memory, memory.open() as source:
        problems = []
        if source.crs.to_string() != grid.crs:
            problems.append(f"CRS {source.crs}")
        if (source.width, source.height) != (grid.width, grid.height):
            problems.append(f"size {source.width} x {source.height}")
        if not source.transform.almost_equals(grid.transform):
            problems.append(f"transform {tuple(source.transform)[:6]}")
        if source.count != len(descriptions) or set(source.dtypes) != {dtype}:
            problems.append(f"bands {source.count} {source.dtypes}")
        if problems:
            raise ValueError(f"{path.name} does not match the analysis grid: {problems}")
        data = source.read()
        profile = source.profile

    profile.update(driver="GTiff", compress="deflate", tiled=True, blockxsize=256,
                   blockysize=256, nodata=np.nan if dtype == "float32" else None)
    if dtype == "float32":
        profile["predictor"] = 3
    temporary = path.with_suffix(".part")
    with rasterio.open(temporary, "w", **profile) as target:
        target.write(data)
        target.descriptions = descriptions
        target.update_tags(**tags)
        for index, name in enumerate(descriptions, start=1):
            target.update_tags(index, band=name)
    temporary.replace(path)
    return data


def summarize(reflectance, quality):
    valid = quality[1] == 1
    finite = np.isfinite(reflectance).all(axis=0)
    scl, counts = np.unique(quality[0][valid], return_counts=True)
    return {
        "valid_fraction": float(valid.mean()),
        "valid_pixels_with_nonfinite_reflectance": int((valid & ~finite).sum()),
        "reflectance_min": [float(np.nanmin(b[valid])) if valid.any() else None for b in reflectance],
        "reflectance_max": [float(np.nanmax(b[valid])) if valid.any() else None for b in reflectance],
        "scl_counts": {int(k): int(v) for k, v in zip(scl, counts)},
    }


def load_manifest(path=MANIFEST):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {"observations": {}}


def save_manifest(manifest, path=MANIFEST):
    temporary = Path(path).with_suffix(".part")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def cached(entry, body_hash, root=ROOT):
    """True when a previous identical request succeeded and its files are unchanged."""
    if not entry or entry.get("status") != "ok" or entry.get("request_sha256") != body_hash:
        return False
    for item in entry["files"].values():
        path = root / item["path"]
        if not path.exists() or sha256(path) != item["sha256"]:
            return False
    return True


def download_observation(session, auth, observation, grid, project, manifest,
                         output_dir=OUTPUT_DIR, root=ROOT, force=False):
    """Fetch one selected catalog row unless an identical verified copy exists."""
    imagery = project["imagery"]
    date = observation["date"]
    product_ids = [observation["product_id"]]
    sensing_time = pd.Timestamp(observation["datetime"]).to_pydatetime()
    body = process_request(grid, product_ids, sensing_time,
                           imagery["acquisition_window_minutes"], imagery["collection"])
    body_hash = request_hash(body)
    entry = manifest["observations"].get(date)
    if not force and cached(entry, body_hash, root):
        return entry, False

    stem = f"S2L2A_{date.replace('-', '')}_{observation['tile_id']}_{observation['relative_orbit']}"
    paths = {
        "reflectance": output_dir / f"{stem}_reflectance.tif",
        "quality": output_dir / f"{stem}_quality.tif",
    }
    entry = {
        "date": date,
        "product_ids": product_ids,
        "alternative_product_ids": list(observation.get("alternative_product_ids", [])),
        "sensing_time": sensing_time.isoformat(),
        "platform": observation.get("platform"),
        "tile_id": observation["tile_id"],
        "relative_orbit": observation["relative_orbit"],
        "scene_cloud_cover": observation.get("scene_cloud_cover"),
        "grid": asdict(grid),
        "request": {k: v for k, v in body.items() if k != "evalscript"},
        "request_sha256": body_hash,
        "requested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "failed",
    }
    manifest["observations"][date] = entry
    try:
        response = post_with_retries(session, auth, PROCESS_URL, body, accept="application/tar")
        spent = response.headers.get("x-processingunits-spent")
        entry["processing_units"] = float(spent) if spent is not None else None
        members = read_tar(response.content)
        userdata = json.loads(members["userdata.json"])
        entry["granules_used"] = check_scenes(userdata, product_ids)
        entry["service"] = {k: userdata.get(k) for k in ("normalizationFactor", "serviceVersion")}
        tags = {
            "acquisition_date": date, "sensing_time": entry["sensing_time"],
            "product_ids": ",".join(product_ids), "tile_id": observation["tile_id"],
            "relative_orbit": observation["relative_orbit"], "collection": imagery["collection"],
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        reflectance = write_raster(
            members["reflectance.tif"], paths["reflectance"], grid, REFLECTANCE_BANDS, "float32",
            {**tags, "units": "surface reflectance (0-1), harmonized", "nodata": "NaN"},
        )
        quality = write_raster(
            members["quality.tif"], paths["quality"], grid, QUALITY_BANDS, "uint8",
            {**tags, "SCL": "Sentinel-2 scene classification", "dataMask": "1 = data, 0 = none"},
        )
        entry["summary"] = summarize(reflectance, quality)
        entry["files"] = {
            name: {"path": path.relative_to(root).as_posix(), "sha256": sha256(path),
                   "bands": list(REFLECTANCE_BANDS if name == "reflectance" else QUALITY_BANDS)}
            for name, path in paths.items()
        }
        entry["status"] = "ok"
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        entry["completed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return entry, True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download Sentinel-2 L2A observations.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--season", action="store_true", help="All selected dates in season.")
    selection.add_argument("--date", action="append",
                           help="Acquisition date (repeatable). Default: the configured pilot date.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached.")
    args = parser.parse_args(argv)

    from src.auth import SentinelHubAuth
    from src.catalog import aoi_geometry

    project = read_project()
    imagery = project["imagery"]
    if not CATALOG_TABLE.exists():
        raise SystemExit("Run `python -m src.catalog` first.")
    catalog = pd.read_parquet(CATALOG_TABLE)
    selected = catalog[catalog.selected].set_index("date")
    if not selected.index.is_unique:
        raise SystemExit("Duplicate selected dates in catalog.")
    dates = args.date or [imagery["pilot_date"]]
    if args.season:
        season = project["season"]
        dates = sorted(d for d in selected.index if season["start"] <= d <= season["end"])
        if not dates:
            raise SystemExit("No selected dates in season.")
    missing = [date for date in dates if date not in selected.index]
    if missing:
        raise SystemExit(f"No selected acquisition on {missing}; see {CATALOG_TABLE.name}.")

    grid = analysis_grid(aoi_geometry(project), imagery["grid_crs"], imagery["resolution_m"],
                         imagery["grid_snap_m"], imagery["grid_margin_m"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest["grid"] = asdict(grid)
    auth = SentinelHubAuth()
    failures = []
    with requests.Session() as session:
        for date in dates:
            observation = {"date": date, **selected.loc[date].to_dict()}
            try:
                entry, fetched = download_observation(
                    session, auth, observation, grid, project, manifest, force=args.force)
            except QuotaError as exc:
                raise SystemExit(f"Stopping: {exc}") from exc
            except Exception as exc:
                print(f"{date}: FAILED {exc}")
                failures.append(date)
                if len(failures) >= 3:
                    raise SystemExit(f"Stopping after failures on {failures}") from exc
                continue
            finally:
                save_manifest(manifest)
            if fetched:
                print(f"{date}: downloaded {entry['granules_used']} "
                      f"({entry['processing_units'] or 0:.2f} PU, "
                      f"{entry['summary']['valid_fraction']:.1%} valid)")
            else:
                print(f"{date}: cached, unchanged")
    total = sum(e.get("processing_units") or 0 for e in manifest["observations"].values())
    print(f"Manifest: {MANIFEST.relative_to(ROOT)} | processing units recorded: {total:.2f}")
    if failures:
        raise SystemExit(f"Failed dates: {failures}")


if __name__ == "__main__":
    main()
