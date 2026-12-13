"""Verify a downloaded Sentinel-2 observation and plot it with the field boundaries."""

from __future__ import annotations

import argparse

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.features import geometry_mask

from src.download_imagery import MANIFEST, QUALITY_BANDS, REFLECTANCE_BANDS, load_manifest
from src.field_selection import PROCESSED, RESULTS, ROOT, read_project

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

REFLECTANCE_RANGE = (0.0, 1.2)
MAX_OUT_OF_RANGE_SHARE = 1e-4
MIN_VEGETATION_NDVI = 0.3

# ESA Sentinel-2 L2A scene classification legend and conventional display colours.
SCL_CLASSES = {
    0: ("No data", "#000000"), 1: ("Saturated / defective", "#ff0000"),
    2: ("Dark area pixels", "#2f2f2f"), 3: ("Cloud shadows", "#643200"),
    4: ("Vegetation", "#00a000"), 5: ("Not vegetated", "#ffe65a"), 6: ("Water", "#0000ff"),
    7: ("Unclassified", "#808080"), 8: ("Cloud medium prob.", "#c0c0c0"),
    9: ("Cloud high prob.", "#ffffff"), 10: ("Thin cirrus", "#64c8ff"), 11: ("Snow / ice", "#ff96ff"),
}


def open_observation(date, manifest=None):
    manifest = manifest or load_manifest()
    entry = manifest["observations"].get(date)
    if not entry or entry.get("status") != "ok":
        raise SystemExit(f"No successful download for {date} in {MANIFEST.name}.")
    return entry, {name: ROOT / item["path"] for name, item in entry["files"].items()}


def verify(entry, paths, grid):
    """Independent checks of the saved GeoTIFFs. Returns a list of failures (empty = pass)."""
    failures = []
    expected = {"reflectance": (REFLECTANCE_BANDS, "float32"), "quality": (QUALITY_BANDS, "uint8")}
    arrays = {}
    for name, (bands, dtype) in expected.items():
        with rasterio.open(paths[name]) as src:
            if src.crs.to_string() != grid["crs"]:
                failures.append(f"{name}: CRS {src.crs}")
            if src.res != (grid["resolution"], grid["resolution"]):
                failures.append(f"{name}: resolution {src.res}")
            if (src.width, src.height) != (grid["width"], grid["height"]):
                failures.append(f"{name}: size {src.width} x {src.height}")
            if (src.transform.c, src.transform.f) != (grid["left"], grid["top"]):
                failures.append(f"{name}: origin {src.transform.c}, {src.transform.f}")
            if src.descriptions != bands or set(src.dtypes) != {dtype}:
                failures.append(f"{name}: bands {src.descriptions} {src.dtypes}")
            if src.tags().get("product_ids") != ",".join(entry["product_ids"]):
                failures.append(f"{name}: product tag {src.tags().get('product_ids')}")
            arrays[name] = src.read()

    reflectance, (scl, data_mask) = arrays["reflectance"], arrays["quality"]
    valid = data_mask == 1
    if not set(np.unique(data_mask)) <= {0, 1}:
        failures.append(f"dataMask values {np.unique(data_mask)}")
    if not set(np.unique(scl[valid])) <= set(range(1, 12)):
        failures.append(f"SCL values {np.unique(scl[valid])}")
    if (scl[~valid] != 0).any():
        failures.append("SCL set where dataMask is 0")
    if not np.isfinite(reflectance[:, valid]).all():
        failures.append("non-finite reflectance on valid pixels")
    if not np.isnan(reflectance[:, ~valid]).all():
        failures.append("finite reflectance on no-data pixels")
    # Isolated bright pixels (cloud edges, specular roofs) can exceed 1; flag only more than a trace.
    outside = valid & ((reflectance < REFLECTANCE_RANGE[0]) | (reflectance > REFLECTANCE_RANGE[1])).any(0)
    if valid.any() and outside.sum() / valid.sum() > MAX_OUT_OF_RANGE_SHARE:
        failures.append(f"{outside.sum()} valid pixels outside reflectance {REFLECTANCE_RANGE}")
    return failures, arrays


def _band_stats(reflectance, where):
    blue, green, red, nir = (band[where] for band in reflectance)
    if not where.any():
        return {"pixels": 0, "median": {}, "median_ndvi": float("nan"),
                "share_green_over_red": float("nan")}
    ndvi = (nir - red) / (nir + red)
    return {
        "pixels": int(where.sum()),
        "median": {b: float(np.median(v)) for b, v in zip(REFLECTANCE_BANDS, (blue, green, red, nir))},
        "median_ndvi": float(np.nanmedian(ndvi)),
        "share_green_over_red": float((green > red).mean()),
    }


def band_order_check(reflectance, scl, fields, transform):
    """Band order sanity in any season, plus descriptive statistics for the corn fields.

    ``scene_vegetation`` uses every SCL 4 (vegetation) pixel in the scene, where NIR (B08)
    exceeds red (B04) whatever the crop calendar, so swapped bands give low or negative NDVI.
    ``corn_interiors`` describes clear vegetation inside the field interiors and depends on
    crop stage, so it is reported but not tested.
    """
    vegetation = scl == 4
    inside = geometry_mask(fields.geometry, scl.shape, transform, invert=True)
    return {
        "scene_vegetation": _band_stats(reflectance, vegetation),
        "corn_interiors": _band_stats(reflectance, inside & vegetation),
    }


def stretch(band, low=2, high=98):
    lo, hi = np.nanpercentile(band, [low, high])
    return np.clip((band - lo) / (hi - lo), 0, 1)


def plot(entry, arrays, grid, fields, interiors, path):
    reflectance, scl = arrays["reflectance"], arrays["quality"][0]
    left, top, res = grid["left"], grid["top"], grid["resolution"]
    extent = (left, left + grid["width"] * res, top - grid["height"] * res, top)
    rgb = np.dstack([stretch(reflectance[i]) for i in (2, 1, 0)])

    pilots = fields[fields.is_pilot]
    zoom = pilots.iloc[[0]].total_bounds + np.array([-150, -150, 150, 150])

    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), layout="constrained")
    present = sorted(int(v) for v in np.unique(scl))
    cmap = ListedColormap([SCL_CLASSES[k][1] for k in range(12)])
    norm = BoundaryNorm(np.arange(-0.5, 12.5), 12)
    panels = [
        ("True colour (B04, B03, B02)", dict(X=rgb)),
        ("Red (B04) reflectance", dict(X=reflectance[2], cmap="Reds_r", vmin=0, vmax=0.15)),
        ("NIR (B08) reflectance", dict(X=reflectance[3], cmap="Greys_r", vmin=0, vmax=0.6)),
        ("Scene classification (SCL)", dict(X=scl, cmap=cmap, norm=norm)),
    ]
    for axis, (title, kwargs) in zip(axes.flat, panels):
        image = axis.imshow(kwargs.pop("X"), extent=extent, interpolation="nearest", **kwargs)
        fields.boundary.plot(ax=axis, color="#00e5ff" if "colour" in title else "#1f3a93",
                             linewidth=0.6)
        pilots.boundary.plot(ax=axis, color="#ff2fa8", linewidth=1.4)
        axis.set_title(title)
        axis.set_axis_off()
        if title.startswith(("Red", "NIR")):
            fig.colorbar(image, ax=axis, shrink=0.7)
    axes.flat[3].legend(
        handles=[Patch(facecolor=SCL_CLASSES[k][1], edgecolor="#444", label=f"{k} {SCL_CLASSES[k][0]}")
                 for k in present],
        loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False,
    )

    pilot = pilots.iloc[0]
    for axis, (title, image_kwargs) in zip(axes.flat[4:], [
        (f"Pilot {pilot.sample_rank} true colour, 10 m pixels", dict(X=rgb)),
        (f"Pilot {pilot.sample_rank} NIR (B08)", dict(X=reflectance[3], cmap="Greys_r",
                                                       vmin=0, vmax=0.6)),
    ]):
        axis.imshow(image_kwargs.pop("X"), extent=extent, interpolation="nearest", **image_kwargs)
        fields.boundary.plot(ax=axis, color="#00e5ff", linewidth=1.2)
        interiors.boundary.plot(ax=axis, color="#ff2fa8", linewidth=1.2, linestyle="--")
        axis.set_xlim(zoom[0], zoom[2])
        axis.set_ylim(zoom[1], zoom[3])
        axis.set_title(title)
        axis.set_axis_off()

    fig.suptitle(
        f"Sentinel-2 L2A {entry['date']} | {entry['tile_id']} {entry['relative_orbit']} "
        f"{entry['platform']} | scene cloud {entry['scene_cloud_cover']:.2f}% | "
        f"cyan/blue: CSB fields, magenta: pilot fields (dashed: 10 m inset)"
    )
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv=None):
    project = read_project()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=project["imagery"]["pilot_date"])
    args = parser.parse_args(argv)

    manifest = load_manifest()
    entry, paths = open_observation(args.date, manifest)
    grid = entry["grid"]
    failures, arrays = verify(entry, paths, grid)
    fields = gpd.read_file(PROCESSED / "fields.gpkg", layer="original").to_crs(grid["crs"])
    interiors = gpd.read_file(PROCESSED / "fields.gpkg", layer="interior").to_crs(grid["crs"])
    with rasterio.open(paths["quality"]) as src:
        transform = src.transform
    bands = band_order_check(arrays["reflectance"], arrays["quality"][0], interiors, transform)
    if not bands["scene_vegetation"]["median_ndvi"] >= MIN_VEGETATION_NDVI:
        failures.append(f"band order suspicious: {bands['scene_vegetation']}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"s2_{args.date.replace('-', '')}_qa.png"
    plot(entry, arrays, grid, fields, interiors, out)

    print(f"{args.date}: {grid['width']} x {grid['height']} px, {grid['crs']}, "
          f"{grid['resolution']:.0f} m, origin ({grid['left']:.0f}, {grid['top']:.0f})")
    for name, stats in bands.items():
        print(f"{name}: {stats['pixels']} SCL-4 pixels, median NDVI {stats['median_ndvi']:.3f}, "
              f"green > red on {stats['share_green_over_red']:.1%}, band medians "
              f"{ {k: round(v, 4) for k, v in stats['median'].items()} }")
    print("Checks:", "PASS" if not failures else f"FAIL {failures}")
    print(f"Saved {out.relative_to(ROOT)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
