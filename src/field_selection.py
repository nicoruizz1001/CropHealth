"""Build the local 2025 corn field inventory from USDA polygons and crop pixels."""

import hashlib
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pyogrio
import rasterio
import shapely
import yaml
from rasterio.features import geometry_mask, geometry_window
from shapely.geometry import MultiPolygon, Polygon

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
CDL_NO_DATA_CODES = (0, 81)
RAW = ROOT / "data/raw/usda"
CSB = RAW / "csb_2018_2025.geojson"
CDL = RAW / "cdl_2025_10m.tif"
PROCESSED = ROOT / "data/processed"
# Files directly under results/ are the frozen v1 outputs (tag benchmark-v1). Never write there.
RESULTS = ROOT / "results/v2"


def read_project():
    return yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))["project"]


def inventory_hash(path):
    """Hash field IDs, CRS and geometry. GeoPackage bytes change on every identical rewrite."""
    digest = hashlib.sha256()
    for layer in sorted(pyogrio.list_layers(path)[:, 0]):
        fields = gpd.read_file(path, layer=layer).sort_values("field_id")
        digest.update(f"{layer}|{fields.crs.to_string()}".encode())
        for field_id, wkb in zip(fields.field_id, fields.geometry.normalize().to_wkb()):
            digest.update(str(field_id).encode() + b"|" + wkb)
    return digest.hexdigest()


def polygonal(geometry):
    """Keep polygon pieces when repairing a source geometry yields mixed types."""
    if geometry is None or geometry.is_empty:
        return Polygon()
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return geometry
    if geometry.geom_type == "GeometryCollection":
        parts = [polygonal(part) for part in geometry.geoms]
        return shapely.union_all(parts)
    return Polygon()


def pixel_counts(raster, geometry, crop_class):
    """Count crop, valid and expected pixels using centers on the native CDL grid."""
    window = geometry_window(raster, [geometry], boundless=True)
    pixels = raster.read(1, window=window, boundless=True, masked=True)
    inside = geometry_mask(
        [geometry], pixels.shape, raster.window_transform(window), invert=True
    )
    # The raster mask also captures nodata and off-raster cells.
    valid = inside & ~np.ma.getmaskarray(pixels) & ~np.isin(pixels.data, CDL_NO_DATA_CODES)
    return (
        int(np.count_nonzero(valid & (pixels.data == crop_class))),
        int(np.count_nonzero(valid)),
        int(np.count_nonzero(inside)),
    )


def overlap_pairs(geometries):
    """Return pairs with intersecting interiors, allowing shared boundary edges."""
    pairs = geometries.sindex.query(geometries, predicate="intersects")
    values = geometries.array
    return [
        (left, right)
        for left, right in pairs.T
        if left < right and values[left].relate_pattern(values[right], "2********")
    ]


def select_fields(csb, aoi, raster, project):
    study = project["study_area"]
    thresholds = project["thresholds"]
    crop_class = project["crop"]["cdl_class"]
    analysis_crs = study["analysis_crs"]
    fields = csb.to_crs(analysis_crs)
    fields = fields.assign(geometry=fields.geometry.map(polygonal))
    aoi_geometry = aoi.to_crs(analysis_crs).geometry.union_all()
    fields = fields[~fields.is_empty & fields.geometry.covered_by(aoi_geometry)].copy()
    counts = {"source_features": len(csb), "whole_fields": len(fields)}
    fields["area_ha"] = fields.area / 10_000
    fields = fields[fields.area_ha >= thresholds["minimum_field_area_ha"]]
    fields = fields.sort_values(["csbid", "area_ha", "objectid"], ascending=[True, False, True])
    if fields["csbid"].isna().any() or fields["csbid"].astype(str).str.strip().eq("").any():
        raise ValueError("The USDA CSB source ID is missing on a candidate field.")
    fields = fields.drop_duplicates("csbid")
    fields = fields[~fields.geometry.normalize().duplicated()].copy()
    counts["unique_area_candidates"] = len(fields)

    interiors = fields.geometry.buffer(-thresholds["field_inset_m"])
    fields = fields.loc[~interiors.is_empty].copy()
    interiors = interiors.loc[fields.index]
    raster_interiors = interiors.to_crs(raster.crs)
    pixels = [pixel_counts(raster, geometry, crop_class) for geometry in raster_interiors]
    fields["corn_pixels"], fields["valid_cdl_pixels"], fields["interior_pixels"] = np.array(
        pixels, dtype=int
    ).reshape(-1, 3).T
    fields["corn_fraction"] = fields.corn_pixels / fields.valid_cdl_pixels.replace(0, np.nan)
    fields["cdl_coverage"] = fields.valid_cdl_pixels / fields.interior_pixels.replace(0, np.nan)
    fields = fields[
        (fields.interior_pixels >= thresholds["minimum_interior_pixels"])
        & (fields.corn_fraction >= thresholds["minimum_corn_fraction"])
        & (fields.cdl_coverage >= thresholds["minimum_cdl_coverage"])
    ].copy()
    counts["quality_candidates"] = len(fields)

    # Where interiors overlap, retain larger fields first, breaking ties by source ID.
    fields = fields.sort_values(["area_ha", "csbid"], ascending=[False, True])
    conflicts = {}
    for left, right in overlap_pairs(interiors.loc[fields.index]):
        conflicts.setdefault(right, set()).add(left)
    kept = set()
    for position in range(len(fields)):
        if not conflicts.get(position, set()) & kept:
            kept.add(position)
    fields = fields.iloc[sorted(kept)].sort_values("csbid").copy()
    counts["eligible_nonoverlapping"] = len(fields)
    if fields.empty:
        raise ValueError(f"No fields passed the CDL and geometry filters. {counts}")

    centroids = fields.geometry.centroid
    coords = np.column_stack((centroids.x, centroids.y))
    nearest = np.full(len(fields), np.inf)
    position = np.random.default_rng(project["random_seed"]).integers(len(fields))
    order = []
    for _ in range(min(len(fields), project["field_sample"]["maximum_count"])):
        order.append(position)
        nearest = np.minimum(nearest, np.sum((coords - coords[position]) ** 2, axis=1))
        nearest[order] = -np.inf
        position = int(np.argmax(nearest))

    fields = fields.iloc[order].copy()
    centroids = centroids.loc[fields.index].to_crs(4326)
    fields = fields.rename(columns={"csbid": "source_id"})
    fields["field_id"] = "CSB1825-" + fields["source_id"].astype(str)
    fields["crop_class"] = crop_class
    fields["centroid_lon"] = centroids.x
    fields["centroid_lat"] = centroids.y
    fields["sample_rank"] = np.arange(1, len(fields) + 1)
    fields["is_pilot"] = fields.sample_rank <= project["field_sample"]["pilot_count"]
    columns = [
        "field_id", "source_id", "area_ha", "crop_class", "corn_fraction", "cdl_coverage",
        "corn_pixels", "valid_cdl_pixels", "interior_pixels", "centroid_lon", "centroid_lat",
        "sample_rank", "is_pilot", *(f"cdl{year}" for year in range(2018, 2026)), "geometry",
    ]
    fields = fields[columns].reset_index(drop=True)
    analysis = fields.set_geometry(interiors.loc[centroids.index].reset_index(drop=True))
    counts["selected"] = len(fields)
    counts["pilot"] = int(fields.is_pilot.sum())
    return fields, analysis, counts


def plot_fields(raster, fields, interiors, aoi, crop_class):
    fields = fields.to_crs(raster.crs)
    interiors = interiors.to_crs(raster.crs)
    aoi = aoi.to_crs(raster.crs)
    colors = ["#f4f1e8", "#527e3c", "#f3bd4e", "#cbd4d6"]
    cmap = ListedColormap(colors)

    def panel(axis, subset, inner, bounds, show_aoi=False):
        window = geometry_window(raster, [bounds])
        image = raster.read(1, window=window, masked=True)
        category = np.select(
            [np.ma.getmaskarray(image) | np.isin(image.data, CDL_NO_DATA_CODES), image.data == crop_class,
             image.data == 5],
            [3, 2, 1],
            default=0,
        )
        left, bottom, right, top = raster.window_bounds(window)
        axis.imshow(category, extent=(left, right, bottom, top), cmap=cmap,
                    vmin=0, vmax=3, interpolation="nearest")
        subset.boundary.plot(ax=axis, color="#182736", linewidth=0.8)
        if show_aoi:
            subset[subset.is_pilot].boundary.plot(ax=axis, color="#883165", linewidth=1.5)
            aoi.boundary.plot(ax=axis, color="#425363", linewidth=1)
        else:
            inner.boundary.plot(ax=axis, color="#883165", linestyle="--", linewidth=1.2)
        axis.set_xlim(left, right)
        axis.set_ylim(bottom, top)
        axis.set_axis_off()

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    panel(ax, fields, interiors, aoi.geometry.union_all(), show_aoi=True)
    ax.set_title(f"Ames, Iowa | 2025 CDL and {len(fields)} selected corn fields")
    legend = [Patch(facecolor=color, label=label) for color, label in zip(
        colors, ["Other CDL class", "Soybeans (5)", f"Corn ({crop_class})", "No data"]
    )]
    legend.extend([Patch(facecolor="none", edgecolor="#182736", label="Selected CSB"),
                   Patch(facecolor="none", edgecolor="#883165", label="Pilot CSB")])
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3)
    fig.savefig(RESULTS / "field_selection_map.png", dpi=160)
    plt.close(fig)

    pilots = fields.loc[fields.is_pilot]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, idx in zip(axes.flat, pilots.index):
        field = fields.loc[idx]
        panel(axis, fields.loc[[idx]], interiors.loc[[idx]], field.geometry.buffer(80))
        axis.set_title(f"Pilot {field.sample_rank} | {field.source_id}\n"
                       f"{field.corn_fraction:.1%} corn, {field.cdl_coverage:.1%} coverage")
    axes.flat[-1].legend(handles=legend[:4] + [
        Patch(facecolor="none", edgecolor="#182736", label="Original CSB"),
        Patch(facecolor="none", edgecolor="#883165", linestyle="--", label="10 m inset"),
    ], loc="center")
    fig.suptitle("Pilot boundary alignment | USDA CSB and 2025 CDL")
    fig.savefig(RESULTS / "pilot_field_alignment.png", dpi=160)
    plt.close(fig)


def main():
    project = read_project()
    aoi = gpd.read_file(ROOT / project["study_area"]["aoi_file"])
    csb = gpd.read_file(CSB)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with rasterio.open(CDL) as raster:
        if raster.count != 1 or not np.allclose(raster.res, (10, 10)):
            raise ValueError("Expected one band of USDA crop classes at 10 m resolution.")
        fields, interiors, counts = select_fields(csb, aoi, raster, project)
        plot_fields(raster, fields, interiors, aoi, project["crop"]["cdl_class"])

    fields.to_file(PROCESSED / "fields.gpkg", layer="original", index=False)
    interiors.to_file(PROCESSED / "fields.gpkg", layer="interior", index=False)
    fields.drop(columns="geometry").to_parquet(PROCESSED / "fields.parquet", index=False)
    fields.to_crs(4326).to_file(PROCESSED / "fields.geojson", index=False)
    print(counts)


if __name__ == "__main__":
    main()
