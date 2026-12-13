"""Search the Sentinel-2 L2A catalog over the AOI and choose one acquisition per date."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

from src.field_selection import ROOT, read_project
from src.sentinelhub_api import CATALOG_SEARCH_URL, post_with_retries

CATALOG_TABLE = ROOT / "data/interim/s2_catalog.parquet"
PAGE_LIMIT = 100


def search(session, auth, collection, bbox, start, end, page_limit=PAGE_LIMIT, max_pages=50):
    """Return every catalog feature for the bbox and inclusive date range, following pages."""
    body = {
        "collections": [collection],
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "bbox": [float(value) for value in bbox],
        "limit": page_limit,
    }
    features = []
    for _ in range(max_pages):
        payload = post_with_retries(session, auth, CATALOG_SEARCH_URL, body).json()
        features.extend(payload.get("features", []))
        next_token = payload.get("context", {}).get("next")
        if next_token is None:
            return features
        body = {**body, "next": next_token}
    raise RuntimeError(f"Catalog search exceeded {max_pages} pages; narrow the query.")


def parse_product_id(product_id):
    """Split a SAFE name such as S2C_MSIL2A_20250714T165921_N0511_R069_T15TVG_... ."""
    parts = product_id.removesuffix(".SAFE").split("_")
    if len(parts) != 7 or not parts[1].startswith("MSIL2A"):
        raise ValueError(f"Unexpected Sentinel-2 L2A product ID: {product_id}")
    return {
        "processing_baseline": parts[3],
        "relative_orbit": parts[4],
        "tile_id": parts[5],
    }


def catalog_table(features, aoi_wgs84):
    """One row per catalog product, with AOI coverage measured in an equal-area CRS."""
    aoi = gpd.GeoSeries([aoi_wgs84], crs=4326).to_crs(5070).iloc[0]
    rows = []
    for item in features:
        properties = item["properties"]
        footprint = gpd.GeoSeries([shape(item["geometry"])], crs=4326).to_crs(5070).iloc[0]
        rows.append({
            "product_id": item["id"],
            "datetime": pd.Timestamp(properties["datetime"]),
            "platform": properties.get("platform"),
            "scene_cloud_cover": float(properties.get("eo:cloud_cover", float("nan"))),
            "aoi_coverage": footprint.intersection(aoi).area / aoi.area,
            "native_epsg": properties.get("proj:epsg"),
            **parse_product_id(item["id"]),
            "footprint_wkt": shape(item["geometry"]).wkt,
        })
    columns = [
        "product_id", "datetime", "date", "platform", "relative_orbit", "tile_id",
        "processing_baseline", "scene_cloud_cover", "aoi_coverage", "native_epsg", "footprint_wkt",
    ]
    table = pd.DataFrame(rows, columns=[c for c in columns if c != "date"])
    table["date"] = table["datetime"].dt.strftime("%Y-%m-%d")
    table = table.drop_duplicates("product_id")
    return table[columns].sort_values(["datetime", "product_id"]).reset_index(drop=True)


def select_observations(table, max_scene_cloud_cover, min_aoi_coverage=0.999):
    """Choose at most one product per UTC date and record why every other row was left out.

    Scene cloud cover is only a coarse screen: a cloudy scene can still have clear fields, so
    the limit should stay permissive. Among same-day products, prefer the largest AOI coverage,
    then the lowest scene cloud cover, then the earliest sensing time.
    """
    table = table.copy()
    table["selected"] = False
    table["status"] = ""
    table["alternative_product_ids"] = [[] for _ in range(len(table))]

    table.loc[table.aoi_coverage < min_aoi_coverage, "status"] = "partial_aoi_coverage"
    cloudy = table.scene_cloud_cover > max_scene_cloud_cover
    table.loc[cloudy & table.status.eq(""), "status"] = "scene_cloud_cover"

    eligible = table[table.status.eq("")]
    ranked = eligible.sort_values(
        ["date", "aoi_coverage", "scene_cloud_cover", "datetime", "product_id"],
        ascending=[True, False, True, True, True],
    )
    for _, group in ranked.groupby("date", sort=True):
        chosen = group.index[0]
        table.loc[chosen, ["selected", "status"]] = [True, "selected"]
        others = table.index[(table.date == table.loc[chosen, "date"]) & (table.index != chosen)]
        table.at[chosen, "alternative_product_ids"] = table.loc[others, "product_id"].tolist()
        table.loc[group.index[1:], "status"] = "same_date_duplicate"
    return table


def aoi_geometry(project):
    aoi = gpd.read_file(ROOT / project["study_area"]["aoi_file"]).to_crs(4326)
    return aoi.geometry.union_all()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", help="First date (default: season start)")
    parser.add_argument("--end", help="Last date (default: season end)")
    args = parser.parse_args(argv)

    from src.auth import SentinelHubAuth

    project = read_project()
    imagery = project["imagery"]
    start = args.start or project["season"]["start"]
    end = args.end or project["season"]["end"]
    aoi = aoi_geometry(project)
    with requests.Session() as session:
        features = search(session, SentinelHubAuth(), imagery["collection"], aoi.bounds, start, end)
    table = select_observations(catalog_table(features, aoi), imagery["max_scene_cloud_cover"])

    Path(CATALOG_TABLE).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(CATALOG_TABLE, index=False)
    print(f"{len(table)} products from {start} to {end}; "
          f"{int(table.selected.sum())} dates selected.")
    print(table.status.value_counts().to_string())
    print(f"Saved {CATALOG_TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
