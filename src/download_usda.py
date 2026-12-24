"""Download public USDA CSB and CDL subsets for the configured pilot AOI."""

import json
import math
import re

import geopandas as gpd
import numpy as np
import requests
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds

from src.field_selection import CDL, CDL_RESOLUTION, CSB, RAW, ROOT, SEASON, SUBSTITUTE_CDL, read_project

PDI = "https://pdi.scinet.usda.gov"
# USDA named the 2021 and 2022 releases differently from later ones.
CSB_NAME = f"Crop_Sequence_{'Boundary' if SEASON in (2021, 2022) else 'Boundaries'}_{SEASON}"
CSB_QUERY = f"{PDI}/hosting/rest/services/Hosted/{CSB_NAME}/FeatureServer/0/query"
CDL_SERVICE = f"{PDI}/image/rest/services/CDL_WM/ImageServer"


def request_json(session, url, **params):
    response = session.get(url, params={"f": "json", **params}, timeout=60)
    response.raise_for_status()
    result = response.json()
    if "error" in result:
        raise RuntimeError(f"USDA service error: {result['error']}")
    return result


def download_csb(session, bounds):
    result = request_json(
        session, CSB_QUERY, where="1=1", returnIdsOnly="true",
        geometry=",".join(map(str, bounds)), geometryType="esriGeometryEnvelope", inSR=4326,
    )
    ids = sorted(result.get("objectIds") or [])
    if not ids:
        raise ValueError("No USDA CSB features intersect the AOI.")
    features = []
    for start in range(0, len(ids), 200):
        page = request_json(
            session, CSB_QUERY, f="geojson", outSR=4326, outFields="*",
            objectIds=",".join(map(str, ids[start:start + 200])),
        )
        features.extend(page["features"])
    received = sorted(item["properties"]["objectid"] for item in features)
    if received != ids:
        raise RuntimeError("USDA CSB feature IDs do not match the requested subset.")
    for item in features:
        # The 2022 release calls the crop columns r15 to r22 instead of cdl2015 to cdl2022.
        item["properties"] = {re.sub(r"^r(\d\d)$", r"cdl20\1", k): v for k, v in item["properties"].items()}
    return {"type": "FeatureCollection", "features": features}


def download_cdl(session, bounds):
    size = CDL_RESOLUTION
    result = request_json(
        session, f"{CDL_SERVICE}/query", where=f"Year = {SEASON}", returnGeometry="false",
        outFields="OBJECTID,Name,Year,LowPS",
    )
    items = [entry["attributes"] for entry in result["features"]]
    tile, = (item for item in items if item["Name"] == f"{SEASON}_{size}m_cdls" and item["LowPS"] == size)
    raster_id = tile["OBJECTID"]
    info = request_json(session, f"{CDL_SERVICE}/{raster_id}/info")
    origin = info["origin"]
    epsg = origin["spatialReference"]["wkid"]
    if (info["pixelSizeX"], info["pixelSizeY"]) != (size, size) or epsg != 5070:
        raise ValueError(f"Unexpected {SEASON} CDL input grid.")

    left, bottom, right, top = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bounds)
    # Snap to the native grid and retain context for boundary inspections at the AOI edge.
    left = origin["x"] + size * (math.floor((left - origin["x"]) / size) - 10)
    bottom = origin["y"] + size * (math.floor((bottom - origin["y"]) / size) - 10)
    right = origin["x"] + size * (math.ceil((right - origin["x"]) / size) + 10)
    top = origin["y"] + size * (math.ceil((top - origin["y"]) / size) + 10)
    width, height = round((right - left) / size), round((top - bottom) / size)
    response = session.get(
        f"{CDL_SERVICE}/exportImage",
        params={
            "f": "image", "bbox": f"{left},{bottom},{right},{top}", "bboxSR": epsg,
            "imageSR": epsg, "size": f"{width},{height}", "format": "tiff",
            "pixelType": "U8", "interpolation": "RSP_NearestNeighbor",
            "mosaicRule": json.dumps({
                "mosaicMethod": "esriMosaicLockRaster", "lockRasterIds": [raster_id],
            }),
        },
        timeout=90,
    )
    response.raise_for_status()
    with MemoryFile(response.content) as memory, memory.open() as raster:
        if (
            raster.crs.to_epsg() != epsg or raster.count != 1 or raster.dtypes != ("uint8",)
            or raster.res != (size, size) or (raster.width, raster.height) != (width, height)
            or not np.allclose(raster.bounds, (left, bottom, right, top), rtol=0, atol=1e-6)
        ):
            raise ValueError("USDA export does not match the requested CDL grid.")
        if not np.any(raster.read(1, masked=True).filled(0) == 1):
            raise ValueError("USDA export has no valid class-1 corn pixels in the study area.")
    return response.content


def crop_agreement(raster, csb, year):
    """Share of corn and soybean fields whose center pixel matches USDA's own code for the field."""
    fields = gpd.GeoDataFrame.from_features(csb, crs=4326).to_crs(raster.crs)
    fields = fields[fields[f"cdl{year}"].isin([1, 5]) & (fields.area > 100_000)]
    points = fields.representative_point()
    pixels = np.array([value[0] for value in raster.sample(zip(points.x, points.y))])
    return float((pixels == fields[f"cdl{year}"]).mean()) if len(fields) else 0.0


def main():
    study = read_project()["study_area"]
    aoi = gpd.read_file(ROOT / study["aoi_file"]).to_crs(4326)
    bounds = aoi.total_bounds
    with requests.Session() as session:
        csb = download_csb(session, bounds)
        cdl = download_cdl(session, bounds)
    # In December 2026 the service returned codes 1 and 254 only for every 10 m map.
    with MemoryFile(cdl) as memory, memory.open() as raster:
        agreement = crop_agreement(raster, csb, SEASON)
    downloads = {CSB: json.dumps(csb).encode("utf-8"), CDL: cdl}
    if agreement < 0.7:
        problem = (f"The {SEASON} USDA crop map matches only {agreement:.0%} of USDA field codes. "
                   "The service is returning a faulty map.")
        if SEASON not in SUBSTITUTE_CDL:
            raise SystemExit(f"{problem} Nothing was saved.")
        print(f"{problem} Saved the field boundaries only.")
        downloads.pop(CDL)

    RAW.mkdir(parents=True, exist_ok=True)
    for destination, contents in downloads.items():
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(contents)
        temporary.replace(destination)
    print(f"Downloaded {len(csb['features'])} USDA CSB polygons" + (f" and a {CDL_RESOLUTION} m CDL GeoTIFF." if CDL in downloads else "."))


if __name__ == "__main__":
    main()
