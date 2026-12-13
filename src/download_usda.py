"""Download public USDA CSB and CDL subsets for the configured pilot AOI."""

import json
import math

import geopandas as gpd
import numpy as np
import requests
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds

from src.field_selection import CDL, CSB, RAW, ROOT, read_project

PDI = "https://pdi.scinet.usda.gov"
CSB_QUERY = f"{PDI}/hosting/rest/services/Hosted/Crop_Sequence_Boundaries_2025/FeatureServer/0/query"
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
    return {"type": "FeatureCollection", "features": features}


def download_cdl(session, bounds):
    result = request_json(
        session, f"{CDL_SERVICE}/query", where="Year = 2025", returnGeometry="false",
        outFields="OBJECTID,Name,Year,LowPS",
    )
    items = [entry["attributes"] for entry in result["features"]]
    tile, = (item for item in items if item["Name"] == "2025_10m_cdls" and item["LowPS"] == 10)
    raster_id = tile["OBJECTID"]
    info = request_json(session, f"{CDL_SERVICE}/{raster_id}/info")
    origin = info["origin"]
    epsg = origin["spatialReference"]["wkid"]
    if (info["pixelSizeX"], info["pixelSizeY"]) != (10, 10) or epsg != 5070:
        raise ValueError("Unexpected 2025 CDL input grid.")

    left, bottom, right, top = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bounds)
    # Snap to the native grid and retain context for boundary inspections at the AOI edge.
    left = origin["x"] + 10 * (math.floor((left - origin["x"]) / 10) - 10)
    bottom = origin["y"] + 10 * (math.floor((bottom - origin["y"]) / 10) - 10)
    right = origin["x"] + 10 * (math.ceil((right - origin["x"]) / 10) + 10)
    top = origin["y"] + 10 * (math.ceil((top - origin["y"]) / 10) + 10)
    width, height = round((right - left) / 10), round((top - bottom) / 10)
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
            or raster.res != (10, 10) or (raster.width, raster.height) != (width, height)
            or not np.allclose(raster.bounds, (left, bottom, right, top), rtol=0, atol=1e-6)
        ):
            raise ValueError("USDA export does not match the requested 10 m CDL grid.")
        if not np.any(raster.read(1, masked=True).filled(0) == 1):
            raise ValueError("USDA export has no valid class-1 corn pixels in the study area.")
    return response.content


def main():
    study = read_project()["study_area"]
    aoi = gpd.read_file(ROOT / study["aoi_file"]).to_crs(4326)
    bounds = aoi.total_bounds
    with requests.Session() as session:
        csb = download_csb(session, bounds)
        cdl = download_cdl(session, bounds)

    RAW.mkdir(parents=True, exist_ok=True)
    for destination, contents in ((CSB, json.dumps(csb).encode("utf-8")), (CDL, cdl)):
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(contents)
        temporary.replace(destination)
    print(f"Downloaded {len(csb['features'])} USDA CSB polygons and a 10 m CDL GeoTIFF.")


if __name__ == "__main__":
    main()
