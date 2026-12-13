import io
import json
import tarfile
from datetime import datetime, timezone
from unittest.mock import Mock

import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from src import download_imagery as di

PRODUCT = "S2C_MSIL2A_20250714T165921_N0511_R069_T15TVG_20250714T222410.SAFE"
GRID = di.Grid("EPSG:32615", 446000.0, 4650200.0, 10.0, 4, 3)
PROJECT = {"imagery": {"collection": "sentinel-2-l2a", "acquisition_window_minutes": 3}}
OBSERVATION = {
    "date": "2025-07-14", "product_id": PRODUCT, "datetime": "2025-07-14T17:12:30Z",
    "tile_id": "T15TVG", "relative_orbit": "R069", "platform": "sentinel-2c",
    "scene_cloud_cover": 0.13, "alternative_product_ids": [],
}


def tiff(data, dtype, grid=GRID):
    buffer = io.BytesIO()
    with rasterio.MemoryFile() as memory:
        with memory.open(driver="GTiff", width=grid.width, height=grid.height,
                         count=data.shape[0], dtype=dtype, crs=grid.crs,
                         transform=grid.transform) as dst:
            dst.write(data.astype(dtype))
        buffer.write(memory.read())
    return buffer.getvalue()


def tar_response(products=(PRODUCT,), grid=GRID, pu="0.5"):
    reflectance = np.stack([np.full((3, 4), v, "float32") for v in (0.02, 0.04, 0.05, 0.45)])
    reflectance[:, 0, 0] = np.nan
    quality = np.stack([np.full((3, 4), 4, "uint8"), np.ones((3, 4), "uint8")])
    quality[:, 0, 0] = 0
    members = {
        "reflectance.tif": tiff(reflectance, "float32", grid),
        "quality.tif": tiff(quality, "uint8", grid),
        "userdata.json": json.dumps({
            "tiles": [{"productId": p} for p in products], "normalizationFactor": 1e-4,
            "serviceVersion": "test",
        }).encode(),
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return Mock(status_code=200, ok=True, content=buffer.getvalue(),
                headers={"x-processingunits-spent": pu})


@pytest.fixture
def auth():
    return Mock(get_access_token=Mock(return_value="t"))


def test_analysis_grid_snaps_outward_and_keeps_10m_pixels():
    aoi = box(-93.716, 41.948, -93.564, 42.062)
    grid = di.analysis_grid(aoi, "EPSG:32615", 10, 20, 100)
    left, bottom, right, top = grid.bounds
    assert all(value % 20 == 0 for value in grid.bounds)
    assert (right - left, top - bottom) == (grid.width * 10, grid.height * 10)
    assert left <= 440654 - 100 and right >= 453336 + 100
    assert bottom <= 4644156 - 100 and top >= 4656908 + 100


def test_analysis_grid_rejects_oversized_request():
    with pytest.raises(ValueError, match="tile it"):
        di.analysis_grid(box(-94.5, 41.0, -93.0, 42.5), "EPSG:32615", 10, 20, 0)


def test_process_request_pins_one_acquisition():
    when = datetime(2025, 7, 14, 17, 12, 30, tzinfo=timezone.utc)
    body = di.process_request(GRID, [PRODUCT], when, 3, "sentinel-2-l2a")
    data = body["input"]["data"][0]
    assert data["dataFilter"]["timeRange"] == {
        "from": "2025-07-14T17:09:30Z", "to": "2025-07-14T17:15:30Z",
    }
    assert data["processing"] == {
        "upsampling": "NEAREST", "downsampling": "NEAREST", "harmonizeValues": True,
    }
    assert body["input"]["bounds"]["bbox"] == list(GRID.bounds)
    assert body["input"]["bounds"]["properties"]["crs"].endswith("/32615")
    assert (body["output"]["width"], body["output"]["height"]) == (4, 3)
    assert json.dumps([PRODUCT]) in body["evalscript"]
    assert 'mosaicking: "TILE"' in body["evalscript"]


def test_check_scenes_rejects_foreign_or_missing_products():
    assert di.check_scenes({"tiles": [{"productId": PRODUCT}]}, [PRODUCT]) == [PRODUCT]
    with pytest.raises(ValueError, match="Unexpected"):
        di.check_scenes({"tiles": [{"productId": PRODUCT}, {"productId": "other"}]}, [PRODUCT])
    with pytest.raises(ValueError, match="No Sentinel-2"):
        di.check_scenes({"tiles": []}, [PRODUCT])


def test_download_writes_tagged_rasters_and_manifest(tmp_path, auth):
    session = Mock(post=Mock(return_value=tar_response()))
    manifest = {"observations": {}}
    entry, fetched = di.download_observation(
        session, auth, OBSERVATION, GRID, PROJECT, manifest,
        output_dir=tmp_path / "s2", root=tmp_path,
    )
    assert fetched and entry["status"] == "ok"
    assert entry["granules_used"] == [PRODUCT]
    assert entry["processing_units"] == 0.5
    assert entry["summary"]["valid_fraction"] == pytest.approx(11 / 12)
    assert entry["summary"]["scl_counts"] == {4: 11}
    assert entry["summary"]["valid_pixels_with_nonfinite_reflectance"] == 0

    path = tmp_path / entry["files"]["reflectance"]["path"]
    assert path.name == "S2L2A_20250714_T15TVG_R069_reflectance.tif"
    with rasterio.open(path) as src:
        assert src.descriptions == di.REFLECTANCE_BANDS
        assert src.tags()["product_ids"] == PRODUCT
        assert src.tags(3)["band"] == "B04"
        assert src.transform.almost_equals(GRID.transform)
        assert np.isnan(src.nodata)
    with rasterio.open(tmp_path / entry["files"]["quality"]["path"]) as src:
        assert src.descriptions == di.QUALITY_BANDS
        assert src.dtypes == ("uint8", "uint8")
    assert entry["files"]["reflectance"]["sha256"] == di.sha256(path)


def test_download_is_cached_until_files_or_request_change(tmp_path, auth):
    session = Mock(post=Mock(side_effect=lambda *a, **k: tar_response()))
    manifest = {"observations": {}}
    kwargs = dict(output_dir=tmp_path / "s2", root=tmp_path)
    di.download_observation(session, auth, OBSERVATION, GRID, PROJECT, manifest, **kwargs)
    _, fetched = di.download_observation(session, auth, OBSERVATION, GRID, PROJECT, manifest,
                                         **kwargs)
    assert not fetched and session.post.call_count == 1

    # A corrupted file is detected by checksum and fetched again.
    (tmp_path / manifest["observations"]["2025-07-14"]["files"]["quality"]["path"]).write_bytes(b"x")
    _, fetched = di.download_observation(session, auth, OBSERVATION, GRID, PROJECT, manifest,
                                         **kwargs)
    assert fetched and session.post.call_count == 2

    # A different request (here, a wider time window) is not served from cache.
    wider = {"imagery": {**PROJECT["imagery"], "acquisition_window_minutes": 5}}
    _, fetched = di.download_observation(session, auth, OBSERVATION, GRID, wider, manifest,
                                         **kwargs)
    assert fetched and session.post.call_count == 3


def test_download_records_failure_for_wrong_grid(tmp_path, auth):
    shifted = di.Grid("EPSG:32615", 446010.0, 4650200.0, 10.0, 4, 3)
    session = Mock(post=Mock(return_value=tar_response(grid=shifted)))
    manifest = {"observations": {}}
    with pytest.raises(ValueError, match="analysis grid"):
        di.download_observation(session, auth, OBSERVATION, GRID, PROJECT, manifest,
                                output_dir=tmp_path / "s2", root=tmp_path)
    entry = manifest["observations"]["2025-07-14"]
    assert entry["status"] == "failed" and "transform" in entry["error"]
    assert not list((tmp_path / "s2").glob("*.tif"))


def test_download_rejects_response_from_another_product(tmp_path, auth):
    session = Mock(post=Mock(return_value=tar_response(products=(PRODUCT, "S2B_other"))))
    manifest = {"observations": {}}
    with pytest.raises(ValueError, match="Unexpected products"):
        di.download_observation(session, auth, OBSERVATION, GRID, PROJECT, manifest,
                                output_dir=tmp_path / "s2", root=tmp_path)
    assert manifest["observations"]["2025-07-14"]["status"] == "failed"


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "manifest.json"
    assert di.load_manifest(path) == {"observations": {}}
    di.save_manifest({"observations": {"d": {"status": "ok"}}}, path)
    assert di.load_manifest(path)["observations"]["d"]["status"] == "ok"
