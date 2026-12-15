import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from src import cloud_masking as cm
from src.download_imagery import sha256
from src.process_ndvi import code_version, process_date, processing_key, unchanged

CRS = "EPSG:32615"
TRANSFORM = from_origin(0, 100, 10, 10)   # 10 x 10 pixels covering x 0-100, y 0-100
PROJECT = {
    "masking": {"valid_scl": [4, 5], "obstruction_scl": [3, 8, 9, 10], "cloud_buffer_px": 1,
                "reflectance_range": [0.0, 1.2]},
    "ndvi": {"min_denominator": 0.001},
    "thresholds": {"minimum_valid_pixel_coverage": 0.8},
}


def write(path, data, descriptions):
    with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=len(data),
                       dtype=data.dtype, crs=CRS, transform=TRANSFORM) as dst:
        dst.write(data)
        dst.descriptions = descriptions


@pytest.fixture
def observation(tmp_path):
    reflectance = np.zeros((4, 10, 10), np.float32)
    reflectance[2], reflectance[3] = 0.1, 0.5          # NDVI = 0.4 / 0.6
    scl = np.full((10, 10), 4, np.uint8)
    scl[0, 9] = 9                                       # cloud in the top-right corner
    scl[9, 0] = 6                                       # water in the bottom-left corner
    reflectance[3, 5, 5] = 1.9                          # implausible NIR
    quality = np.stack([scl, np.ones((10, 10), np.uint8)])
    raw = tmp_path / "raw"
    raw.mkdir()
    write(raw / "r.tif", reflectance, ("B02", "B03", "B04", "B08"))
    write(raw / "q.tif", quality, ("SCL", "dataMask"))
    entry = {
        "product_ids": ["P"], "sensing_time": "2025-07-14T17:12:30+00:00",
        "tile_id": "T15TVG", "relative_orbit": "R069",
        "files": {
            "reflectance": {"path": "raw/r.tif", "sha256": sha256(raw / "r.tif")},
            "quality": {"path": "raw/q.tif", "sha256": sha256(raw / "q.tif")},
        },
    }
    return tmp_path, entry


def run(observation, interiors=None):
    root, entry = observation
    interiors = interiors if interiors is not None else gpd.GeoDataFrame(
        geometry=[box(0, 0, 100, 100)], crs=CRS)
    return process_date("2025-07-14", entry, PROJECT, interiors, output_dir=root / "ndvi",
                        root=root)


def test_writes_ndvi_and_reason_mask_on_the_source_grid(observation):
    record = run(observation)
    root = observation[0]
    with rasterio.open(root / record["files"]["ndvi"]["path"]) as src:
        ndvi = src.read(1)
        assert src.crs.to_string() == CRS and src.transform == TRANSFORM
        assert src.dtypes == ("float32",) and np.isnan(src.nodata)
        assert src.tags()["acquisition_date"] == "2025-07-14"
        assert src.tags()["cloud_buffer_px"] == "1"
    with rasterio.open(root / record["files"]["mask"]["path"]) as src:
        reason = src.read(1)
        assert src.tags()["code_6"] == "near_cloud_buffer"
    assert record["files"]["ndvi"]["path"] == "ndvi/NDVI_20250714_T15TVG_R069.tif"

    assert reason[0, 9] == cm.CLOUD_OR_SHADOW
    assert reason[0, 8] == reason[1, 8] == reason[1, 9] == cm.NEAR_CLOUD
    assert reason[9, 0] == cm.EXCLUDED_CLASS
    assert reason[5, 5] == cm.OUT_OF_RANGE
    # NDVI is defined exactly where the mask says valid.
    np.testing.assert_array_equal(np.isfinite(ndvi), reason == cm.VALID)
    assert np.allclose(ndvi[reason == cm.VALID], 0.4 / 0.6)


def test_summary_counts_and_buffer_sensitivity(observation):
    record = run(observation)
    assert record["field_reasons"]["valid"] == 100 - 1 - 3 - 1 - 1
    assert record["field_ndvi"]["pixels"] == 94
    assert record["field_ndvi"]["median"] == pytest.approx(0.4 / 0.6)
    sensitivity = {row["buffer_px"]: row for row in record["buffer_sensitivity"]}
    assert sensitivity[0]["field_valid_fraction"] == pytest.approx(97 / 100)
    assert sensitivity[1]["field_valid_fraction"] == pytest.approx(94 / 100)
    assert sensitivity[2]["field_valid_fraction"] < sensitivity[1]["field_valid_fraction"]
    assert all(row["fields_meeting_coverage"] == 1 for row in record["buffer_sensitivity"])


def test_refuses_source_files_that_changed(observation):
    root, entry = observation
    (root / "raw/q.tif").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        run(observation)


def test_fully_cloudy_observation_keeps_mask_and_null_summary(observation):
    root, entry = observation
    path = root / "raw/q.tif"
    with rasterio.open(path, "r+") as dst:
        dst.write(np.full((10, 10), 9, dtype="uint8"), 1)
    entry["files"]["quality"]["sha256"] = sha256(path)
    record = run(observation)
    assert record["field_reasons"]["cloud_or_shadow"] == 100
    assert record["field_ndvi"]["median"] is None
    with rasterio.open(root / record["files"]["ndvi"]["path"]) as src:
        assert np.isnan(src.read(1)).all()


def test_resume_requires_same_parameters_inventory_and_checksums(observation):
    root, entry = observation
    record = run(observation)
    entry["grid"] = {"crs": CRS}
    key = processing_key(entry, PROJECT, "inventory")
    record["processing_key"] = key
    assert unchanged(record, entry, key, root)
    changed = {**PROJECT, "ndvi": {"min_denominator": 0.1}}
    assert processing_key(entry, changed, "inventory") != key
    assert processing_key(entry, PROJECT, "new inventory") != key
    (root / record["files"]["mask"]["path"]).write_bytes(b"bad mask")
    assert not unchanged(record, entry, key, root)


def test_refuses_shifted_quality_grid(observation):
    root, entry = observation
    path = root / "raw/q.tif"
    with rasterio.open(path, "r+") as dst:
        dst.transform = from_origin(10, 100, 10, 10)
    entry["files"]["quality"]["sha256"] = sha256(path)
    with pytest.raises(ValueError, match="grids differ"):
        run(observation)


def test_processing_key_tracks_code_version(observation):
    _, entry = observation
    entry["grid"] = {"crs": CRS}
    base = processing_key(entry, PROJECT, "inventory", code_hash="a")
    assert processing_key(entry, PROJECT, "inventory", code_hash="b") != base


def test_code_version_ignores_line_endings(tmp_path):
    unix, windows = tmp_path / "unix.py", tmp_path / "windows.py"
    unix.write_bytes(b"x = 1\ny = 2\n")
    windows.write_bytes(b"x = 1\r\ny = 2\r\n")
    assert code_version([unix]) == code_version([windows])
    unix.write_bytes(b"x = 1\ny = 3\n")
    assert code_version([unix]) != code_version([windows])
