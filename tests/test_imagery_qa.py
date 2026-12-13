import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from src.download_imagery import QUALITY_BANDS, REFLECTANCE_BANDS, Grid
from src.imagery_qa import band_order_check, verify

GRID = Grid("EPSG:32615", 446000.0, 4650200.0, 10.0, 6, 5)
ENTRY = {"product_ids": ["P1"]}


def write(path, data, bands, dtype, product="P1", grid=GRID):
    with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height,
                       count=len(bands), dtype=dtype, crs=grid.crs,
                       transform=grid.transform) as dst:
        dst.write(data.astype(dtype))
        dst.descriptions = bands
        dst.update_tags(product_ids=product)


@pytest.fixture
def scene(tmp_path):
    reflectance = np.stack([np.full((5, 6), v, "float32") for v in (0.03, 0.05, 0.03, 0.45)])
    quality = np.stack([np.full((5, 6), 4, "uint8"), np.ones((5, 6), "uint8")])
    reflectance[:, 0, 0] = np.nan
    quality[:, 0, 0] = 0
    return tmp_path, reflectance, quality


def save(scene, reflectance=None, quality=None, **kwargs):
    tmp_path, r, q = scene
    paths = {"reflectance": tmp_path / "r.tif", "quality": tmp_path / "q.tif"}
    write(paths["reflectance"], r if reflectance is None else reflectance, REFLECTANCE_BANDS,
          "float32", **kwargs)
    write(paths["quality"], q if quality is None else quality, QUALITY_BANDS, "uint8", **kwargs)
    return paths


def grid_dict(grid=GRID):
    return {"crs": grid.crs, "left": grid.left, "top": grid.top,
            "resolution": grid.resolution, "width": grid.width, "height": grid.height}


def test_verify_passes_clean_observation(scene):
    failures, arrays = verify(ENTRY, save(scene), grid_dict())
    assert failures == []
    assert arrays["reflectance"].shape == (4, 5, 6)


def test_verify_flags_grid_product_and_value_problems(scene):
    _, reflectance, quality = scene
    bad_reflectance = reflectance.copy()
    bad_reflectance[3, 2, 2] = np.nan          # missing value on a valid pixel
    bad_quality = quality.copy()
    bad_quality[0, 0, 0] = 9                   # SCL class where dataMask is 0
    shifted = Grid("EPSG:32615", 446010.0, 4650200.0, 10.0, 6, 5)
    paths = save(scene, bad_reflectance, bad_quality, product="P2", grid=shifted)
    failures, _ = verify(ENTRY, paths, grid_dict())
    text = " ".join(failures)
    for expected in ("origin", "product tag", "non-finite", "SCL set where dataMask is 0"):
        assert expected in text


def test_band_order_check_detects_swapped_red_and_nir(scene):
    _, reflectance, quality = scene
    fields = gpd.GeoSeries([box(446010, 4650160, 446050, 4650190)], crs=GRID.crs)
    fields = gpd.GeoDataFrame(geometry=fields)
    good = band_order_check(reflectance, quality[0], fields, GRID.transform)
    assert good["corn_interiors"]["pixels"] == 12
    assert good["scene_vegetation"]["pixels"] == 29
    assert good["scene_vegetation"]["median_ndvi"] > 0.8
    swapped = reflectance[[0, 1, 3, 2]]
    result = band_order_check(swapped, quality[0], fields, GRID.transform)
    assert result["scene_vegetation"]["median_ndvi"] < 0


def test_verify_tolerates_a_trace_of_bright_pixels_but_not_more(scene):
    tmp_path, reflectance, quality = scene
    bright = reflectance.copy()
    bright[3, 1, 1] = 1.9                      # 1 of 29 valid pixels: far above the trace limit
    failures, _ = verify(ENTRY, save(scene, bright), grid_dict())
    assert any("outside reflectance" in f for f in failures)
