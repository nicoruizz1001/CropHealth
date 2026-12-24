import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from src.download_imagery import Grid, sha256
from src.field_aggregation import (
    check_selection, composites, flag_haze, flag_temporal_dips, haze_stats, interior_indices,
    pixel_stats, read_ndvi,
)


GRID = Grid("EPSG:32615", 440000, 4657000, 10, 5, 2)
THRESHOLDS = {"minimum_valid_pixel_coverage": 0.8, "minimum_valid_pixels": 4}


def test_season_requires_selected_products_and_successful_downloads():
    season = {"start": "2025-04-01", "end": "2025-10-31"}
    catalog = pd.DataFrame({"date": ["2025-04-01"] * 2, "selected": [True, False],
                            "product_id": ["A", "B"]})
    entry = {"status": "failed", "product_ids": ["A"]}
    manifest = {"observations": {"2025-04-01": entry}}
    with pytest.raises(ValueError, match="differ"):
        check_selection(catalog, manifest, season)
    entry["status"] = "ok"
    assert check_selection(catalog, manifest, season) == ["2025-04-01"]
    entry["product_ids"] = ["B"]
    with pytest.raises(ValueError, match="Wrong product"):
        check_selection(catalog, manifest, season)


def test_centers_exclude_edges_and_adjacent_field_after_reprojection():
    fields = gpd.GeoDataFrame({"field_id": ["west", "east"]}, geometry=[
        box(440001, 4656981, 440024, 4656999), box(440026, 4656981, 440049, 4656999),
    ], crs=GRID.crs).to_crs(5070)
    indices = interior_indices(fields, GRID)
    np.testing.assert_array_equal(indices["west"], [0, 1, 5, 6])
    np.testing.assert_array_equal(indices["east"], [3, 4, 8, 9])
    pixels = np.array([[0.1, 0.3, -1, 0.9, 0.9], [0.2, np.nan, -1, 0.9, 0.9]])
    west = pixel_stats(pixels.flat[indices["west"]], THRESHOLDS)
    assert west["ndvi_mean"] == pytest.approx(0.2)
    assert west["valid_fraction"] == 0.75
    assert west["rejection_reason"] == "low_coverage|too_few_pixels"


def test_rejects_clipped_and_overlapping_interiors():
    fields = gpd.GeoDataFrame({"field_id": ["a", "b"]}, geometry=[
        box(440000, 4656980, 440040, 4657000), box(440020, 4656980, 440050, 4657000),
    ], crs=GRID.crs)
    with pytest.raises(ValueError, match="Overlapping"):
        interior_indices(fields, GRID)
    with pytest.raises(ValueError, match="Incomplete"):
        interior_indices(fields.set_geometry(fields.buffer(1)), GRID)


def test_exact_thresholds_and_population_statistics():
    stats = pixel_stats(np.array([0, 0.2, 0.4, 0.6, np.nan]), THRESHOLDS)
    assert stats["quality_pass"] and stats["rejection_reason"] is None
    assert (stats["total_pixels"], stats["valid_pixels"], stats["valid_fraction"]) == (5, 4, 0.8)
    assert stats["ndvi_median"] == pytest.approx(0.3)
    assert stats["ndvi_std"] == pytest.approx(np.sqrt(0.05))
    assert stats["ndvi_p10"] == pytest.approx(0.06)
    assert stats["ndvi_p90"] == pytest.approx(0.54)


@pytest.mark.parametrize("pixels, reason", [
    ([0.1, 0.2], "too_few_pixels"), ([0.1] * 4 + [np.inf, np.nan], "low_coverage"),
    ([np.nan] * 10, "low_coverage|too_few_pixels"), ([], "low_coverage|too_few_pixels"),
])
def test_coverage_includes_missing_pixels(pixels, reason):
    stats = pixel_stats(np.array(pixels), THRESHOLDS)
    assert not stats["quality_pass"] and stats["rejection_reason"] == reason
    if not stats["valid_pixels"]:
        assert np.isnan(stats["ndvi_median"])


def test_composite_keeps_rejected_and_empty_bins_distinct():
    data = pd.DataFrame({
        "field_id": ["a"] * 5 + ["b"],
        "acquisition_date": ["2025-04-01", "2025-04-06", "2025-04-10",
                             "2025-04-11", "2025-05-02", "2025-04-10"],
        "quality_pass": [True, False, True, False, True, True],
        "ndvi_median": [0.2, 0.9, 0.6, 0.5, 0.7, 0.1],
        "valid_fraction": [1, 0.1, 1, 0.3, 0.85, 1],
    })
    result = composites(data, "2025-04-01", "2025-05-02")
    assert len(result) == 8
    assert result.valid_observations.tolist() == [2, 0, 0, 1, 1, 0, 0, 0]
    assert result.observations.tolist() == [3, 1, 0, 1, 1, 0, 0, 0]
    assert result.ndvi_median[0] == pytest.approx(0.4)
    assert result.mean_valid_fraction[0] == pytest.approx(0.7)
    assert result.ndvi_median[1:3].isna().all()
    assert result.max_valid_fraction[1] == 0.3 and pd.isna(result.max_valid_fraction[2])
    assert result.period_start[3] == pd.Timestamp("2025-05-01")
    assert result.period_end[3] == pd.Timestamp("2025-05-02")
    with pytest.raises(ValueError, match="Duplicate"):
        composites(pd.concat([data, data]), "2025-04-01", "2025-05-02")
    with pytest.raises(ValueError, match="outside"):
        composites(data, "2025-04-01", "2025-05-01")


def test_refuses_misaligned_or_inconsistent_quality_mask(tmp_path):
    record = {"date": "2025-04-01", "product_ids": ["P"], "files": {}}
    for name, description, dtype in (("ndvi", "NDVI", "float32"), ("mask", "mask_reason", "uint8")):
        path = tmp_path / f"{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", count=1, width=5, height=2,
                           dtype=dtype, crs=GRID.crs, transform=GRID.transform) as dst:
            dst.write(np.ones((2, 5), dtype=dtype), 1)
            dst.descriptions = (description,)
            dst.update_tags(acquisition_date=record["date"], product_ids="P")
        record["files"][name] = {"path": path.name, "sha256": sha256(path)}
    with pytest.raises(ValueError, match="disagree"):
        read_ndvi(record, GRID, tmp_path)
    with pytest.raises(ValueError, match="Misaligned"):
        read_ndvi(record, Grid(GRID.crs, GRID.left + 10, GRID.top, 10, 5, 2), tmp_path)


DIPS = {"temporal_dip_drop": 0.1, "temporal_dip_window_days": 10}


def series(dates, medians, passes=None):
    return pd.DataFrame({
        "field_id": ["a"] * len(dates), "acquisition_date": pd.to_datetime(dates),
        "ndvi_median": medians, "quality_pass": passes or [True] * len(dates),
        "valid_fraction": [1.0] * len(dates),
    })


def test_flags_short_dip_between_close_passing_neighbours():
    data = series(["2025-07-14", "2025-07-17", "2025-07-19", "2025-07-24"],
                  [0.90, 0.50, 0.92, 0.91])
    assert flag_temporal_dips(data, DIPS).tolist() == [False, True, False, False]


def test_dip_rules_need_drop_close_neighbours_and_passing_rows():
    # Drop of exactly 0.1 is not flagged; neither is a dip whose neighbour is too far away.
    assert not flag_temporal_dips(series(["2025-07-01", "2025-07-05", "2025-07-10"],
                                         [0.9, 0.8, 0.95]), DIPS).any()
    assert not flag_temporal_dips(series(["2025-07-01", "2025-07-12", "2025-07-15"],
                                         [0.9, 0.5, 0.9]), DIPS).any()
    # A rejected row is never flagged and is not used as a neighbour.
    data = series(["2025-07-01", "2025-07-03", "2025-07-05", "2025-07-07"],
                  [0.9, 0.1, 0.5, 0.9], [True, False, True, True])
    assert flag_temporal_dips(data, DIPS).tolist() == [False, False, True, False]
    # Endpoints have only one neighbour and are never flagged.
    assert not flag_temporal_dips(series(["2025-07-01", "2025-07-03"], [0.5, 0.9]), DIPS).any()


def test_composite_excludes_flagged_dips_but_counts_them():
    data = series(["2025-07-01", "2025-07-03", "2025-07-05"], [0.9, 0.5, 0.8])
    data["temporal_dip"] = [False, True, False]
    result = composites(data, "2025-07-01", "2025-07-05")
    assert result.ndvi_median[0] == pytest.approx(0.85)
    assert (result.valid_observations[0], result.flagged_observations[0]) == (2, 1)


HAZE = {"haze_excess_max": 0.025, "haze_reference_ceiling": 0.03}


def hazy(medians, p90, passes=None):
    n = len(medians)
    return pd.DataFrame({"acquisition_date": pd.Timestamp("2025-07-17"), "haze_median": medians,
                         "haze_p90": p90, "quality_pass": passes or [True] * n,
                         "rejection_reason": [None if p else "low_coverage" for p in passes or [True] * n]})


def test_haze_index_ignores_bright_soil_but_not_white_cloud():
    soil = haze_stats(np.array([0.08, 0.09]), np.array([0.13, 0.15]))
    cloud = haze_stats(np.array([0.13, 0.14]), np.array([0.12, 0.13]))
    assert soil["haze_p90"] < 0.02 < 0.06 < cloud["haze_p90"]
    assert np.isnan(haze_stats(np.array([]), np.array([]))["haze_median"])


def test_haze_is_relative_to_the_clear_fields_on_the_same_date():
    result = flag_haze(hazy([0.01] * 5, [0.012, 0.012, 0.012, 0.012, 0.05]), HAZE)
    assert result.haze.tolist() == [False] * 4 + [True]
    assert not result.quality_pass.iloc[-1] and result.rejection_reason.iloc[-1] == "haze"
    assert result.haze_p90.iloc[-1] == 0.05


def test_haze_reference_is_capped_when_the_whole_scene_is_hazy():
    assert flag_haze(hazy([0.05] * 4, [0.06] * 4), HAZE).haze.all()


def test_haze_keeps_other_reasons_and_uses_only_passing_fields_as_reference():
    data = hazy([0.0, 0.02, 0.02, np.nan], [0.06, 0.04, 0.04, np.nan], [False, True, True, False])
    result = flag_haze(data, HAZE)
    assert result.haze.tolist() == [True, False, False, False]
    assert result.rejection_reason.tolist() == ["low_coverage|haze", None, None, "low_coverage"]


def test_composite_records_only_contributing_images():
    data = series(["2025-07-01", "2025-07-03", "2025-07-05", "2025-07-12"], [0.9, 0.5, 0.8, 0.9],
                  [True, True, True, False])
    data["temporal_dip"] = [False, False, True, False]
    result = composites(data, "2025-07-01", "2025-07-12")
    assert result.first_image[0] == pd.Timestamp("2025-07-01")
    assert result.last_image[0] == pd.Timestamp("2025-07-03")
    assert result[["first_image", "last_image"]].iloc[1].isna().all()
