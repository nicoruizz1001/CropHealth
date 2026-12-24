import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src import forecast as fc
from src import season_comparison as sc
from src.download_usda import crop_agreement
from src.field_selection import read_project, shift_season


def test_other_seasons_move_dates_and_nothing_else():
    main, other = read_project(), shift_season(read_project(), 2023)
    assert other["season"] == {"start": "2023-04-01", "end": "2023-10-31"}
    assert other["anomaly_detection"]["active_end"] == "2023-08-31"
    dates = {"active_start", "active_end"}
    assert {k: v for k, v in other["anomaly_detection"].items() if k not in dates} == {
        k: v for k, v in main["anomaly_detection"].items() if k not in dates}
    assert other["thresholds"] == main["thresholds"] and main["season"]["start"] == "2025-04-01"


def test_features_never_use_the_target_or_later_values():
    rng = np.random.default_rng(0)
    values = rng.uniform(0.2, 0.9, (6, 8))
    values[0, 3] = np.nan
    peers, baseline = rng.uniform(0.2, 0.9, (6, 8)), rng.uniform(0.2, 0.9, 8)
    before = fc.make_features(values, peers, baseline)
    changed, later_peers = values.copy(), peers.copy()
    changed[:, 5:], later_peers[:, 5:] = -9, -9
    after = fc.make_features(changed, later_peers, baseline)
    early = before.period <= 5
    pd.testing.assert_frame_equal(before[early], after[early])
    assert not before[~early].equals(after[~early])
    gap = before[before.series.eq(0) & before.period.eq(4)].iloc[0]
    assert gap.last_ndvi == values[0, 2] and gap.periods_since_last == 1
    assert gap.usual_change == pytest.approx(values[0, 2] + baseline[4] - baseline[2])


def test_baselines_use_earlier_seasons_only():
    grids = {y: pd.DataFrame([[v, v]], index=["a"]) for y, v in ((2022, 0.2), (2023, 0.4), (2024, 0.9))}
    assert np.isnan(fc.seasonal_baseline(grids, 2022)).all()
    assert fc.seasonal_baseline(grids, 2024) == pytest.approx([0.3, 0.3])
    medians = pd.DataFrame(dict(season=[2022, 2023, 2024, 2025], period=6, fields=[2, 80, 70, 79],
                                median=[0.8, 0.9, 0.7, 0.75]))
    result = sc.area_baseline(medians).set_index("season")
    assert result.baseline_seasons.tolist() == [0, 1, 2, 3]
    assert result.baseline_min_fields.tolist() == [0, 2, 2, 2]
    assert np.isnan(result.area_anomaly[2023])
    assert result.area_shortfall.tolist() == [False, False, True, False]  # 2025 is not below every earlier season


def test_field_matching_rejects_changed_boundaries():
    old = gpd.GeoDataFrame(dict(field_id=["same", "split", "gone"]), crs=5070,
                           geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10), box(90, 0, 99, 9)])
    new = gpd.GeoDataFrame(dict(field_id=["A", "B", "C"]), crs=5070,
                           geometry=[box(0, 0, 10, 9), box(20, 0, 25, 10), box(25, 0, 30, 10)])
    result = sc.match_fields(old, new)
    assert result.field_id.tolist() == ["same"] and result.matched_id.tolist() == ["A"]
    assert result.overlap.item() == pytest.approx(0.9)


def test_rule_needs_every_criterion_in_every_earlier_season():
    def rows(year, reviews, rate, low):
        return [dict(season=year, method="rule_frozen", reviews=reviews, eligible=100, net_new_rate=rate,
                     rule_minus_net_new_rate_ci_low=0),
                dict(season=year, method="forest", reviews=5, eligible=100, net_new_rate=0.2,
                     rule_minus_net_new_rate_ci_low=low)]
    result = sc.confirm_rule(pd.DataFrame(rows(2022, 8, 0.4, 0.01) + rows(2023, 9, 0.39, 0) + rows(2025, 50, 0, 0)))
    assert set(result) == {2022, 2023} and all(result[2022].values()) and not any(result[2023].values())


def test_faulty_crop_map_is_detected():
    import rasterio
    from rasterio.transform import from_origin
    shapes = gpd.GeoDataFrame(dict(cdl2024=[1, 5]), crs=5070, geometry=[box(0, 0, 400, 400), box(500, 0, 900, 400)])
    collection = shapes.to_crs(4326).__geo_interface__
    good = np.full((40, 100), 5, dtype="uint8")
    good[:, :45] = 1
    for data, expected in ((good, 1.0), (np.full_like(good, 254), 0.0)):
        with rasterio.MemoryFile() as memory:
            with memory.open(driver="GTiff", width=100, height=40, count=1, dtype="uint8", crs=5070,
                             transform=from_origin(0, 400, 10, 10)) as out:
                out.write(data, 1)
            with memory.open() as raster:
                assert crop_agreement(raster, collection, 2024) == expected
