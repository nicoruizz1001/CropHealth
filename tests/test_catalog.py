from unittest.mock import Mock

import pandas as pd
import pytest
from shapely.geometry import box, mapping

from src.catalog import catalog_table, parse_product_id, search, select_observations

AOI = box(-93.716, 41.948, -93.564, 42.062)


def feature(product_id, when, cloud, footprint=None):
    return {
        "id": product_id,
        "geometry": mapping(footprint or box(-94.2, 41.4, -93.0, 42.5)),
        "properties": {"datetime": when, "platform": "sentinel-2a", "eo:cloud_cover": cloud,
                       "proj:epsg": 32615},
    }


def pid(stamp, orbit="R069", processed="20250714T222410"):
    return f"S2A_MSIL2A_{stamp}_N0511_{orbit}_T15TVG_{processed}.SAFE"


def test_parse_product_id():
    assert parse_product_id(pid("20250714T165921")) == {
        "processing_baseline": "N0511", "relative_orbit": "R069", "tile_id": "T15TVG",
    }
    with pytest.raises(ValueError):
        parse_product_id("S2A_MSIL1C_20250714T165921_N0511_R069_T15TVG_x.SAFE")


def test_search_follows_next_tokens():
    pages = [
        {"features": [{"id": "a"}], "context": {"next": "1"}},
        {"features": [{"id": "b"}], "context": {"next": "2"}},
        {"features": [{"id": "c"}], "context": {}},
    ]
    session = Mock(post=Mock(side_effect=[
        Mock(status_code=200, ok=True, json=Mock(return_value=page)) for page in pages
    ]))
    auth = Mock(get_access_token=Mock(return_value="t"))
    found = search(session, auth, "sentinel-2-l2a", AOI.bounds, "2025-04-01", "2025-10-31")
    assert [f["id"] for f in found] == ["a", "b", "c"]
    bodies = [call.kwargs["json"] for call in session.post.call_args_list]
    assert "next" not in bodies[0] and bodies[1]["next"] == "1" and bodies[2]["next"] == "2"
    assert bodies[0]["datetime"] == "2025-04-01T00:00:00Z/2025-10-31T23:59:59Z"


def test_catalog_table_measures_aoi_coverage_and_drops_repeats():
    west_half = box(-93.716, 41.9, -93.640, 42.1)
    features = [
        feature(pid("20250714T165921"), "2025-07-14T17:12:30Z", 0.1),
        feature(pid("20250714T165921"), "2025-07-14T17:12:30Z", 0.1),
        feature(pid("20250715T165921"), "2025-07-15T17:12:30Z", 5.0, west_half),
    ]
    table = catalog_table(features, AOI)
    assert len(table) == 2
    assert table.aoi_coverage.iloc[0] == pytest.approx(1.0)
    assert table.aoi_coverage.iloc[1] == pytest.approx(0.5, abs=0.01)
    assert table.date.tolist() == ["2025-07-14", "2025-07-15"]
    assert table.tile_id.unique().tolist() == ["T15TVG"]


def test_select_observations_keeps_one_product_per_date():
    table = pd.DataFrame([
        # Same-day pair from two orbits: lower cloud wins.
        {"product_id": "a1", "date": "2025-04-10", "datetime": pd.Timestamp("2025-04-10T17:22Z"),
         "scene_cloud_cover": 87.0, "aoi_coverage": 1.0},
        {"product_id": "a2", "date": "2025-04-10", "datetime": pd.Timestamp("2025-04-10T17:12Z"),
         "scene_cloud_cover": 89.7, "aoi_coverage": 1.0},
        # Split granule: full coverage wins even with marginally higher cloud.
        {"product_id": "b1", "date": "2025-08-05", "datetime": pd.Timestamp("2025-08-05T17:12Z"),
         "scene_cloud_cover": 30.7, "aoi_coverage": 0.35},
        {"product_id": "b2", "date": "2025-08-05", "datetime": pd.Timestamp("2025-08-05T17:12Z"),
         "scene_cloud_cover": 31.1, "aoi_coverage": 1.0},
        # Overcast scene is screened out and leaves the date empty.
        {"product_id": "c1", "date": "2025-04-03", "datetime": pd.Timestamp("2025-04-03T17:22Z"),
         "scene_cloud_cover": 99.99, "aoi_coverage": 1.0},
        # Cloudy but under the permissive limit: kept.
        {"product_id": "d1", "date": "2025-05-15", "datetime": pd.Timestamp("2025-05-15T17:12Z"),
         "scene_cloud_cover": 86.8, "aoi_coverage": 1.0},
    ])
    result = select_observations(table, max_scene_cloud_cover=95).set_index("product_id")
    assert result.status.to_dict() == {
        "a1": "selected", "a2": "same_date_duplicate",
        "b1": "partial_aoi_coverage", "b2": "selected",
        "c1": "scene_cloud_cover", "d1": "selected",
    }
    assert result.loc["a1", "alternative_product_ids"] == ["a2"]
    assert result.loc["b2", "alternative_product_ids"] == ["b1"]
    assert result.groupby("date").selected.sum().max() == 1


def test_select_observations_tie_breaks_on_earliest_time():
    table = pd.DataFrame([
        {"product_id": "late", "date": "2025-06-09", "datetime": pd.Timestamp("2025-06-09T17:22Z"),
         "scene_cloud_cover": 10.0, "aoi_coverage": 1.0},
        {"product_id": "early", "date": "2025-06-09",
         "datetime": pd.Timestamp("2025-06-09T17:12Z"), "scene_cloud_cover": 10.0,
         "aoi_coverage": 1.0},
    ])
    result = select_observations(table, 95)
    assert result.loc[result.selected, "product_id"].tolist() == ["early"]
