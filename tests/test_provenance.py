"""Stale tables and rewritten but unchanged inventories."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from src import anomaly_detection, benchmark, features, field_aggregation
from src.field_selection import inventory_hash, read_project


def save_inventory(path, shift=0, reverse=False):
    fields = gpd.GeoDataFrame({"field_id": ["a", "b"]}, geometry=[
        box(0, 0, 100, 100), box(200 + shift, 0, 300, 100)], crs=5070)
    fields = fields.iloc[::-1] if reverse else fields
    for layer in ("original", "interior"):
        fields.to_file(path, layer=layer, index=False)


def test_inventory_hash_ignores_rewrites_and_tracks_geometry(tmp_path):
    first, second, moved = (tmp_path / f"{n}.gpkg" for n in "abc")
    save_inventory(first)
    save_inventory(second, reverse=True)
    save_inventory(moved, shift=1)
    assert first.read_bytes() != second.read_bytes()
    assert inventory_hash(first) == inventory_hash(second) != inventory_hash(moved)


@pytest.fixture
def tables(tmp_path):
    project = read_project()
    save_inventory(tmp_path / "fields.gpkg")
    observations = pd.DataFrame({"field_id": ["a", "b"], "ndvi_median": [0.5, 0.6]})
    field_aggregation.write_tables(observations, observations.copy(), project, tmp_path)
    return project, tmp_path


def test_tables_load_only_with_the_settings_that_built_them(tables):
    project, path = tables
    observations, series = field_aggregation.load_tables(project, path)
    assert observations.ndvi_median.tolist() == series.ndvi_median.tolist() == [0.5, 0.6]
    project["thresholds"]["minimum_valid_pixel_coverage"] = 0.95
    with pytest.raises(SystemExit, match="Stale field tables"):
        field_aggregation.load_tables(project, path)


@pytest.mark.parametrize("change", ["unstamped", "observations", "inventory", "code"])
def test_tables_reject_other_mismatches(tables, monkeypatch, change):
    project, path = tables
    target = path / "field_observations.parquet"
    if change == "unstamped":
        pd.DataFrame({"field_id": ["a"]}).to_parquet(target)
    elif change == "observations":
        pd.read_parquet(target).assign(ndvi_median=0.1).to_parquet(target)
    elif change == "inventory":
        save_inventory(path / "fields.gpkg", shift=5)
    else:
        code = path / "code.py"
        code.write_text("changed")
        monkeypatch.setattr(field_aggregation, "__file__", str(code))
    with pytest.raises(SystemExit, match="Stale field tables"):
        field_aggregation.load_tables(project, path)


@pytest.mark.parametrize("module", [anomaly_detection, benchmark])
def test_downstream_stages_refuse_tables_built_with_old_thresholds(tables, monkeypatch, module):
    project, path = tables
    project["thresholds"]["minimum_valid_pixels"] += 1
    monkeypatch.setattr(module, "PROCESSED", path)
    monkeypatch.setattr(module, "RESULTS", path)
    monkeypatch.setattr(module, "read_project", lambda: project)
    pd.DataFrame({"field_id": ["a", "b"], "crop_class": 1}).to_parquet(path / "fields.parquet")
    with pytest.raises(SystemExit, match="Stale field tables"):
        module.main()


def test_feature_key_tracks_aggregation_code():
    assert "field_aggregation.py" in {path.name for path in features.CODE}
