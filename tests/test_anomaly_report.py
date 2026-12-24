import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from src import anomaly_detection as detection
from src import anomaly_report as report
from src.anomaly_detection import PERSISTENT
from src.field_aggregation import write_tables
from tests.test_provenance import save_inventory


def test_review_fields_skips_all_persistent_fields_when_choosing_watch():
    episodes = pd.DataFrame({
        "sample_rank": [1, 2, 3, 4, 5, 6, 1, 6, 7, 8],
        "status": [PERSISTENT] * 6 + ["watch"] * 4,
    })
    active = episodes.rename(columns={"status": "alert_status"})
    selected = report.review_fields(active, episodes, seed=42)
    assert selected == {1: "Persistent", 2: "Persistent", 3: "Persistent",
                        4: "Persistent", 5: "Persistent", 7: "Watch"}


def test_review_fields_no_distinct_watch_and_only_fully_normal_controls():
    episodes = pd.DataFrame({"sample_rank": [1, 1], "status": [PERSISTENT, "watch"]})
    active = pd.DataFrame({
        "sample_rank": [1, 1, 2, 2, 3, 3],
        "alert_status": [PERSISTENT, "watch", "normal", "insufficient data", "normal", "normal"],
    })
    assert report.review_fields(active, episodes, seed=42) == {1: "Persistent", 3: "Normal"}


@pytest.fixture
def saved_alerts(tmp_path, monkeypatch):
    project = detection.read_project()
    for module in (detection, report):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
        monkeypatch.setattr(module, "RESULTS", tmp_path)
        monkeypatch.setattr(module, "read_project", lambda: project)
    fields = pd.DataFrame({"field_id": ["a"], "crop_class": [1], "sample_rank": [1]})
    fields.to_parquet(tmp_path / "fields.parquet")
    save_inventory(tmp_path / "fields.gpkg")
    series = pd.DataFrame({"field_id": ["a"], "period_start": ["2025-06-01"],
                  "period_end": ["2025-06-10"], "ndvi_median": [0.8],
                           "first_image": pd.to_datetime(["2025-06-02"]), "valid_observations": [1],
                           "last_image": pd.to_datetime(["2025-06-02"])})
    write_tables(fields, series, project, tmp_path)
    detection.main()
    return project


def test_saved_alerts_round_trip_and_changed_threshold(saved_alerts):
    assert report.load_alerts(saved_alerts).ndvi_median.tolist() == [0.8]
    saved_alerts["anomaly_detection"]["minimum_peers"] += 1
    with pytest.raises(SystemExit, match="src.anomaly_detection"):
        report.main()


@pytest.mark.parametrize("filename", ["field_timeseries.parquet", "field_observations.parquet"])
def test_changed_phase_five_data_stops_report_before_rendering(saved_alerts, tmp_path, filename):
    path = tmp_path / filename
    pd.read_parquet(path).assign(ndvi_median=0.5).to_parquet(path)
    with pytest.raises(SystemExit, match="Stale"):
        report.main()


def test_unversioned_alerts_are_rejected(saved_alerts, tmp_path):
    pd.DataFrame({"field_id": ["a"]}).to_parquet(tmp_path / "field_alerts.parquet")
    with pytest.raises(SystemExit, match="unversioned"):
        report.main()


def test_alert_key_tracks_detection_code(saved_alerts, tmp_path, monkeypatch):
    code = tmp_path / "detector.py"
    monkeypatch.setattr(detection, "__file__", str(code))
    code.write_text("threshold = 1")
    original = detection.alert_key(saved_alerts, tmp_path)
    code.write_text("threshold = 2")
    assert detection.alert_key(saved_alerts, tmp_path) != original


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_csv_failure_preserves_previous_alerts(saved_alerts, tmp_path, monkeypatch, failure):
    csv = tmp_path / "ranked_alerts.csv"
    parquet = tmp_path / "field_alerts.parquet"
    previous = csv.read_bytes(), parquet.read_bytes()
    saved_alerts["anomaly_detection"]["minimum_peers"] += 1
    replace = Path.replace

    def locked_csv(path, target):
        if target == csv:
            raise PermissionError("CSV locked")
        return replace(path, target)

    def failed_write(*args, **kwargs):
        raise PermissionError("CSV write failed")

    if failure == "replace":
        monkeypatch.setattr(Path, "replace", locked_csv)
    else:
        monkeypatch.setattr(pd.DataFrame, "to_csv", failed_write)
    with pytest.raises(PermissionError, match="CSV"):
        detection.main()
    assert (csv.read_bytes(), parquet.read_bytes()) == previous
    with pytest.raises(SystemExit, match="Stale"):
        report.load_alerts(saved_alerts)


@pytest.fixture
def review_windows(tmp_path, monkeypatch):
    """Two episodes share their first acquisition. Only the second uses June 21."""
    monkeypatch.setattr(report, "PROCESSED", tmp_path)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "SUMMARY", tmp_path / "summary.json")
    project = report.read_project()
    project["thresholds"]["minimum_valid_pixels"] = 1
    monkeypatch.setattr(report, "read_project", lambda: project)
    grid = report.Grid("EPSG:32615", 440000, 4657000, 10, 10, 10)
    fields = gpd.GeoDataFrame({"field_id": ["a", "b"], "sample_rank": [1, 2]},
                              geometry=[box(x, 4656920, x + 20, 4656940) for x in (440010, 440040)],
                              crs=grid.crs).set_index("field_id")
    inventory = tmp_path / "fields.gpkg"
    save_inventory(inventory)
    manifest = {"grid": vars(grid), "observations": {}}
    monkeypatch.setattr(report, "load_manifest", lambda: manifest)
    summary, rows = {}, []
    for date in ("2025-06-11", "2025-06-21"):
        files = {}
        for name, band, count, dtype, value in (("reflectance", "RGB", 3, "float32", 0.1),
                                                ("ndvi", "NDVI", 1, "float32", 0.5),
                                                ("mask", "mask_reason", 1, "uint8", 0)):
            path = tmp_path / f"{date}_{name}.tif"
            with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=count,
                               crs=grid.crs, transform=grid.transform, dtype=dtype) as dst:
                dst.write(np.full((count, 10, 10), value, dtype=dtype))
                dst.set_band_description(1, band)
                dst.update_tags(acquisition_date=date, product_ids="p")
            files[name] = {"path": path.name, "sha256": report.sha256(path)}
        source = {"status": "ok", "grid": vars(grid), "product_ids": ["p"],
                  "files": {"reflectance": files.pop("reflectance")}}
        manifest["observations"][date] = source
        key = report.processing_key(source, project, report.inventory_hash(inventory))
        summary[date] = {"date": date, "product_ids": ["p"], "processing_key": key, "files": files}
        for field_id in fields.index:
            rows.append(dict(field_id=field_id, acquisition_date=date, product_ids=["p"],
                             quality_pass=True, haze=False, temporal_dip=False, valid_fraction=1.0, ndvi_median=0.5))
    report.SUMMARY.write_text(json.dumps(summary))
    pd.DataFrame(rows).to_parquet(tmp_path / "field_observations.parquet")
    episodes = pd.DataFrame({"sample_rank": [1, 2], "period_start": pd.Timestamp("2025-06-10"),
                             "period_end": pd.to_datetime(["2025-06-19", "2025-06-29"])})
    return {1: "Watch", 2: "Persistent"}, fields, episodes, tmp_path


def test_review_filenames_include_both_dates(review_windows, tmp_path):
    report.imagery_review(*review_windows)
    assert {p.name for p in tmp_path.glob("*.png")} == {
        "alert_review_20250610_20250619.png", "alert_review_20250610_20250629.png"}


def test_summary_keys_checked_even_outside_displayed_window(review_windows):
    _, fields, episodes, output = review_windows
    summary = json.loads(report.SUMMARY.read_text())
    summary["2025-06-21"]["processing_key"] = "stale"
    report.SUMMARY.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="src.process_ndvi"):
        report.imagery_review({1: "Watch"}, fields, episodes, output)


@pytest.mark.parametrize("change, command", [
    ("mask", "process_ndvi"), ("ndvi", "process_ndvi"), ("processing_key", "process_ndvi"),
    ("reflectance", "download_imagery"), ("median", "field_aggregation"),
])
def test_invalid_second_window_stops_before_any_save(review_windows, tmp_path, monkeypatch, change, command):
    if change == "processing_key":
        summary = json.loads(report.SUMMARY.read_text())
        summary["2025-06-21"]["processing_key"] = "stale"
        report.SUMMARY.write_text(json.dumps(summary))
    elif change == "median":
        path = tmp_path / "field_observations.parquet"
        rows = pd.read_parquet(path)
        rows.loc[rows.acquisition_date == "2025-06-21", "ndvi_median"] = 0.8
        rows.to_parquet(path)
    else:
        (tmp_path / f"2025-06-21_{change}.tif").write_bytes(b"changed")
    monkeypatch.setattr(report, "save", lambda *args: pytest.fail("Saved before verifying both windows"))
    with pytest.raises(SystemExit, match=f"src.{command}"):
        report.imagery_review(*review_windows)


@pytest.mark.parametrize("new_review", [True, False])
def test_publish_removes_only_obsolete_generated_images(tmp_path, monkeypatch, new_review):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    output = tmp_path / "staging"
    output.mkdir()
    (output / "anomaly_map.png").write_bytes(b"map")
    old = tmp_path / "alert_review_20250610.png"
    old.write_bytes(b"old")
    current = tmp_path / "alert_review_20250819_20250828.png"
    current.write_bytes(b"previous")
    if new_review:
        (output / current.name).write_bytes(b"new")
    other = ["alert_review_notes.png", "season_jump_review.png", "alert_review_20250610.csv"]
    for name in other:
        (tmp_path / name).write_bytes(b"keep")
    report.publish_figures(output)
    assert not old.exists()
    if new_review:
        assert current.read_bytes() == b"new"
    else:
        assert not current.exists()
    assert all((tmp_path / name).read_bytes() == b"keep" for name in other)


def test_hazy_rows_are_not_mistaken_for_stale_statistics(review_windows, tmp_path):
    # Put both fields in one window so the hazy field is checked on a date that is still shown.
    review_windows[2]["period_end"] = pd.Timestamp("2025-06-29")
    path = tmp_path / "field_observations.parquet"
    rows = pd.read_parquet(path)
    hazy = rows.field_id.eq("a") & rows.acquisition_date.eq("2025-06-21")
    rows.loc[hazy, ["haze", "quality_pass"]] = [True, False]
    rows.to_parquet(path)
    report.imagery_review(*review_windows)
    rows.loc[hazy, "haze"] = False
    rows.to_parquet(path)
    with pytest.raises(SystemExit, match="Stale field statistics"):
        report.imagery_review(*review_windows)
