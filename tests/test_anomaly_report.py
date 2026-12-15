import pandas as pd
import pytest

from src import anomaly_detection as detection
from src import anomaly_report as report
from src.anomaly_detection import PERSISTENT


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
    (tmp_path / "fields.gpkg").write_bytes(b"geometry")
    fields.to_parquet(tmp_path / "field_observations.parquet")
    pd.DataFrame({"field_id": ["a"], "period_start": ["2025-06-01"],
                  "period_end": ["2025-06-10"], "ndvi_median": [0.8]}).to_parquet(
        tmp_path / "field_timeseries.parquet")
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


@pytest.mark.parametrize("new_review", [True, False])
def test_publish_removes_only_obsolete_generated_images(tmp_path, monkeypatch, new_review):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    output = tmp_path / "staging"
    output.mkdir()
    (output / "anomaly_map.png").write_bytes(b"map")
    old = tmp_path / "alert_review_20250610.png"
    old.write_bytes(b"old")
    current = tmp_path / "alert_review_20250819.png"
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
