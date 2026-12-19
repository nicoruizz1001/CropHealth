"""End-to-end safeguards for the paired comparison, including file isolation."""

import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from src import anomaly_detection, benchmark, benchmark_baseline, benchmark_injection, features
from src import score_isolation_forest as scoring
from src import train_isolation_forest as training
from src import validate_benchmark as audit
from src import validation_sensitivity as sensitivity
from src.download_imagery import request_hash, sha256
from src.evaluate_holdouts import evaluate
from src.field_aggregation import composites
from src.field_selection import read_project


def write_inset_inputs(tmp_path, monkeypatch, project, fields, raw):
    """Give each field a 14 x 14 constant tile with 144 interior pixels at 10 m."""
    grid = sensitivity.Grid("EPSG:32615", 440000, 4657000, 10, 96, 16)
    project["study_area"]["analysis_crs"] = grid.crs
    boxes = [box(x, grid.top - 150, x + 140, grid.top - 10)
             for x in range(440010, 440970, 160)]
    gpkg = tmp_path / "fields.gpkg"
    gpd.GeoDataFrame(fields, geometry=boxes, crs=grid.crs).to_file(gpkg, layer="original")
    manifest = {"grid": vars(grid), "observations": {}}
    summary = {}
    for day, rows in raw.groupby("acquisition_date"):
        date = day.strftime("%Y-%m-%d")
        image = np.tile(np.repeat(rows.ndvi_median.to_numpy(), 16), (16, 1))
        files = {}
        for name, band, data in (("ndvi", "NDVI", image),
                                 ("mask", "mask_reason", np.zeros_like(image, dtype="uint8"))):
            path = tmp_path / f"{date}_{name}.tif"
            with rasterio.open(path, "w", driver="GTiff", count=1, dtype=data.dtype,
                               width=grid.width, height=grid.height, crs=grid.crs,
                               transform=grid.transform) as dst:
                dst.write(data, 1)
                dst.set_band_description(1, band)
                dst.update_tags(acquisition_date=date, product_ids="p")
            files[name] = dict(path=str(path), sha256=sha256(path))
        source = dict(status="ok", files={}, grid=vars(grid), product_ids=["p"])
        manifest["observations"][date] = source
        key = sensitivity.processing_key(source, project, sha256(gpkg))
        summary[date] = dict(date=date, files=files, processing_key=key, product_ids=["p"])
    monkeypatch.setattr(sensitivity, "load_manifest", lambda: manifest)
    monkeypatch.setattr(sensitivity, "SUMMARY", tmp_path / "summary.json")
    sensitivity.SUMMARY.write_text(json.dumps(summary))


@pytest.fixture
def temporary_pipeline(tmp_path, monkeypatch):
    project = read_project()
    project["season"] = dict(start="2025-06-01", end="2025-08-09")
    project["anomaly_detection"].update(minimum_peers=3)
    project["benchmark"].update(active_periods=dict(train=3, validation=2, time_test=2),
                                decline_magnitudes=[0.1], durations_periods=[1, 2])
    project["isolation_forest"]["n_estimators"] = 8
    results = tmp_path / "results"
    for module in (anomaly_detection, benchmark, benchmark_baseline, benchmark_injection,
                   features, training, scoring, audit):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
        monkeypatch.setattr(module, "read_project", lambda: project)
        if hasattr(module, "RESULTS"):
            monkeypatch.setattr(module, "RESULTS", results)
    monkeypatch.setattr(scoring, "OUTPUT", tmp_path / "benchmark")
    monkeypatch.setattr(scoring, "DECISION", results / "isolation_forest_selection.json")
    monkeypatch.setattr(sensitivity, "PROCESSED", tmp_path)

    fields = pd.DataFrame(dict(field_id=list("abcdef"), sample_rank=range(1, 7),
                               crop_class=project["crop"]["cdl_class"]))
    fields.to_parquet(tmp_path / "fields.parquet")
    dates = pd.date_range(project["season"]["start"], periods=7, freq="10D")
    raw = fields.merge(pd.DataFrame({"acquisition_date": dates}), how="cross")
    raw["ndvi_median"] = 0.34 + raw.sample_rank * 0.07 + raw.acquisition_date.dt.day * 0.001
    raw = raw.assign(ndvi_p10=raw.ndvi_median, ndvi_p90=raw.ndvi_median, corn_fraction=0.99,
                     quality_pass=True, valid_fraction=1.0, valid_pixels=144, temporal_dip=False)
    write_inset_inputs(tmp_path, monkeypatch, project, fields, raw)
    raw.loc[raw.acquisition_date.eq(dates[2]) & raw.field_id.eq("a"), "temporal_dip"] = True
    raw.to_parquet(tmp_path / "field_observations.parquet")
    composites(raw, **project["season"]).to_parquet(tmp_path / "field_timeseries.parquet")
    anomaly_detection.main()
    protected = [tmp_path / name for name in ("field_observations.parquet", "field_timeseries.parquet",
                                              "field_alerts.parquet")] + [results / "ranked_alerts.csv"]
    initial = {p: sha256(p) for p in protected}
    for stage in (benchmark, benchmark_baseline, benchmark_injection, features, training):
        stage.main()
    for action in ("calibrate", "score"):
        monkeypatch.setattr(sys, "argv", ["score_isolation_forest", action])
        scoring.main()
    return project, dates, raw, initial


def test_pipeline_replays_frozen_holdouts_without_changing_real_data(temporary_pipeline):
    project, dates, raw, initial = temporary_pipeline
    counts, metrics, *_ = evaluate(*audit.validate())
    assert set(counts.split) == {"time_test", "field_test"}
    assert metrics.groupby("split").method.nunique().eq(2).all()
    # Six complete fields, one reserved, one magnitude and windows of length 1 or 2.
    n_fields, n_dates = raw.field_id.nunique(), raw.acquisition_date.nunique()
    for split, fields_used, periods in (("time_test", n_fields - 1, 2), ("field_test", 1, n_dates)):
        row = counts.set_index("split").loc[split]
        assert row.eligible_field_periods == fields_used * periods
        assert row.paired_events == fields_used * (periods + periods - 1)
        assert metrics.loc[metrics.split.eq(split), "eligible_events"].eq(row.paired_events).all()
    assert initial == {p: sha256(p) for p in initial}
    local = pd.read_parquet(scoring.OUTPUT / "field_observations.parquet")
    assert not local.temporal_dip.any() and raw.temporal_dip.any()

    plan, _ = benchmark_baseline.load_benchmark(project)
    real, _ = training.load_features(project, plan)
    # Simulate a feature using the next period's imagery, outside the first cutoff.
    future = raw.acquisition_date.eq(dates[1]) & raw.field_id.eq("a")
    real.loc[real.field_id.eq("a") & real.period_start.eq(dates[0]), "ndvi_median"] = (
        raw.loc[future, "ndvi_median"].iloc[0])
    with pytest.raises(ValueError, match="Features at 2025-06-10"):
        audit.check_cutoffs(raw, real, plan, project["season"])


def test_sensitivity_replays_defaults_and_isolates_a_single_change(temporary_pipeline, monkeypatch):
    project, _, _, initial = temporary_pipeline
    plan, _ = benchmark_baseline.load_benchmark(project)
    # Five development fields allow at most four peers per target.
    monkeypatch.setattr(sensitivity, "MEASUREMENT_GRID", (("minimum_peers", (3,)),))
    first, decision, curve = sensitivity.sensitivity(project, plan, include_curve=True)
    baseline = first[first.setting.eq("baseline")].set_index("method")
    assert baseline.eligible.tolist() == [10, 10]
    assert baseline.events.tolist() == [15, 15]
    assert baseline.persistence_evaluable.tolist() == [5, 5]
    for point in curve[curve.frozen].itertuples():
        assert point.reviews == baseline.loc[point.method, "reviews"]
        assert point.warnings == baseline.loc[point.method, "warnings"]
        assert point.persistent == baseline.loc[point.method, "persistent"]
    monkeypatch.setattr(sensitivity, "DECISION_GRID", tuple(
        (k, (0.99, 0.45) if k == "cutoff" else v) for k, v in sensitivity.DECISION_GRID))
    second, unchanged = sensitivity.sensitivity(project, plan)
    assert decision == unchanged and initial == {p: sha256(p) for p in initial}
    changed = first.setting.eq("cutoff") & first.value.eq(0.40)
    assert changed.sum() == 1 and second.loc[changed, "value"].item() == 0.99
    assert first.loc[changed, "warnings"].item() > second.loc[changed, "warnings"].item() == 0
    pd.testing.assert_frame_equal(first[~changed], second[~changed], check_exact=True)


def test_calendar_requires_gaps_to_break_history():
    rows = pd.DataFrame(dict(field_id="a", period_start=pd.date_range("2025-06-01", periods=5, freq="10D"),
                             anomaly=[0.0, np.nan, 0.2, 0.3, 0.4],
                             anomaly_change=[np.nan, np.nan, np.nan, 0.1, 0.1],
                             trailing_anomaly_std=[np.nan] * 4 + [np.std([0.2, 0.3, 0.4])]))
    audit.check_history(rows)
    with pytest.raises(ValueError, match="calendar"):
        audit.check_history(rows.drop(index=1))
    rows.loc[2, "anomaly_change"] = 0.2
    with pytest.raises(ValueError, match="anomaly_change"):
        audit.check_history(rows)


@pytest.mark.parametrize("change", ["missing", "duplicate", "eligibility", "score", "decision"])
def test_audit_rejects_misaligned_or_modified_predictions(change, monkeypatch):
    inputs = pd.DataFrame({"field_id": ["a", "b"], "eligible": [True, False]})
    decision = {"variant": "relative"}
    expected = pd.concat([inputs.assign(method=m, anomaly_score=[0.2, np.nan])
                          for m in (scoring.METHOD, "relative")], ignore_index=True)
    saved = expected.copy()
    saved.attrs["decision_key"] = request_hash(decision)
    monkeypatch.setattr(scoring, "score_both", lambda *args: expected)
    if change == "missing":
        saved = saved.iloc[:-1]
    elif change == "duplicate":
        saved.loc[3, "field_id"] = "a"
    elif change == "eligibility":
        saved.loc[3, "eligible"] = True
    elif change == "score":
        saved.loc[2, "anomaly_score"] += 1e-10
    else:
        saved.attrs["decision_key"] = "obsolete"
    with pytest.raises(ValueError, match="evaluation inputs|Frozen scores|Stale holdout"):
        audit.check_scores(saved, inputs, {}, decision, ["field_id"])


@pytest.fixture
def split_rows():
    starts = pd.date_range("2025-06-01", periods=3, freq="10D")
    return pd.DataFrame(dict(field_id="a", split=["train", "validation", "time_test"],
                             reserved_field=False, period_start=starts, eligible=False,
                             period_end=starts + pd.Timedelta(days=9)))


@pytest.mark.parametrize("split", ["train", "validation", "time_test"])
def test_reserved_field_cannot_enter_development_dates(split_rows, split):
    split_rows.loc[split_rows.split.eq(split), "field_id"] = "reserved"
    with pytest.raises(ValueError, match="Reserved field"):
        audit.check_overlap(split_rows, {"reserved_fields": ["reserved"]})


@pytest.mark.parametrize("boundary", [0, 1])
def test_inclusive_date_ranges_cannot_overlap_even_for_excluded_rows(split_rows, boundary):
    plan = {"reserved_fields": []}
    audit.check_overlap(split_rows, plan)
    split_rows.loc[boundary, "period_end"] = split_rows.loc[boundary + 1, "period_start"]
    with pytest.raises(ValueError, match="overlapping dates"):
        audit.check_overlap(split_rows, plan)


def test_peer_check_excludes_target_and_reserved_fields():
    plan = {"development_fields": list("abc"), "baseline_rules": {"minimum_peers": 2, "mad_floor": 0.125}}
    rows = pd.DataFrame(dict(field_id=list("abcd"), period_start=pd.Timestamp("2025-06-01"),
                             ndvi_median=[0.25, 0.5, 0.75, 0.0], peer_count=[2, 2, 2, 3],
                             peer_median=[0.625, 0.5, 0.375, 0.5], mad=[0.125, 0.25, 0.125, 0.25],
                             robust_z=[np.nan, 0, np.nan, -1.34898]))
    audit.check_peers(rows, plan)
    with pytest.raises(ValueError, match="peers"):
        audit.check_peers(rows.assign(peer_count=3), plan)
    with pytest.raises(ValueError, match="peers"):
        audit.check_peers(rows.assign(peer_median=0.5), plan)
    with pytest.raises(ValueError, match="peers"):
        audit.check_peers(rows.assign(mad=0.25), plan)
    with pytest.raises(ValueError, match="MAD floor"):
        audit.check_peers(rows.assign(robust_z=0), plan)
