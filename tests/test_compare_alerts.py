import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import PERSISTENT
from src.benchmark_injection import METHOD
from src.compare_alerts import compare
from src import validation_sensitivity as sensitivity
from src.validation_sensitivity import rebuild, summarize, validation_scores


def sample():
    rows = []
    for split in ("time_test", "field_test"):
        for method in (METHOD, "relative"):
            for i in range(5):
                flag = split == "time_test" and i in (0, 1 if method == METHOD else 2)
                rows.append(dict(split=split, method=method, field_id=f"f{i}",
                                 period_start=pd.Timestamp("2025-08-09"), period_end=pd.Timestamp("2025-08-18"),
                                 eligible=i < 4, quality_status="ok" if i < 4 else "missing observation",
                                 ndvi_median=0.5, anomaly=-0.2, robust_z=-3, anomaly_change=-0.1,
                                 history_complete=True, direction="negative",
                                 qualifying=flag, alert_status=(PERSISTENT if i == 0 else "watch")
                                 if flag else "normal", anomaly_score=i / 10 if i < 4 else np.nan))
    return pd.DataFrame(rows)


def test_holdout_cases_align_by_key_count_exclusions_and_preserve_empty_union():
    workload, overlap, cases = compare(sample().sample(frac=1, random_state=1), "relative")
    later = overlap.set_index("split").loc["time_test"]
    assert (later.eligible, later.both, later.rule_only, later.forest_only) == (4, 1, 1, 1)
    assert (later.neither, later.unavailable, later.union) == (1, 1, 3)
    assert later.jaccard == pytest.approx(1 / 3)
    assert np.isnan(overlap.set_index("split").loc["field_test", "jaccard"])
    assert cases[cases.split.eq("time_test")].agreement.tolist() == [
        "both", "rule_only", "forest_only", "neither", "unavailable"]
    assert len(cases) == 10
    for row in workload[workload.split.eq("time_test")].itertuples():
        assert (row.reviews, row.watches, row.persistent, row.fields_reviewed) == (2, 1, 1, 2)
        assert row.median == pytest.approx(0.15)
        assert row.review_rate == 0.5


@pytest.mark.parametrize("error", ["missing", "duplicate", "synthetic", "eligibility"])
def test_comparison_rejects_wrong_or_unpaired_rows(error):
    rows = sample()
    if error == "missing":
        rows = rows.iloc[1:]
    elif error == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]])
    elif error == "synthetic":
        rows["event_id"] = "injected"
    else:
        rows.loc[3, "eligible"] = False
    with pytest.raises(ValueError):
        compare(rows, "relative")


@pytest.mark.parametrize("part", [0, 1])
@pytest.mark.parametrize("split", ["time_test", "field_test", "train"])
def test_sensitivity_refuses_nonvalidation_targets_before_scoring(part, split):
    frames = [pd.DataFrame({"split": ["validation"], "reserved_field": [False]}) for _ in range(2)]
    frames[part].loc[0, "split"] = split
    with pytest.raises(ValueError, match="validation rows only"):
        validation_scores(*frames, {}, {})


def test_sensitivity_uses_common_events_and_does_not_call_short_events_misses():
    base = pd.DataFrame(dict(warning=[True, True, False], original=False, can_persist=[True, False, False],
                             duration=[2, 1, 1], persistent=[True, False, False]), index=list("abc"))
    events = base.loc[["b", "c"]].assign(warning=[False, True])
    rows = pd.DataFrame({"qualifying": [True, False], "alert_status": ["watch", "normal"]})
    result, = summarize("minimum_peers", 45,
                        {METHOD: (rows, events)}, {METHOD: (rows, base)})
    assert result["matched_baseline_rate"] == 0.5
    assert result["warnings_gained"] == result["warnings_lost"] == result["excluded_events"] == 1
    assert result["persistence_evaluable"] == 0
    assert np.isnan(result["persistence_rate"])


def validation_data():
    dates = pd.date_range("2025-06-01", periods=4, freq="10D")
    calendar = [dict(start=str(d.date()), development_split="validation") for d in dates[-2:]]
    plan = dict(development_fields=list("abcd"), reserved_fields=["e"], active_periods=calendar,
                baseline_rules=dict(minimum_peers=2, mad_floor=0.001, persistent_periods=2,
                                    active_start="2025-06-01", active_end="2025-08-31",
                                    anomaly_threshold=-0.15, robust_z_threshold=-2))
    span = dict(start=dates[0], end=dates[-1] + pd.Timedelta(days=9))
    project = dict(season=span, thresholds=dict(minimum_valid_pixels=100,
                   minimum_valid_pixel_coverage=0.8, temporal_dip_drop=0.1, temporal_dip_window_days=10))
    policy = dict(minimum_peer_difference=0.05, recovery_change=0.05, spread_threshold=0.3)
    fields = pd.DataFrame(dict(field_id=list("abcd"), ndvi_median=[0.5, 0.6, 0.7, 0.8]))
    raw = fields.merge(pd.DataFrame({"acquisition_date": dates}), how="cross")
    raw = raw.assign(valid_pixels=200, valid_fraction=1.0, ndvi_p10=0.4, ndvi_p90=0.6)
    pairs = pd.DataFrame([dict(event_id="pair", field_id="a", period_start=date, offset=i,
                               split="validation", magnitude=0.1, version=version)
                          for version in ["original", "injected"] for i, date in enumerate(dates[-2:])])
    return raw, span, plan, project, policy, pairs


def test_rebuild_uses_unchanged_target_peers_and_recomputes_lags_and_coverage():
    raw, *args = validation_data()
    rows, pairs = rebuild(raw, *args)
    assert rows.split.eq("validation").all() and len(rows) == 8
    injected = pairs[pairs.version.eq("injected")]
    assert injected.anomaly.tolist() == pytest.approx([-0.3, -0.3])
    assert injected.anomaly_change.tolist() == pytest.approx([-0.1, 0])
    assert injected.robust_z.tolist() == pytest.approx([-0.67449 * 3] * 2)
    raw.loc[0:3, "valid_fraction"] = 0.85
    assert len(rebuild(raw, *args)[1]) == 4
    strict, excluded = rebuild(raw, *args, minimum_valid_pixel_coverage=0.9)
    assert strict.eligible.sum() == 6 and excluded.empty


@pytest.mark.parametrize("change", ["reserved", "future", "event"])
def test_rebuild_rejects_holdout_data_before_aggregation(change):
    raw, *args = validation_data()
    if change == "reserved":
        raw.loc[0, "field_id"] = "e"
    elif change == "future":
        raw.loc[0, "acquisition_date"] = args[0]["end"] + pd.Timedelta(days=1)
    else:
        args[-1].loc[0, "split"] = "field_test"
    with pytest.raises(ValueError, match="development data"):
        rebuild(raw, *args)


@pytest.mark.parametrize("column", ["ndvi_median", "ndvi_p10", "ndvi_p90", "valid_fraction", "valid_pixels"])
def test_configured_inset_must_match_exactly(monkeypatch, column):
    raw, _, _, project, _, _ = validation_data()
    project["thresholds"]["field_inset_m"] = 12
    measured = raw.copy()

    def replay(config, original, distances):
        assert distances == (12,)
        return {12: measured}

    monkeypatch.setattr(sensitivity, "inset_observations", replay)
    sensitivity.verify_inset(project, raw)
    measured.loc[0, column] += 1 if column == "valid_pixels" else 1e-12
    with pytest.raises(ValueError, match="Configured inset"):
        sensitivity.verify_inset(project, raw)


def test_recovery_alternative_keeps_strong_deficits_negative_only_in_validation():
    _, _, _, _, policy, _ = validation_data()
    data = pd.DataFrame(dict(anomaly=[-0.20, -0.05, -0.04, -0.20], eligible=[True, True, True, False],
                             anomaly_change=0.07, within_field_spread=0.05))
    baseline = sensitivity.validation_direction(data, policy)
    alt = sensitivity.validation_direction(data, dict(policy, recovery_only_above_deficit=True))
    assert baseline.direction.tolist() == ["recovery", "recovery", "recovery", "unavailable"]
    assert alt.direction.tolist() == ["negative", "negative", "recovery", "unavailable"]
    assert "direction" not in data
