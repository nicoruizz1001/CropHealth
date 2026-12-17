import numpy as np
import pandas as pd
import pytest

from src.benchmark import assign_splits
from src.benchmark_injection import (
    baseline_scorer, candidate_windows, endpoints, inject, make_events, score_events,
    summarize, window_counts, workload,
)

SPLITS = ["train", "train", "validation", "validation", "time_test", "time_test"]


def inputs():
    """16 development fields at 0.70-0.84, two reserved fields, one context period first."""
    starts = pd.date_range("2025-05-22", periods=7, freq="10D")
    ends = starts + pd.Timedelta(days=9)
    plan = {
        "development_fields": list(range(16)),
        "reserved_fields": [16, 17],
        "baseline_rules": dict(active_start="2025-06-01", active_end="2025-08-31",
                               minimum_peers=15, mad_floor=0.001, anomaly_threshold=-0.15,
                               robust_z_threshold=-2, persistent_periods=2),
        "active_periods": [
            dict(start=str(s.date()), end=str(e.date()), development_split=split)
            for s, e, split in zip(starts[1:], ends[1:], SPLITS)
        ],
        "decline_magnitudes": [0.05, 0.10, 0.20],
        "durations_periods": [1, 2, 3],
    }
    fields = pd.DataFrame({"field_id": range(18),
                           "ndvi_median": [*np.linspace(0.70, 0.84, 16), 0.77, 0.77]})
    periods = pd.DataFrame({"period_start": starts, "period_end": ends})
    data = assign_splits(fields.merge(periods, how="cross"), plan)
    mid = data.period_start + (data.period_end - data.period_start) / 2
    data["season_stage"] = np.where(mid < pd.Timestamp("2025-06-01"), "early", "active")
    return data, plan


def windows_for(data, plan):
    active = data[data.season_stage.eq("active")].reset_index(drop=True)
    return active, candidate_windows(baseline_scorer(plan)(active), plan["durations_periods"])


def test_windows_stay_inside_holdouts_and_record_exclusions():
    data, plan = inputs()
    dates = sorted(data.period_start.unique())
    data.loc[data.field_id.eq(3) & data.period_start.eq(dates[3]), "ndvi_median"] = np.nan
    # Two missing development peers leave 14 references for every target in that period.
    data.loc[data.field_id.isin([1, 2]) & data.period_start.eq(dates[5]), "ndvi_median"] = np.nan
    _, windows = windows_for(data, plan)
    assert set(windows.split) == {"validation", "time_test", "field_test"}
    assert not windows.period_start.eq(dates[0]).any()  # Context is never a target.
    dev = windows[~windows.reserved_field]
    assert not dev.period_start.isin(dates[1:3]).any()  # Training is never injected.
    assert dev.groupby("duration").size().to_dict() == {1: 4 * 16, 2: 2 * 16}
    reserved = windows[windows.reserved_field]
    assert reserved.groupby("duration").size().to_dict() == {1: 12, 2: 10, 3: 8}
    reasons = windows.set_index(["field_id", "period_start", "duration"]).exclusion
    assert reasons[(3, dates[3], 1)] == "missing measurement"
    assert reasons[(3, dates[3], 2)] == "missing measurement"
    assert reasons[(0, dates[5], 1)] == "unscorable baseline"
    counts = window_counts(windows).set_index(["split", "duration"])
    assert counts.loc[("validation", 2), "missing measurement"] == 1
    assert counts.loc[("time_test", 1), "unscorable baseline"] == 14
    assert (counts.candidates == counts.evaluable + counts["missing measurement"]
            + counts["unscorable baseline"] + counts["calendar gap"]).all()


def test_injection_changes_only_target_window_and_never_bridges_gaps():
    data, plan = inputs()
    active, windows = windows_for(data, plan)
    events = make_events(windows, plan["decline_magnitudes"])
    assert len(events) == 3 * windows.exclusion.isna().sum()
    event = events[events.field_id.eq(16) & events.duration.eq(3)].iloc[-1]
    copy = inject(active, event)
    changed = copy.ndvi_median.ne(active.ndvi_median)
    assert changed.sum() == 3 and copy[changed].field_id.eq(16).all()
    assert np.allclose(active[changed].ndvi_median - copy[changed].ndvi_median, event.magnitude)
    assert active.ndvi_median.eq(data[data.season_stage.eq("active")].ndvi_median.values).all()
    gap = active.copy()
    gap.loc[gap.field_id.eq(16) & gap.period_start.eq(event.period_end - pd.Timedelta(days=9)),
            "ndvi_median"] = np.nan
    with pytest.raises(ValueError, match="measured"):
        inject(gap, event)


def test_reserved_injection_cannot_change_other_fields_and_rescores_target():
    data, plan = inputs()
    active, windows = windows_for(data, plan)
    events = make_events(windows, [0.20])
    event = events[events.field_id.eq(16) & events.duration.eq(2)].iloc[0]
    scorer = baseline_scorer(plan)
    before, after = scorer(active), scorer(inject(active, event))
    others = before.field_id.ne(16)
    pd.testing.assert_frame_equal(before[others], after[others])
    target = after[after.field_id.eq(16) & after.period_start.between(
        event.period_start, event.period_end)]
    assert target.qualifying.tolist() == [True, True]


def test_active_only_scores_match_full_series_scores():
    data, plan = inputs()
    scorer = baseline_scorer(plan)
    full = scorer(data)
    active = scorer(data[data.season_stage.eq("active")])
    merged = full.merge(active, on=["field_id", "period_start"], suffixes=("", "_active"))
    assert len(merged) == len(active)
    for column in ("robust_z", "persistence", "alert_status", "qualifying"):
        assert merged[column].astype(str).equals(merged[f"{column}_active"].astype(str))


def test_endpoints_detection_delay_and_paired_originals():
    data, plan = inputs()
    # Reserved field 17 already sits just over both thresholds in its last period.
    data.loc[data.field_id.eq(17) & data.period_start.eq(data.period_start.max()),
             "ndvi_median"] = 0.60
    active, windows = windows_for(data, plan)
    # Score only the reserved-field events checked below, to keep the test fast.
    events = make_events(windows[windows.reserved_field], plan["decline_magnitudes"])
    scores, original = score_events(active, events, baseline_scorer(plan), "phase6_rule")
    assert set(scores.event_id) == set(events.event_id)
    assert scores.groupby(["event_id", "version"]).size().eq(
        scores.groupby(["event_id", "version"]).offset.max() + 1).all()
    results = endpoints(scores, 2)
    summary = summarize(events, results).set_index(["split", "magnitude", "duration"])
    one = summary.loc[("field_test", 0.20, 1)]
    assert one.warnings == one.events == 12 and one.mean_warning_delay == 0
    assert np.isnan(one.persistence_rate)
    three = summary.loc[("field_test", 0.20, 3)]
    assert three.persistent == 8 and three.mean_persistence_delay == 1
    small = summary.loc[("field_test", 0.05, 2)]
    assert small.warning_misses == small.events - small.original_warnings
    assert small.new_warnings == 0
    # Field 17's final window flagged before injection: counted as original, not new.
    last = summary.loc[("field_test", 0.20, 1)]
    assert last.original_warnings == 1 and last.new_warnings == 11
    load = workload(original, "phase6_rule").set_index("split")
    assert load.loc["field_test", "flagged"] == 1
    assert load.loc["field_test", "field_periods"] == 12
    assert load.loc["validation", "flagged"] == 0


def test_delay_counts_from_onset_when_warning_comes_late():
    scores = pd.DataFrame({
        "event_id": "e", "method": "m", "version": "injected",
        "offset": [0, 1, 2], "qualifying": [False, True, True],
    })
    result = endpoints(scores, 2).iloc[0]
    assert result.warning and result.warning_delay == 1
    assert result.persistent and result.persistence_delay == 2
    broken = scores.assign(qualifying=[True, False, True])
    assert not endpoints(broken, 2).iloc[0].persistent
