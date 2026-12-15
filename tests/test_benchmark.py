import pandas as pd
import pytest

from src.anomaly_detection import detect
from src.benchmark import assign_splits, period_end_observations, split_counts, split_plan
from src.field_aggregation import composites, flag_temporal_dips

SEASON = {"start": "2025-06-01", "end": "2025-06-30"}
DIPS = {"temporal_dip_window_days": 10, "temporal_dip_drop": 0.10}
SETTINGS = {
    "reserved_field_fraction": 0.2,
    "active_periods": {"train": 5, "validation": 2, "time_test": 2},
    "decline_magnitudes": [0.05, 0.10, 0.20],
    "durations_periods": [1, 2, 3],
}


def observations(field, values):
    return pd.DataFrame({
        "field_id": field,
        "acquisition_date": pd.to_datetime(["2025-06-09", "2025-06-11", "2025-06-14",
                                            "2025-06-20", "2025-06-21"]),
        "ndvi_median": values, "quality_pass": True, "valid_fraction": 1.0,
    })


def test_cutoff_preserves_confirmed_dips_and_ignores_future_recovery():
    data = observations("a", [0.8, 0.3, 0.9, 0.4, 0.8])
    data["temporal_dip"] = flag_temporal_dips(data, DIPS)
    assert data.temporal_dip.tolist() == [False, True, False, True, False]
    frozen = period_end_observations(data, SEASON, DIPS)
    assert frozen.temporal_dip.tolist() == [False, True, False, False, False]
    assert data.temporal_dip.iloc[3]  # Retrospective input stays intact.
    row = composites(frozen, **SEASON).iloc[1]
    assert row.ndvi_median == pytest.approx(0.65)
    assert row.valid_observations == 2


def test_future_imagery_cannot_change_earlier_composites_features_or_fixed_scores():
    rules = dict(active_start=SEASON["start"], active_end=SEASON["end"], minimum_peers=3,
                 mad_floor=0.001, anomaly_threshold=-0.15, robust_z_threshold=-2,
                 persistent_periods=2)

    def run(last):
        data = pd.concat([observations("target", [0.8, 0.7, 0.85, 0.4, last]),
                          observations("b", [0.7] * 5), observations("c", [0.8] * 5),
                          observations("d", [0.9] * 5)], ignore_index=True)
        data["temporal_dip"] = flag_temporal_dips(data, DIPS)
        frozen = period_end_observations(data, SEASON, DIPS)
        rows = detect(composites(frozen, **SEASON), rules)
        # Fixed linear test model exercises a lagged input without fitting on any data.
        rows["change"] = rows.groupby("field_id").ndvi_median.diff()
        rows["score"] = 2 * rows.anomaly + rows.change
        return rows[rows.field_id == "target"].reset_index(drop=True)

    recovery, decline = run(0.95), run(0.2)
    assert recovery.iloc[1][["change", "score", "robust_z"]].notna().all()
    pd.testing.assert_frame_equal(recovery.iloc[:2], decline.iloc[:2])
    assert recovery.score.iloc[2] != decline.score.iloc[2]


def calendar(n=9):
    starts = pd.date_range("2025-05-31", periods=n, freq="10D")
    return pd.DataFrame({"period_start": starts, "period_end": starts + pd.Timedelta(days=9)})


def test_seeded_split_is_order_independent_and_holds_out_whole_fields():
    ids = [f"field-{i}" for i in range(10)]
    periods = calendar()
    plan = split_plan(ids, periods, SETTINGS, 42)
    assert plan == split_plan(ids[::-1], periods.iloc[::-1], SETTINGS, 42)
    assert len(plan["reserved_fields"]) == 2
    assert set(plan["reserved_fields"]).isdisjoint(plan["development_fields"])
    series = calendar(10).merge(pd.DataFrame({"field_id": ids}), how="cross")
    split = assign_splits(series, plan)
    for field, rows in split.groupby("field_id"):
        expected = (["field_test"] * 9 if field in plan["reserved_fields"] else
                    ["train"] * 5 + ["validation"] * 2 + ["time_test"] * 2)
        assert rows.split.tolist() == expected + ["context"]


def test_split_rejects_unplanned_dates_and_gaps():
    for periods in (calendar(8), calendar(10).drop(index=3)):
        with pytest.raises(ValueError, match="consecutive"):
            split_plan(list("abcde"), periods, SETTINGS, 42)


def test_windows_cannot_bridge_missing_values_fields_or_split_boundaries():
    periods = calendar()
    ids = list("abcde")
    split = assign_splits(periods.merge(pd.DataFrame({"field_id": ids}), how="cross"),
                          split_plan(ids, periods, SETTINGS, 42))
    split["ndvi_median"] = 0.8
    split.loc[split.period_start == periods.period_start.iloc[5], "ndvi_median"] = None
    counts = split_counts(split, [1, 2, 3]).set_index("split")
    assert counts.loc["validation", "measured"] == 4
    assert counts.loc["validation", "windows_2"] == 0
    assert counts.loc["time_test", "windows_2"] == 4
    assert counts.loc["time_test", "windows_3"] == 0
    # One held-out field with runs of five and three measured periods.
    assert counts.loc["field_test", "windows_3"] == 4
    assert counts.loc["field_test", "windows_2"] == 6
