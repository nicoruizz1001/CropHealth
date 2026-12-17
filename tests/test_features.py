import numpy as np
import pandas as pd
import pytest

from src.benchmark_injection import METHOD
from src.features import (
    KEYS, add_history, feature_table, model_inputs, paired_features, period_spread,
    seasonality_check,
)


def sample():
    dates = pd.date_range("2025-06-01", periods=6, freq="10D")
    scores = pd.DataFrame({
        "field_id": "f", "period_start": dates, "period_end": dates + pd.Timedelta(days=9),
        "split": ["context", "train", "train", "validation", "validation", "validation"],
        "reserved_field": False, "season_stage": ["early"] + ["active"] * 5,
        "quality_status": "ok", "anomaly": [0.1, -0.1, 0.0, 0.05, 0.1, 0.15],
        "ndvi_median": [0.5, 0.5, 0.7, 0.8, 0.9, 0.95], "valid_observations": 1,
        "mean_valid_fraction": 0.75, "max_valid_fraction": 1.0, "peer_count": 20,
    })
    spread = scores.set_index(KEYS)[[]].assign(within_field_spread=0.12, contributing_dates=1)
    return feature_table(scores, spread, dates[0])


def test_spread_only_uses_contributing_dates_on_the_fixed_grid():
    obs = pd.DataFrame({
        "field_id": "a", "acquisition_date": pd.to_datetime(
            ["2025-06-01", "2025-06-04", "2025-06-07", "2025-06-10", "2025-06-11"]),
        "quality_pass": [True, False, True, True, True],
        "temporal_dip": [False, False, True, False, False],
        "ndvi_p90": [0.9, 1, 1, 0.8, 0.8], "ndvi_p10": [0.8, 0, 0, 0.5, 0.4],
    })
    result = period_spread(obs, "2025-06-01")
    assert result.contributing_dates.tolist() == [2, 1]
    assert result.within_field_spread.tolist() == pytest.approx([0.2, 0.4])


def test_history_respects_calendar_field_and_future_changes():
    data = sample()
    assert not data.eligible.iloc[0]
    assert data.anomaly_change.iloc[1] == pytest.approx(-0.2)
    assert data.trailing_anomaly_std.iloc[2] == pytest.approx(np.sqrt(0.02 / 3))
    changed = data.copy()
    changed.loc[5, "anomaly"] = -0.9
    other = changed.assign(field_id="other", anomaly=0.75)
    history = pd.concat([changed, other]).sample(frac=1, random_state=42).set_index(KEYS).anomaly
    earlier = add_history(changed.iloc[:5], history)
    pd.testing.assert_frame_equal(earlier, data.iloc[:5])
    for missing in (changed.drop(index=2), changed.assign(anomaly=changed.anomaly.mask(changed.index == 2))):
        output = add_history(missing, missing.set_index(KEYS).anomaly)
        assert np.isnan(output.loc[3, "anomaly_change"])
        assert np.isnan(output.loc[4, "trailing_anomaly_std"])
        assert np.isfinite(output.loc[5, "trailing_anomaly_std"])


def test_injected_lags_match_independent_full_trajectory_for_each_version():
    data = sample()
    event = pd.DataFrame([dict(event_id="a", field_id="f", magnitude=0.2,
                               period_start=data.period_start.iloc[3], duration=3)])
    scores = []
    expected = {}
    for version, drop in [("original", 0), ("injected", 0.2)]:
        copy = data.copy()
        copy.loc[3:, ["anomaly", "ndvi_median"]] -= drop
        expected[version] = add_history(copy, copy.set_index(KEYS).anomaly).iloc[3:]
        scores.append(copy.iloc[3:].assign(offset=[0, 1, 2], event_id="a", method=METHOD,
                                           version=version))
    rows = paired_features(data, event, pd.concat(scores))
    for version, group in rows.groupby("version"):
        pd.testing.assert_frame_equal(model_inputs(group, "augmented").reset_index(drop=True),
                                      model_inputs(expected[version], "augmented").reset_index(drop=True))
    with pytest.raises(ValueError, match="Incomplete"):
        paired_features(data, event, scores[0])


def test_model_inputs_exclude_diagnostics_and_identifiers():
    rows = sample().assign(event_id="unsafe", alert_status="watch", offset=1, magnitude=0.2)
    assert model_inputs(rows).columns.tolist() == [
        "anomaly", "anomaly_change", "trailing_anomaly_std", "within_field_spread"]
    assert model_inputs(rows, "augmented").columns.tolist() == [
        *model_inputs(rows).columns, "ndvi_median", "season_day"]


def test_diagnostic_fits_on_train_only_and_ignores_both_test_sets():
    rows = sample()
    rows.loc[3, "split"] = "train"
    first = seasonality_check(rows)
    rows.loc[5, "ndvi_median"] = 0.1
    tests = [rows.assign(split=s, anomaly=0.99) for s in ("field_test", "time_test")]
    second = seasonality_check(pd.concat([rows, *tests]))
    pd.testing.assert_frame_equal(first[first.period_start < rows.period_start.iloc[5]],
                                  second[second.period_start < rows.period_start.iloc[5]])
    assert set(second.split) == {"train", "validation"}
    assert not first.equals(second)
