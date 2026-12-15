import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import PERSISTENT
from src.benchmark import assign_splits
from src.benchmark_baseline import score_baseline


def inputs():
    starts = pd.date_range("2025-06-01", periods=4, freq="10D")
    ends = starts + pd.Timedelta(days=9)
    plan = {
        "development_fields": list(range(16)),
        "reserved_fields": [16, 17],
        "baseline_rules": dict(active_start="2025-06-01", active_end="2025-08-31",
                               minimum_peers=15, mad_floor=0.001, anomaly_threshold=-0.15,
                               robust_z_threshold=-2, persistent_periods=2),
        "active_periods": [
            dict(start=str(start.date()), end=str(end.date()), development_split=split)
            for start, end, split in zip(starts, ends, ["train", "train", "validation", "time_test"])
        ],
    }
    fields = pd.DataFrame({"field_id": range(18),
                           "ndvi_median": [0.2, *np.linspace(0.7, 0.84, 15), 0.1, 0.3]})
    periods = pd.DataFrame({"period_start": starts, "period_end": ends})
    return assign_splits(fields.merge(periods, how="cross"), plan), plan


def test_reserved_fields_cannot_influence_any_other_score():
    data, plan = inputs()
    before = score_baseline(data.sample(frac=1, random_state=42), plan)
    data.loc[data.field_id == 16, "ndvi_median"] = 0.99
    after = score_baseline(data, plan)
    pd.testing.assert_frame_equal(before[before.field_id != 16], after[after.field_id != 16])
    assert before.loc[before.field_id == 0, "peer_count"].eq(15).all()
    assert before.loc[before.field_id == 0, "peer_median"].iloc[0] == pytest.approx(0.77)
    assert before.loc[before.field_id == 16, "peer_count"].eq(16).all()
    assert before.loc[before.field_id == 16, "peer_median"].iloc[0] == pytest.approx(0.765)
    assert after.loc[after.field_id == 16, "alert_status"].eq("normal").all()


def test_streaks_restart_between_splits_but_reserved_fields_span_all_dates():
    data, plan = inputs()
    alerts = score_baseline(data, plan)
    assert alerts.loc[alerts.field_id == 0, "alert_status"].tolist() == [
        "watch", PERSISTENT, "watch", "watch"]
    assert alerts.loc[alerts.field_id == 16, "persistence"].tolist() == [1, 2, 3, 4]


def test_missing_development_peers_and_flat_spread_break_reserved_streak():
    data, plan = inputs()
    dates = data.period_start.unique()
    data.loc[data.period_start.eq(dates[1]) & data.field_id.isin([1, 2]), "ndvi_median"] = np.nan
    data.loc[data.period_start.eq(dates[2]) & ~data.reserved_field, "ndvi_median"] = 0.8
    alerts = score_baseline(data, plan)
    target = alerts[alerts.field_id == 16]
    assert target.quality_status.tolist() == ["ok", "insufficient peers", "unstable MAD", "ok"]
    assert target.persistence.tolist() == [1, 0, 0, 1]


def test_mismatched_saved_split_is_rejected():
    data, plan = inputs()
    data.loc[data.field_id == 16, "split"] = "train"
    with pytest.raises(ValueError, match="split labels"):
        score_baseline(data, plan)
