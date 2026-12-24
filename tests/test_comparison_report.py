import pandas as pd

from src.comparison_report import alert_changes


def test_only_changed_active_periods_are_listed():
    start = pd.date_range("2025-06-01", periods=3, freq="10D")
    before = pd.DataFrame(dict(field_id="a", period_start=start, ndvi_median=0.5, anomaly=-0.2, robust_z=-3.0,
                               alert_status=["watch", "watch", "normal"], season_stage=["active", "active", "late"]))
    after = before.sample(frac=1, random_state=1).assign(alert_status=lambda x: x.alert_status.where(
        x.period_start.eq(start[0]), "insufficient data"))
    changes = alert_changes(before, after, pd.DataFrame(dict(field_id=["a"], sample_rank=[7])))
    assert changes.period_start.tolist() == [start[1]]
    assert changes.sample_rank.tolist() == [7]
    assert (changes.alert_status_v1.item(), changes.alert_status_v2.item()) == ("watch", "insufficient data")
