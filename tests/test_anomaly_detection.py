import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import PERSISTENT, add_evidence, detect, rank_episodes


RULES = dict(active_start="2025-06-01", active_end="2025-08-31", minimum_peers=3,
             mad_floor=0.001, anomaly_threshold=-0.15, robust_z_threshold=-2,
             persistent_periods=2)


def series(values, peers=(0.7, 0.75, 0.8), start="2025-06-01"):
    frames = []
    for day, value in zip(pd.date_range(start, periods=len(values), freq="10D"), values):
        frames.append(pd.DataFrame(dict(field_id=range(len(peers) + 1), period_start=day,
                                        period_end=day + pd.Timedelta(days=9),
                                        ndvi_median=[value, *peers])))
    return pd.concat(frames, ignore_index=True)


def test_exclude_self_and_ignore_missing_peers():
    rows = detect(series([0.5], peers=(0.7, 0.75, 0.8, np.nan)), RULES)
    row = rows.iloc[0]
    assert row.peer_count == 3
    assert row.peer_median == 0.75
    assert row.mad == pytest.approx(0.05)
    assert row.anomaly == -0.25
    assert row.robust_z == pytest.approx(-3.37245)
    assert row.alert_status == "watch"
    assert rows.iloc[-1].peer_count == 4
    assert rows.iloc[-1].quality_status == "missing observation"


@pytest.mark.parametrize("peers,reason", [
    ((0.7, 0.8, np.nan), "insufficient peers"),
    ((0.8, 0.8, 0.9), "unstable MAD"),
    ((0.7999, 0.8, 0.8001), "unstable MAD"),
])
def test_unavailable_scores(peers, reason):
    row = detect(series([0.3], peers), RULES).iloc[0]
    assert row.quality_status == reason
    assert row.alert_status == "insufficient data"
    assert np.isnan(row.robust_z)
    if reason == "unstable MAD":
        assert row.anomaly == -0.5
    else:
        assert np.isnan(row.peer_median)


def test_both_thresholds_required_and_empty_ranking():
    for peers in [(0.5, 0.75, 1.0), (0.59, 0.6, 0.61)]:
        alerts = detect(series([0.5], peers), RULES)
        assert alerts.iloc[0].alert_status == "normal"
        assert rank_episodes(alerts).empty


def test_chronology_gaps_and_episode_ranking():
    data = series([0.2, 0.4, 0.4, np.nan, 0.2, 0.2, 0.4, 0.3, 0.2])
    data = data[data.period_start != "2025-07-21"].sample(frac=1, random_state=7)
    alerts = detect(data, RULES)
    target = alerts[alerts.field_id == 0]
    assert target.persistence.tolist() == [1, 2, 3, 0, 1, 1, 2, 3]
    ranked = rank_episodes(alerts)
    assert ranked.status.tolist() == [PERSISTENT, PERSISTENT, "watch"]
    assert ranked.cumulative_deficit.tolist() == pytest.approx([1.35, 1.25, 0.55])
    assert ranked.period_start.iloc[0] == pd.Timestamp("2025-07-31")


def test_window_uses_midpoints_and_resets_streak():
    rules = dict(RULES, active_end="2025-06-14")
    alerts = detect(series([0.2] * 4, start="2025-05-21"), rules)
    target = alerts[alerts.field_id == 0]
    assert target.season_stage.tolist() == ["early", "active", "active", "late"]
    assert target.alert_status.tolist() == ["outside window", "watch", PERSISTENT, "outside window"]
    assert target.persistence.tolist() == [0, 1, 2, 0]


def test_duplicate_field_cannot_inflate_peer_count():
    data = series([0.4])
    with pytest.raises(ValueError, match="unique"):
        detect(pd.concat([data, data]), RULES)


def test_alerts_report_image_support_and_unassessable_watches():
    # Watch then persistent, a gap, a watch before missing data, then a watch in the last period.
    data = series([0.2, 0.2, 0.75, 0.2, np.nan, 0.75, 0.75, 0.75, 0.2])
    data["first_image"] = data.period_start + pd.Timedelta(days=8)
    data["last_image"] = data.period_start + pd.Timedelta(days=9)
    data["valid_observations"] = 2
    alerts = add_evidence(detect(data, RULES))
    target = alerts[alerts.field_id == 0].reset_index(drop=True)
    assert target.image_count[[0, 1, 3, 8]].tolist() == [2, 4, 2, 2]
    assert target.image_span_days[[0, 1]].tolist() == [1, 11]
    assert target.evidence_start[1] == pd.Timestamp("2025-06-09")
    assert target.image_count[2:3].isna().all()
    assert target.persistence_check.fillna("").tolist() == [
        "assessed", "confirmed", "", "not assessable", "", "", "", "", "not assessable"]
    episodes = rank_episodes(alerts)
    assert episodes.image_span_days.tolist()[0] == 11
    assert episodes.persistence_check.tolist() == ["confirmed", "not assessable", "not assessable"]
