import json

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import PERSISTENT
from src.download_imagery import request_hash
from src.score_isolation_forest import (
    calibrate, classify, cutoff_for_budget, frozen_selection, prepare, score_both,
)

POLICY = dict(minimum_peer_difference=0.05, recovery_change=0.05, spread_threshold=0.2)
RULES = dict(anomaly_threshold=-0.15, robust_z_threshold=-2, persistent_periods=2)


def sample(n=6):
    return pd.DataFrame(dict(
        period_start=pd.date_range("2025-06-01", periods=n, freq="10D"),
        field_id="a", split="validation", eligible=True, season_day=90,
        ndvi_median=0.6, anomaly=-0.2, robust_z=-3.0, within_field_spread=0.1,
        anomaly_change=0.0, trailing_anomaly_std=0.02,
    ))


class HighScores:
    def score_samples(self, inputs):
        assert inputs.anomaly.notna().all()
        return np.full(len(inputs), -0.9)


def test_high_scores_need_negative_direction_and_eligible_measurements():
    data = sample()
    data.loc[0, ["anomaly", "anomaly_change"]] = [-0.04, 0.1]
    data.loc[1, "anomaly"] = 0.2
    data.loc[2, ["anomaly", "within_field_spread"]] = [-0.01, 0.25]
    data.loc[3, "anomaly"] = np.nan
    data.loc[4, "anomaly_change"] = np.nan
    data.loc[5, "eligible"] = False
    result = score_both(prepare(data, POLICY), {"relative": HighScores()},
                        dict(baseline_rules=RULES, variant="relative", cutoff=0.5))
    ml = result[result.method.eq("relative")].reset_index(drop=True)
    assert ml.direction.tolist() == ["recovery", "high", "wide spread", "unavailable",
                                     "negative", "unavailable"]
    assert ml.qualifying.tolist() == [False, False, False, False, True, False]
    assert not ml.loc[4, "history_complete"]
    assert result.loc[~result.eligible, "anomaly_score"].isna().all()
    assert result.loc[~result.eligible, "alert_status"].eq("insufficient data").all()


def test_budget_counts_only_negative_rows_and_never_splits_ties():
    data = prepare(sample(4), POLICY).assign(anomaly_score=[0.4, 0.7, 0.7, 0.99])
    data.loc[3, "direction"] = "high"
    for budget, expected in [(0, 0), (1, 0), (2, 2), (3, 3)]:
        cutoff = cutoff_for_budget(data, budget)
        assert classify(data, cutoff, 2).qualifying.sum() == expected


def test_both_methods_restart_at_missing_periods_split_boundaries_and_gaps():
    data = sample(8)
    data.loc[2, "eligible"] = False
    data.loc[4:, "split"] = "time_test"
    result = score_both(prepare(data.drop(index=6), POLICY), {"relative": HighScores()},
                        dict(baseline_rules=RULES, variant="relative", cutoff=0.5))
    for _, group in result.groupby("method"):
        assert group.sort_values("period_start").persistence.tolist() == [1, 2, 0, 1, 1, 2, 1]
        assert group.alert_status.eq(PERSISTENT).sum() == 2


def test_event_versions_and_overlapping_copies_have_independent_streaks():
    data = pd.concat([sample(2).assign(event_id=e, version=v)
                      for e in ["a", "b"] for v in ["original", "injected"]], ignore_index=True)
    result = classify(prepare(data, POLICY).assign(anomaly_score=0.8), 0.5, 2)
    assert result.persistence.tolist() == [1, 2] * 4


@pytest.mark.parametrize("bad_input", [0, 1, 2])
def test_calibration_refuses_either_holdout(bad_input):
    frames = [sample() for _ in range(3)]
    frames[bad_input].loc[0, "split"] = "time_test" if bad_input else "field_test"
    with pytest.raises(ValueError, match="validation"):
        calibrate(*frames, {}, RULES)


def test_scoring_requires_unchanged_frozen_choice_and_model(tmp_path):
    path = tmp_path / "choice.json"
    decision = dict(model_sha256="abc", cutoff=0.5)
    saved = dict(decision, decision_key=request_hash(decision))
    path.write_text(json.dumps(saved))
    assert frozen_selection(path, {"model_sha256": "abc"}) == decision
    with pytest.raises(SystemExit, match="stale"):
        frozen_selection(path, {"model_sha256": "def"})
    path.write_text(json.dumps(dict(saved, cutoff=0.4)))
    with pytest.raises(SystemExit, match="changed"):
        frozen_selection(path, {"model_sha256": "abc"})


def test_continuing_deficit_takes_priority_over_recovery():
    data = sample(4).assign(anomaly=[-0.2, -0.05, -0.04, 0.2], anomaly_change=0.1)
    assert prepare(data, POLICY).direction.tolist() == ["negative", "negative", "recovery", "high"]
