import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmark_injection import METHOD
from src.download_imagery import request_hash, sha256
from src.evaluate_holdouts import (REPORTS, bootstrap_rates, evaluate, full_season_prior,
                                   paired_outcomes, publish, rank_at_budget, recovery_counts)


@pytest.fixture
def holdouts():
    plan = {"seed": 42, "baseline_rules": {"persistent_periods": 2}}
    windows, scores, pairs = [], [], []
    for split in ("time_test", "field_test"):
        start = pd.Timestamp("2025-08-09" if split == "time_test" else "2025-06-10")
        for reason in (None, None, "missing measurement", "unscorable baseline", "calendar gap"):
            windows.append(dict(split=split, exclusion=reason))
        for method in (METHOD, "relative"):
            for field, valid in (("a", True), ("b", split == "time_test"), ("c", False)):
                reason = "insufficient peers" if field == "c" else "missing observation"
                scores.append(dict(split=split, method=method, field_id=field, period_start=start,
                                   period_end=start + pd.Timedelta(days=9), eligible=valid,
                                   quality_status="ok" if valid else reason,
                                   qualifying=valid and method == "relative"))
            for duration in (1, 2):
                for version in ("original", "injected"):
                    for offset in range(duration):
                        flag = (split == "time_test" and method == "relative"
                                and (version == "injected" or duration == 1))
                        pairs.append(dict(split=split, method=method, version=version, offset=offset,
                                          field_id="a", magnitude=0.1, duration=duration,
                                          onset=start, history_complete=True,
                                          event_id=f"{split}-{duration}", eligible=True, qualifying=flag))
    return plan, pd.DataFrame(windows), pd.DataFrame(scores), pd.DataFrame(pairs)


def test_separate_counts_for_fields_windows_and_paired_events(holdouts):
    counts, results, cells, *_ = evaluate(*holdouts)
    field = counts.set_index("split").loc["field_test"]
    assert (field.fields, field.eligible_fields, field.eligible_periods) == (3, 1, 1)
    assert (field.field_periods, field.eligible_field_periods, field.missing_observations) == (3, 1, 1)
    assert field.other_excluded_field_periods == 1
    assert (field.candidate_windows, field.eligible_windows) == (5, 2)
    assert (field.missing_windows, field.unscorable_windows, field.gap_windows) == (1, 1, 1)
    assert counts.paired_events.tolist() == [2, 2]
    assert len(results) == 4
    by_method = results.set_index(["split", "method"])
    later = by_method.loc[("time_test", "relative")]
    assert later.flagged_field_periods == 2
    assert (later.injected_warnings, later.original_warnings, later.eligible_events) == (2, 1, 2)
    assert later.original_warning_rate == 0.5
    assert (later.net_new_warnings, later.net_new_warning_rate, later.net_new_share_all) == (1, 1, 0.5)
    assert later.original_persistent == 0
    subset = cells[cells.method.eq("relative") & cells.split.eq("time_test")]
    assert subset.net_new_warnings.tolist() == [0, 1]
    assert pd.isna(subset.net_new_warning_rate.iloc[0])
    assert (later.persistence_evaluable, later.too_short, later.injected_persistence_rate) == (1, 1, 1)
    assert by_method.loc[("time_test", METHOD), "injected_warnings"] == 0
    assert by_method.loc[("field_test", "relative"), "injected_warnings"] == 0


def test_one_unavailable_offset_excludes_both_versions_and_methods(holdouts):
    pairs = holdouts[-1]
    bad = (pairs.event_id.eq("time_test-2") & pairs.method.eq(METHOD)
           & pairs.version.eq("original") & pairs.offset.eq(1))
    pairs.loc[bad, "eligible"] = False
    counts, results, *_ = evaluate(*holdouts)
    assert counts.set_index("split").loc["time_test", "excluded_events"] == 1
    later = results[results.split.eq("time_test")]
    assert later.eligible_events.eq(1).all()
    assert later.persistence_evaluable.eq(0).all()
    assert later.injected_persistence_rate.isna().all()


def test_delay_misses_and_history_use_original_onset_only(holdouts):
    plan, windows, scores, pairs = holdouts
    longer = pairs.event_id.eq("time_test-2")
    # Only the original at offset zero lacks history. A later observation recovers it.
    pairs.loc[longer & pairs.version.eq("original") & pairs.offset.eq(0), "history_complete"] = False
    pairs.loc[longer & pairs.offset.eq(0), "qualifying"] = False
    _, summary, _, _, history, cells, details = evaluate(
        plan, windows, scores, pairs.sample(frac=1, random_state=8))
    later = summary.set_index(["split", "method"]).loc[("time_test", "relative")]
    assert (later.immediate_warnings, later.delayed_warnings, later.mean_warning_delay) == (1, 1, 0.5)
    assert (later.warning_misses, later.persistence_misses, later.too_short) == (0, 1, 1)
    data = history.set_index(["split", "method", "history_complete"])
    incomplete = data.loc[("time_test", "relative", False)]
    assert (incomplete.eligible_events, incomplete.mean_warning_delay) == (1, 1)
    assert incomplete.net_new_warnings == 1
    assert data.loc[("time_test", "phase6_rule", False), "warning_misses"] == 1
    assert pd.isna(data.loc[("time_test", "phase6_rule", False), "mean_warning_delay"])
    assert cells.loc[~cells.history_complete, "duration"].eq(2).all()
    assert cells.loc[cells.duration.eq(1), "persistence_misses"].eq(0).all()
    assert details.loc[details.warning_miss, "warning_delay"].isna().all()
    assert details.loc[~details.persistence_evaluable, "persistence_delay"].isna().all()
    assert not details.duplicated(["split", "method", "event_id"]).any()


def test_previous_warning_is_distinct_from_original_window_and_never_bridges_gaps(holdouts):
    _, _, scores, pairs = holdouts
    rows = scores[scores.split.eq("time_test") & scores.field_id.eq("a")].copy()
    rows["period_start"] -= pd.Timedelta(days=10)
    rows.loc[rows.method.eq(METHOD), "eligible"] = False
    previous = pd.concat([scores, rows, rows.assign(
        period_start=rows.period_start - pd.Timedelta(days=10), qualifying=True)])
    events = paired_outcomes(pairs, previous, 2).set_index(["method", "event_id"])
    warned = events.loc[("relative", "time_test-2")]
    assert warned.prior_warning and not warned.original_warning and warned.net_new
    assert events.loc[("relative", "time_test-1"), "original_warning_at_onset"]
    assert pd.isna(events.loc[(METHOD, "time_test-1"), "prior_warning"])
    assert pd.isna(events.loc[("relative", "field_test-1"), "prior_warning"])
    gap = paired_outcomes(pairs, previous[previous.period_start.ne(rows.period_start.iloc[0])], 2)
    assert gap.prior_warning.isna().all()


@pytest.mark.parametrize("error", ["missing", "duplicate", "no_history_status"])
def test_incomplete_event_cannot_silently_shift_the_delay(holdouts, error):
    _, _, scores, pairs = holdouts
    onset = pairs.duration.eq(2) & pairs.offset.eq(0) & pairs.version.eq("original")
    if error == "missing":
        pairs = pairs[~onset]
    elif error == "duplicate":
        pairs = pd.concat([pairs, pairs[onset]])
    else:
        pairs["history_complete"] = pairs.history_complete.astype("boolean").mask(onset)
    with pytest.raises(ValueError, match="offsets|history status"):
        paired_outcomes(pairs, scores, 2)


@pytest.mark.parametrize("table", [1, 2, 3])
def test_validation_rows_cannot_enter_either_holdout(holdouts, table):
    holdouts[table].loc[0, "split"] = "validation"
    with pytest.raises(ValueError, match="test splits"):
        evaluate(*holdouts)


def test_original_only_warning_is_not_subtracted_and_cells_get_equal_weight(holdouts):
    plan, windows, scores, targets = holdouts
    extra = targets[targets.event_id.eq("time_test-2")].copy()
    extra["event_id"] = "original-only"
    extra["qualifying"] = extra.version.eq("original")
    pairs = pd.concat([targets, extra], ignore_index=True)
    _, metrics, cells, *_ = evaluate(plan, windows, scores, pairs)
    row = metrics.set_index(["split", "method"]).loc[("time_test", "relative")]
    assert row.original_warnings == row.injected_warnings == 2
    assert row.original_persistent == row.net_new_warnings == 1
    assert row.injected_warning_rate == pytest.approx(2 / 3)
    assert row.equal_cell_injected_warning_rate == 0.75
    assert row.equal_cell_injected_persistence_rate == 0.5
    assert row.equal_cell_objective == 0.625
    assert cells[cells.duration.eq(1)].injected_persistence_rate.isna().all()


def test_bootstrap_draws_whole_fields_and_uses_ratio_of_totals():
    rows = pd.DataFrame(dict(field_id=list("aab"), qualifying=[True, False, False]))
    events = pd.DataFrame(dict(field_id=list("ab"), event_id=["x", "y"], warning=[True, False],
                               net_new=[True, False], unwarned=True, persistence_evaluable=[True, False],
                               persistent=[True, False]))
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    samples = bootstrap_rates(rows, events, ["a", "b"], draws)
    np.testing.assert_allclose(samples["flagged_rate"], [0.5, 1/3, 0])
    np.testing.assert_allclose(samples["injected_warning_rate"], [1, 0.5, 0])
    np.testing.assert_allclose(samples["injected_persistence_rate"], [1, 1, np.nan])


def test_joint_resampling_keeps_identical_methods_paired(holdouts):
    scores = holdouts[2]
    scores["qualifying"] = scores.field_id.eq("a")
    first = evaluate(*holdouts)
    for a, b in zip(first, evaluate(*holdouts), strict=True):
        pd.testing.assert_frame_equal(a, b)
    differences = first[3]
    flagged = differences[differences.metric.eq("flagged_rate")]
    assert flagged[["difference", "ci_low", "ci_high"]].eq(0).all().all()
    assert first[1].flagged_rate_ci_low.iloc[0] < first[1].flagged_rate_ci_high.iloc[0]


@pytest.mark.parametrize("failure", ["stage", "replace"])
def test_publication_preserves_previous_set_on_failure(tmp_path, monkeypatch, failure):
    frames = [pd.DataFrame({"value": [i]}) for i in range(len(REPORTS))]
    publish(frames, {"decision_key": "old"}, tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    manifest = json.loads(before["evaluation_manifest.json"])
    assert manifest["csv_sha256"] == {name: sha256(tmp_path / name) for name in REPORTS}
    assert len(manifest["evaluation_code_sha256"]) == 64
    replace, write = Path.replace, pd.DataFrame.to_csv

    def blocked_replace(path, dest):
        if dest.name == REPORTS[2]:
            raise PermissionError("locked")
        return replace(path, dest)

    def blocked_write(frame, path, **kwargs):
        if path.name == REPORTS[2]:
            raise OSError("full")
        return write(frame, path, **kwargs)

    if failure == "replace":
        monkeypatch.setattr(Path, "replace", blocked_replace)
    else:
        monkeypatch.setattr(pd.DataFrame, "to_csv", blocked_write)
    with pytest.raises(OSError):
        publish(frames[::-1], {"decision_key": "new"}, tmp_path)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_prior_rule_status_crosses_split_without_overwriting_prior_warning():
    baseline = pd.DataFrame(dict(field_id=["a", "b"], period_start=pd.Timestamp("2025-07-30"),
                                 split="validation", alert_status=["watch", "insufficient data"]))
    detail = pd.DataFrame(dict(field_id=["a", "a", "b", "b"], method=[METHOD, "relative"] * 2,
                               onset=pd.Timestamp("2025-08-09"), prior_warning=pd.NA))
    with pytest.raises(SystemExit, match="Stale"):
        full_season_prior(detail, baseline, {})
    baseline.attrs["benchmark_key"] = request_hash({})
    enriched = full_season_prior(detail, baseline, {})
    assert enriched.prior_warning.isna().all()
    assert enriched.prior_rule_status_full_season.dropna().tolist() == ["watch", "insufficient data"]
    assert enriched.loc[enriched.method.eq("relative"), "prior_rule_status_full_season"].isna().all()


def test_workload_rank_limits_originals_and_applies_same_boundary_to_copies():
    rows = pd.DataFrame(dict(field_id=list("bacde"), period_start=pd.Timestamp("2025-08-09"),
                             eligible=[True, True, True, True, False], anomaly_score=[0.5, 0.5, 0.7, 0.4, 1.0],
                             direction=["negative", "negative", "recovery", "negative", "negative"]))
    copies = rows.assign(anomaly_score=[0.6, 0.5, 0.8, 0.55, 1.0])
    original, pairs = rank_at_budget(rows, copies, 1)
    assert original[original.qualifying].field_id.tolist() == ["a"]
    assert pairs[pairs.qualifying].field_id.tolist() == ["b", "a", "d"]
    assert not rank_at_budget(rows, copies, 0)[1].qualifying.any()
    assert "qualifying" not in rows and "qualifying" not in copies
    with pytest.raises(ValueError, match="budget"):
        rank_at_budget(rows, copies, 4)


def test_recovery_counts_require_high_score_and_material_deficit():
    decision = dict(variant="relative", cutoff=0.5, policy=dict(minimum_peer_difference=0.05))
    rows = pd.DataFrame(dict(split="time_test", method="relative", eligible=True,
                             direction=["recovery"] * 3 + ["negative"],
                             anomaly=[-0.05, -0.1, -0.04, -0.1], anomaly_score=[0.6, 0.5, 0.6, 0.6]))
    pairs = rows.assign(magnitude=0.20, duration=3, version="injected")
    counts = recovery_counts(rows, pairs, decision)
    assert counts.suppressed_periods.tolist() == [1, 1, 1]
    assert counts.mean_suppressed_anomaly.eq(-0.05).all()
