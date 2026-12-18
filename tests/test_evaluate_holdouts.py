import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmark_injection import METHOD
from src.download_imagery import sha256
from src.evaluate_holdouts import REPORTS, bootstrap_rates, evaluate, publish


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
                                          event_id=f"{split}-{duration}", eligible=True, qualifying=flag))
    return plan, pd.DataFrame(windows), pd.DataFrame(scores), pd.DataFrame(pairs)


def test_separate_counts_for_fields_windows_and_paired_events(holdouts):
    counts, results, cells, _ = evaluate(*holdouts)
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
    _, metrics, cells, _ = evaluate(plan, windows, scores, pairs)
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
    differences = first[-1]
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
