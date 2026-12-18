"""Phase 8.1. Replay the frozen benchmark without publishing or tuning anything."""

import numpy as np
import pandas as pd

from src import score_isolation_forest as scoring
from src.anomaly_detection import TEN_DAYS
from src.benchmark import assign_splits, period_end_observations, split_plan
from src.benchmark_baseline import load_benchmark, score_baseline
from src.benchmark_injection import METHOD, candidate_windows, make_events
from src.download_imagery import request_hash
from src.features import KEYS, feature_table, period_spread
from src.field_aggregation import composites
from src.field_selection import PROCESSED, read_project
from src.train_isolation_forest import development_rows, load_models


def compare_rows(actual, expected, keys, label):
    """Require a one-to-one match, including unavailable rows, independent of file order."""
    left, right = actual.set_index(keys), expected.set_index(keys)
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError(f"{label} contain duplicate keys.")
    try:
        pd.testing.assert_frame_equal(left, right, check_exact=True, check_like=True)
    except AssertionError as exc:
        raise ValueError(f"{label} differ: {exc}") from exc


def check_overlap(real, plan):
    """Check all rows, including excluded measurements at split boundaries."""
    reserved = set(plan["reserved_fields"]) | set(real.loc[real.split.eq("field_test"), "field_id"])
    previous_end = None
    for split in ("train", "validation", "time_test"):
        rows = real[real.split.eq(split)]
        if reserved.intersection(rows.field_id) or rows.reserved_field.any():
            raise ValueError(f"Reserved field appears in {split}.")
        if (rows.empty or rows[["period_start", "period_end"]].isna().any().any()
                or (rows.period_end < rows.period_start).any()
                or (previous_end is not None and rows.period_start.min() <= previous_end)):
            raise ValueError(f"Invalid or overlapping dates for {split}.")
        previous_end = rows.period_end.max()


def check_peers(baseline, plan):
    """Independently reconstruct the reference population for every field and date."""
    for date, rows in baseline.groupby("period_start"):
        reference = rows[rows.field_id.isin(plan["development_fields"]) & rows.ndvi_median.notna()]
        peers = rows.field_id.to_numpy()[:, None] != reference.field_id.to_numpy()
        counts = peers.sum(axis=1)
        enough = counts >= plan["baseline_rules"]["minimum_peers"]
        medians = np.full(len(rows), np.nan)
        mad = np.full(len(rows), np.nan)
        if enough.any():
            values = np.where(peers[enough], reference.ndvi_median.to_numpy(), np.nan)
            medians[enough] = np.nanmedian(values, axis=1)
            mad[enough] = np.nanmedian(np.abs(values - medians[enough, None]), axis=1)
        if (not np.array_equal(counts, rows.peer_count)
                or not np.array_equal(medians, rows.peer_median, equal_nan=True)
                or not np.array_equal(mad, rows["mad"], equal_nan=True)):
            raise ValueError(f"Incorrect development peers for {date.date()}.")
        # Phase 6 stores the raw MAD. The floor determines whether a Z score is available.
        scorable = np.isfinite(rows.ndvi_median) & (mad > plan["baseline_rules"]["mad_floor"])
        if not np.array_equal(scorable, np.isfinite(rows.robust_z)):
            raise ValueError(f"Incorrect MAD floor for {date.date()}.")


def check_history(real):
    """A missing period or peer difference must break the three-period history."""
    grid = real.pivot(index="period_start", columns="field_id", values="anomaly")
    dates = pd.date_range(grid.index.min(), grid.index.max(), freq=TEN_DAYS)
    if not grid.index.equals(dates):
        raise ValueError("Missing or irregular benchmark calendar periods.")
    for name, expected in (("anomaly_change", grid.diff()),
                           ("trailing_anomaly_std", grid.rolling(3).std(ddof=0))):
        actual = real.pivot(index="period_start", columns="field_id", values=name)
        if not np.allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"{name} disagrees with the ten-day calendar.")


def check_cutoffs(raw, real, plan, season):
    """Physically remove future acquisitions before rebuilding each active period."""
    dates = pd.to_datetime(raw.acquisition_date)
    for period in plan["active_periods"]:
        end = pd.Timestamp(period["end"])
        prefix = dict(start=season["start"], end=period["end"])
        observations = period_end_observations(raw.loc[dates <= end], prefix, plan["quality_thresholds"])
        series = assign_splits(composites(observations, **prefix), plan)
        scored = score_baseline(series, plan)
        spread = period_spread(observations, season["start"])
        replay = feature_table(scored, spread, season["start"])
        compare_rows(real[real.period_end.eq(end)], replay[replay.period_end.eq(end)],
                     KEYS, f"Features at {end.date()}")


def check_scores(saved, inputs, models, decision, keys):
    """Enforce identical inputs for both methods and replay scores, runs and labels."""
    if saved.attrs.get("decision_key") != request_hash(decision):
        raise ValueError("Stale holdout scores. Run python -m src.score_isolation_forest score.")
    for method in (METHOD, decision["variant"]):
        rows = saved[saved.method.eq(method)]
        compare_rows(rows[inputs.columns], inputs, keys, f"{method} evaluation inputs")
    replay = scoring.score_both(inputs, models, decision)
    compare_rows(saved, replay, ["method", *keys], "Frozen scores")


def validate():
    """Return the plan, test windows and saved score tables only after all checks pass."""
    project = read_project()
    plan, series = load_benchmark(project)
    active = series.loc[series.season_stage.eq("active"), ["period_start", "period_end"]]
    expected = split_plan(series.field_id.unique(), active.drop_duplicates(),
                          project["benchmark"], project["random_seed"])
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("Saved benchmark differs from the seeded field and calendar splits.")
    models, real = load_models(project, plan)
    check_overlap(real, plan)
    train, _ = development_rows(real, plan)
    inputs = scoring.frozen_inputs(project, plan, real, train)
    decision = scoring.frozen_selection(scoring.DECISION, inputs)

    raw = pd.read_parquet(PROCESSED / "field_observations.parquet")
    check_history(real)
    check_cutoffs(raw, real, plan, project["season"])
    baseline = score_baseline(series, plan)
    check_peers(baseline, plan)
    saved = pd.read_parquet(scoring.OUTPUT / "field_alerts.parquet")
    compare_rows(saved, baseline, KEYS, "Statistical baseline")
    windows = candidate_windows(baseline, plan["durations_periods"])
    expected_events = make_events(windows, plan["decline_magnitudes"])
    original, pairs, events = scoring.read_inputs(plan, real, scoring.TESTS, decision["policy"])
    compare_rows(events, expected_events[expected_events.split.isin(scoring.TESTS)],
                 ["event_id"], "Paired holdout events")

    # A target never contributes to its own reference pool, even after injection.
    reference = baseline.set_index(KEYS).reindex(pd.MultiIndex.from_frame(pairs[KEYS]))
    expected_z = 0.67449 * pairs.anomaly.to_numpy() / reference.mad.to_numpy()
    if not np.allclose(pairs.robust_z, expected_z, rtol=0, atol=1e-12):
        raise ValueError("Paired scores disagree with the target's original peer distribution.")

    verified = {}
    for name, inputs, keys in (("holdout_scores", original, KEYS),
                               ("holdout_injection_scores", pairs, scoring.PAIR_KEYS)):
        table = pd.read_parquet(scoring.OUTPUT / f"{name}.parquet")
        check_scores(table, inputs, models, decision, keys)
        verified[name] = table
    print(f"Verified {len(expected['active_periods'])} period cutoffs, {len(train)} training rows, "
          f"{len(original)} holdout rows and {len(events)} paired events ({len(pairs)} target rows per method).")
    return (plan, windows[windows.split.isin(scoring.TESTS)],
            verified["holdout_scores"], verified["holdout_injection_scores"])


if __name__ == "__main__":
    validate()
