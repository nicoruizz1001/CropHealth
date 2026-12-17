"""Phase 7.5: paired synthetic NDVI declines on held-out benchmark trajectories.

Each event copies the period-end series, lowers one target field's composite NDVI by a fixed
magnitude for one to three consecutive measured periods and rescores the whole copy. The
unmodified series is scored once with the same method, giving the paired original. Copies are
defined by the saved event table and never written into training, real alert or dashboard data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly_detection import PERSISTENT, TEN_DAYS
from src.benchmark_baseline import load_benchmark, score_baseline
from src.download_imagery import request_hash
from src.field_selection import PROCESSED, RESULTS, read_project
from src.process_ndvi import code_version

HOLDOUTS = ("validation", "time_test", "field_test")
METHOD = "phase6_rule"
CODE_FILES = [Path(__file__), Path(__file__).with_name("anomaly_detection.py"),
              Path(__file__).with_name("benchmark_baseline.py")]
SCORE_COLUMNS = ["anomaly", "robust_z", "quality_status", "alert_status", "qualifying"]


def baseline_scorer(plan):
    """Score a series with the Phase 6 rule. Watches and persistent alerts both qualify."""
    def score(series):
        rows = score_baseline(series, plan)
        rows["qualifying"] = rows.alert_status.isin(["watch", PERSISTENT])
        return rows
    return score


def candidate_windows(scored, durations):
    """List every consecutive window inside one holdout split, with any exclusion reason.

    Windows never cross split boundaries or calendar gaps. A window needs a measured composite
    and a scorable baseline (enough peers, stable MAD) in every period.
    """
    rows = []
    holdout = scored[scored.split.isin(HOLDOUTS) & scored.season_stage.eq("active")]
    for (field, split), group in holdout.groupby(["field_id", "split"], sort=True):
        group = group.sort_values("period_start").reset_index(drop=True)
        for duration in durations:
            for i in range(len(group) - duration + 1):
                window = group.iloc[i:i + duration]
                if not window.period_start.diff().iloc[1:].eq(TEN_DAYS).all():
                    reason = "calendar gap"
                elif window.ndvi_median.isna().any():
                    reason = "missing measurement"
                elif window.quality_status.ne("ok").any():
                    reason = "unscorable baseline"
                else:
                    reason = None
                rows.append({
                    "field_id": field, "split": split,
                    "reserved_field": bool(window.reserved_field.iloc[0]),
                    "period_start": window.period_start.iloc[0],
                    "period_end": window.period_end.iloc[-1],
                    "duration": duration, "exclusion": reason,
                })
    columns = ["field_id", "split", "reserved_field", "period_start", "period_end",
               "duration", "exclusion"]
    return pd.DataFrame(rows, columns=columns)


def make_events(windows, magnitudes):
    """One event per eligible window and magnitude, with a stable readable ID."""
    eligible = windows[windows.exclusion.isna()].drop(columns="exclusion")
    events = eligible.merge(pd.DataFrame({"magnitude": magnitudes}), how="cross")
    events.insert(0, "event_id", [
        f"{e.field_id}|{e.period_start:%Y-%m-%d}|{e.duration}p|{e.magnitude:.2f}"
        for e in events.itertuples()])
    if not events.event_id.is_unique:
        raise ValueError("Duplicate injection events.")
    return events.reset_index(drop=True)


def inject(series, event):
    """Return a copy with the target's composites lowered across the event window only."""
    rows = (series.field_id.eq(event.field_id)
            & series.period_start.between(event.period_start, event.period_end))
    if rows.sum() != event.duration or series.loc[rows, "ndvi_median"].isna().any():
        raise ValueError(f"Event {event.event_id} does not cover measured periods.")
    copy = series.copy()
    copy.loc[rows, "ndvi_median"] -= event.magnitude
    if (copy.loc[rows, "ndvi_median"] < -1).any():
        raise ValueError(f"Event {event.event_id} pushes NDVI below -1.")
    return copy


def target_rows(scored, event):
    rows = scored[scored.field_id.eq(event.field_id)
                  & scored.period_start.between(event.period_start, event.period_end)]
    rows = rows.sort_values("period_start")
    return rows.assign(offset=((rows.period_start - event.period_start) / TEN_DAYS).astype(int))


def score_events(series, events, scorer, method):
    """Rescore every injected copy and pair it with the unmodified series' scores."""
    original = scorer(series)
    keep = ["offset", "period_start", "ndvi_median", *SCORE_COLUMNS]
    frames = []
    for event in events.itertuples():
        for version, scored in (("original", original), ("injected", scorer(inject(series, event)))):
            rows = target_rows(scored, event)[keep]
            frames.append(rows.assign(event_id=event.event_id, method=method, version=version))
    columns = ["event_id", "method", "version", *keep]
    if not frames:
        return pd.DataFrame(columns=columns), original
    return pd.concat(frames, ignore_index=True)[columns], original


def first_run_end(flags, length):
    """Offset where `length` consecutive qualifying periods first complete, else None."""
    run = 0
    for offset, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= length:
            return offset
    return None


def endpoints(scores, persistent_periods):
    """Score each event once per method and version, through its last injected period.

    First warning: any qualifying period, delay counted from onset in ten-day steps.
    Persistence: `persistent_periods` consecutive qualifying periods inside the event.
    """
    rows = []
    for (event_id, method, version), group in scores.groupby(
            ["event_id", "method", "version"], sort=False):
        flags = group.sort_values("offset").qualifying.astype(bool).tolist()
        warning = first_run_end(flags, 1)
        persistent = first_run_end(flags, persistent_periods)
        rows.append({
            "event_id": event_id, "method": method, "version": version,
            "warning": warning is not None,
            "warning_delay": np.nan if warning is None else warning,
            "persistence_evaluable": len(flags) >= persistent_periods,
            "persistent": persistent is not None,
            "persistence_delay": np.nan if persistent is None else persistent,
        })
    return pd.DataFrame(rows)


def summarize(events, results):
    """Detection, misses and delay per holdout, magnitude and duration, with paired originals."""
    wide = results.pivot(index=["event_id", "method"], columns="version").swaplevel(axis=1)
    wide.columns = [f"{version}_{name}" for version, name in wide.columns]
    data = events.merge(wide.reset_index(), on="event_id", validate="one_to_many")
    rows = []
    keys = ["method", "split", "magnitude", "duration"]
    for key, group in data.groupby(keys, sort=True):
        evaluable = bool(group.injected_persistence_evaluable.all())
        unflagged = ~group.original_warning.astype(bool)
        not_persistent = ~group.original_persistent.astype(bool)
        row = dict(zip(keys, key), events=len(group))
        row.update(
            warnings=int(group.injected_warning.sum()),
            warning_misses=int((~group.injected_warning.astype(bool)).sum()),
            warning_rate=group.injected_warning.mean(),
            mean_warning_delay=group.injected_warning_delay.mean(),
            persistent=int(group.injected_persistent.sum()) if evaluable else np.nan,
            persistence_misses=(int((~group.injected_persistent.astype(bool)).sum())
                                if evaluable else np.nan),
            persistence_rate=group.injected_persistent.mean() if evaluable else np.nan,
            mean_persistence_delay=group.injected_persistence_delay.mean() if evaluable else np.nan,
            original_warnings=int(group.original_warning.sum()),
            original_persistent=int(group.original_persistent.sum()) if evaluable else np.nan,
            unflagged_pairs=int(unflagged.sum()),
            new_warnings=int((group.injected_warning.astype(bool) & unflagged).sum()),
            new_persistent=(int((group.injected_persistent.astype(bool) & not_persistent).sum())
                            if evaluable else np.nan),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def window_counts(windows):
    """Candidate windows and exclusions by reason, before magnitudes are applied."""
    counts = (windows.assign(exclusion=windows.exclusion.fillna("evaluable"))
              .groupby(["split", "duration", "exclusion"]).size().unstack(fill_value=0))
    for name in ("evaluable", "missing measurement", "unscorable baseline", "calendar gap"):
        if name not in counts:
            counts[name] = 0
    counts.insert(0, "candidates", counts.sum(axis=1))
    return counts.reset_index().rename_axis(columns=None)


def workload(original, method):
    """Unmodified holdout field periods, each counted once, and how many qualify."""
    rows = original[original.split.isin(HOLDOUTS) & original.season_stage.eq("active")]
    result = rows.groupby("split").agg(
        field_periods=("field_id", "size"),
        scorable=("quality_status", lambda s: s.eq("ok").sum()),
        flagged=("qualifying", "sum"),
        watches=("alert_status", lambda s: s.eq("watch").sum()),
        persistent=("alert_status", lambda s: s.eq(PERSISTENT).sum()),
    ).reset_index()
    result.insert(1, "method", method)
    result["flagged_rate"] = result.flagged / result.scorable
    return result


def write(frame, path, **kwargs):
    """Write beside the target first so an interrupted run never leaves a partial file."""
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False, engine="pyarrow")
    else:
        frame.to_csv(tmp, index=False, date_format="%Y-%m-%d", float_format="%.6f", **kwargs)
    tmp.replace(path)


def main():
    project = read_project()
    plan, series = load_benchmark(project)
    rules = plan["baseline_rules"]
    # Streaks reset outside active growth, so active rows alone give identical scores.
    active = series[series.season_stage.eq("active")].reset_index(drop=True)
    scorer = baseline_scorer(plan)
    windows = candidate_windows(scorer(active), plan["durations_periods"])
    events = make_events(windows, plan["decline_magnitudes"])
    scores, original = score_events(active, events, scorer, METHOD)
    results = endpoints(scores, rules["persistent_periods"])
    summary = summarize(events, results)
    counts = window_counts(windows)
    load = workload(original, METHOD)

    key = request_hash({"plan": plan, "code": code_version(CODE_FILES)})
    for frame in (events, scores):
        frame.attrs["injection_key"] = key
    output = PROCESSED / "benchmark"
    write(counts, RESULTS / "benchmark_injection_windows.csv")
    write(load, RESULTS / "benchmark_injection_workload.csv")
    write(summary, RESULTS / "benchmark_injection_summary.csv")
    write(scores, output / "injection_scores.parquet")
    write(events, output / "injection_events.parquet")
    pd.set_option("display.width", 200)
    print(counts.to_string(index=False))
    print(load.to_string(index=False))
    print(summary.to_string(index=False))
    print(f"{len(events)} paired events from {int(counts.evaluable.sum())} windows")


if __name__ == "__main__":
    main()
