"""Phase 8.2. Compare frozen methods separately on later dates and reserved fields."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.benchmark_injection import METHOD, endpoints
from src.download_imagery import request_hash, sha256
from src.field_selection import RESULTS
from src.score_isolation_forest import DECISION, TESTS, frozen_selection
from src.validate_benchmark import validate


def coverage(rows, windows, pairs):
    """Count common inputs once, regardless of method, version or event length."""
    eligible = rows[rows.eligible]
    excluded = rows[~rows.eligible]
    missing = excluded.quality_status.eq("missing observation").sum()
    reasons = windows.exclusion
    events = pairs.groupby("event_id").eligible.all()
    return dict(
        start=rows.period_start.min(), end=rows.period_end.max(),
        fields=rows.field_id.nunique(), eligible_fields=eligible.field_id.nunique(),
        periods=rows.period_start.nunique(), eligible_periods=eligible.period_start.nunique(),
        field_periods=len(rows), eligible_field_periods=len(eligible),
        excluded_field_periods=len(excluded), missing_observations=missing,
        other_excluded_field_periods=len(excluded) - missing,
        candidate_windows=len(windows), eligible_windows=reasons.isna().sum(),
        missing_windows=reasons.eq("missing measurement").sum(),
        unscorable_windows=reasons.eq("unscorable baseline").sum(),
        gap_windows=reasons.eq("calendar gap").sum(),
        paired_events=len(events), eligible_events=events.sum(), excluded_events=(~events).sum())


def paired_outcomes(targets, length):
    """Align the two versions by event and method before counting any new detections."""
    measured = endpoints(targets, length)
    keys = ["method", "event_id"]
    original = measured[measured.version.eq("original")].set_index(keys)
    injected = measured[measured.version.eq("injected")].set_index(keys)
    if not original.index.sort_values().equals(injected.index.sort_values()):
        raise ValueError("Missing version of a paired event.")
    events = injected[["warning", "persistence_evaluable", "persistent"]].join(
        original[["warning", "persistent"]].add_prefix("original_"), validate="one_to_one")
    events["unwarned"] = ~events.original_warning
    events["net_new"] = events.warning & events.unwarned
    metadata = targets[["event_id", "field_id", "magnitude", "duration"]].drop_duplicates()
    return events.reset_index().merge(metadata, on="event_id", validate="many_to_one")


def event_summary(events):
    long = events[events.persistence_evaluable]
    unwarned = events[events.unwarned]
    return dict(
        eligible_events=len(events), injected_warnings=events.warning.sum(),
        injected_warning_rate=events.warning.mean(), original_warnings=events.original_warning.sum(),
        original_warning_rate=events.original_warning.mean(), persistence_evaluable=len(long),
        too_short=len(events) - len(long), injected_persistent=long.persistent.sum(),
        injected_persistence_rate=long.persistent.mean(), previously_unwarned=len(unwarned),
        net_new_warnings=events.net_new.sum(), net_new_warning_rate=unwarned.warning.mean(),
        net_new_share_all=events.net_new.mean(), original_persistent=long.original_persistent.sum(),
        original_persistence_rate=long.original_persistent.mean())


RESAMPLES = 2000
REPORTS = ("evaluation_coverage.csv", "evaluation_holdouts.csv", "evaluation_cells.csv",
           "evaluation_differences.csv")


def bootstrap_rates(rows, events, fields, draws):
    """Accumulate numerators and denominators by field, preserving unequal cluster sizes."""
    observed = rows.groupby("field_id").qualifying.agg(["sum", "size"])
    paired = events.groupby("field_id").agg(
        events=("event_id", "size"), warned=("warning", "sum"), new=("net_new", "sum"),
        unwarned=("unwarned", "sum"), long=("persistence_evaluable", "sum"),
        persistent=("persistent", "sum"))
    totals = pd.concat([observed, paired], axis=1).reindex(fields).fillna(0)

    def rate(numerator, denominator):
        n = totals[numerator].to_numpy()[draws].sum(axis=1)
        d = totals[denominator].to_numpy()[draws].sum(axis=1)
        return np.divide(n, d, out=np.full(len(draws), np.nan), where=d > 0)

    return dict(flagged_rate=rate("sum", "size"), injected_warning_rate=rate("warned", "events"),
                net_new_warning_rate=rate("new", "unwarned"), net_new_share_all=rate("new", "events"),
                injected_persistence_rate=rate("persistent", "long"))


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)


def evaluate(plan, windows, scores, pairs):
    """Evaluate each holdout with one shared set of field draws for the two methods."""
    if any(set(frame.split) != set(TESTS) for frame in (windows, scores, pairs)):
        raise ValueError("Expected both test splits and no development rows.")
    length = plan["baseline_rules"]["persistent_periods"]
    rng = np.random.default_rng(plan["seed"])
    counts, metrics, cells, differences = [], [], [], []
    for split in TESTS:
        rows = scores[scores.split.eq(split)]
        targets = pairs[pairs.split.eq(split)]
        shared = coverage(rows[rows.method.eq(METHOD)], windows[windows.split.eq(split)], targets)
        counts.append(dict(split=split, **shared))
        usable = targets.groupby("event_id").eligible.transform("all")
        if not usable.any():
            raise ValueError(f"No comparable paired events for {split}.")
        outcomes = paired_outcomes(targets[usable], length)
        fields = sorted(rows.field_id.unique())
        draws = rng.integers(len(fields), size=(RESAMPLES, len(fields)))
        estimates, samples = {}, {}
        for method, group in rows.groupby("method", sort=True):
            eligible = group[group.eligible]
            events = outcomes[outcomes.method.eq(method)]
            result = dict(split=split, method=method, eligible_field_periods=len(eligible),
                          flagged_field_periods=eligible.qualifying.sum(),
                          flagged_rate=eligible.qualifying.mean(), **event_summary(events))
            if (result["eligible_events"] != shared["eligible_events"]
                    or len(eligible) != shared["eligible_field_periods"]):
                raise ValueError(f"Inconsistent evaluation counts for {split} and {method}.")
            by_cell = []
            for (magnitude, duration), cell in events.groupby(["magnitude", "duration"]):
                by_cell.append(dict(split=split, method=method, magnitude=magnitude,
                                    duration=duration, **event_summary(cell)))
            cells.extend(by_cell)
            # Phase 7.8 averages over evaluable cells separately for each endpoint.
            means = pd.DataFrame(by_cell)
            for name in ("injected_warning_rate", "net_new_warning_rate", "injected_persistence_rate"):
                result[f"equal_cell_{name}"] = means[name].mean()
            result["equal_cell_objective"] = (result["equal_cell_injected_warning_rate"]
                                              + result["equal_cell_injected_persistence_rate"]) / 2
            samples[method] = bootstrap_rates(eligible, events, fields, draws)
            for name, values in samples[method].items():
                result[f"{name}_ci_low"], result[f"{name}_ci_high"] = interval(values)
            estimates[method] = result
            metrics.append(result)

        forest, = set(estimates) - {METHOD}
        for name, values in samples[forest].items():
            low, high = interval(values - samples[METHOD][name])
            differences.append(dict(split=split, forest=forest, rule=METHOD, metric=name,
                                    difference=estimates[forest][name] - estimates[METHOD][name],
                                    ci_low=low, ci_high=high))
    return tuple(pd.DataFrame(rows) for rows in (counts, metrics, cells, differences))


def publish(tables, provenance, directory):
    """Stage the full set, publish the hash manifest last and roll back replacement errors."""
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, frame in zip(REPORTS, tables, strict=True):
            frame.to_csv(stage / name, index=False, date_format="%Y-%m-%d", float_format="%.6f")
        manifest = dict(provenance, csv_sha256={name: sha256(stage / name) for name in REPORTS})
        marker = "evaluation_manifest.json"
        (stage / marker).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        names = [*REPORTS, marker]
        backups = stage / "previous"
        backups.mkdir()
        for name in names:
            if (directory / name).exists():
                shutil.copyfile(directory / name, backups / name)
        replaced = []
        try:
            for name in names:
                (stage / name).replace(directory / name)
                replaced.append(name)
        except OSError:
            for name in reversed(replaced):
                if (backups / name).exists():
                    (backups / name).replace(directory / name)
                else:
                    (directory / name).unlink()
            raise


def main():
    plan, windows, scores, pairs = validate()
    tables = evaluate(plan, windows, scores, pairs)
    decision = frozen_selection(DECISION, {})
    if request_hash(decision) != scores.attrs["decision_key"]:
        raise SystemExit("Frozen selection changed during evaluation.")
    provenance = dict(decision_key=scores.attrs["decision_key"], feature_key=decision["feature_key"],
                      model_sha256=decision["model_sha256"], random_seed=plan["seed"], resamples=RESAMPLES)
    publish(tables, provenance, RESULTS)
    counts, metrics, cells, _ = tables
    print(counts.to_string(index=False))
    print(metrics[["split", "method", "net_new_warnings", "original_persistent"]].to_string(index=False))
    print(f"Published {len(cells)} magnitude and duration cells.")


if __name__ == "__main__":
    main()
