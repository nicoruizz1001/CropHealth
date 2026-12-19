"""Phases 8.2–8.3. Compare frozen methods on later dates and reserved fields."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.anomaly_detection import TEN_DAYS
from src.benchmark_injection import METHOD, endpoints
from src.download_imagery import request_hash, sha256
from src.field_selection import RESULTS
from src.process_ndvi import code_version
from src.score_isolation_forest import DECISION, OUTPUT, TESTS, frozen_selection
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


def paired_outcomes(targets, rows, length):
    """Use original history at offset zero and keep one row per event and method."""
    keys = ["method", "event_id"]
    versions = [*keys, "version"]
    if (targets.duplicated([*versions, "offset"]).any()
            or not targets.version.isin(["original", "injected"]).all()
            or not targets.offset.between(0, targets.duration - 1).all()
            or not targets.groupby(versions).offset.transform("size").eq(targets.duration).all()):
        raise ValueError("Expected complete paired offsets for each event.")
    measured = endpoints(targets, length)
    original = measured[measured.version.eq("original")].set_index(keys)
    injected = measured[measured.version.eq("injected")].set_index(keys)
    if not original.index.sort_values().equals(injected.index.sort_values()):
        raise ValueError("Missing version of a paired event.")
    outcomes = ["warning", "warning_delay", "persistent", "persistence_delay"]
    events = injected[[*outcomes, "persistence_evaluable"]].join(
        original[outcomes].add_prefix("original_"), validate="one_to_one")
    events["unwarned"] = ~events.original_warning
    events["net_new"] = events.warning & events.unwarned
    events["warning_miss"] = ~events.warning
    events["persistence_miss"] = events.persistence_evaluable & ~events.persistent
    events["original_warning_at_onset"] = events.original_warning_delay.eq(0)
    start = targets[targets.version.eq("original") & targets.offset.eq(0)]
    metadata = ["split", *keys, "field_id", "onset", "magnitude", "duration", "history_complete"]
    if start.history_complete.isna().any():
        raise ValueError("Missing original history status at onset.")
    events = start[metadata].join(events, on=keys, validate="one_to_one").reset_index(drop=True)

    # Do not look across holdout boundaries or carry the last observation over a gap.
    previous = rows.assign(onset=rows.period_start + TEN_DAYS,
                           prior_warning=rows.qualifying.astype("boolean").where(rows.eligible))
    index = ["split", "method", "field_id", "onset"]
    return events.join(previous.set_index(index).prior_warning, on=index, validate="many_to_one")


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
        original_persistence_rate=long.original_persistent.mean(),
        warning_misses=events.warning_miss.sum(), persistence_misses=long.persistence_miss.sum(),
        immediate_warnings=events.warning_delay.eq(0).sum(),
        delayed_warnings=events.warning_delay.gt(0).sum(),
        mean_warning_delay=events.warning_delay.mean(),
        median_warning_delay=events.warning_delay.median(),
        mean_persistence_delay=long.persistence_delay.mean(),
        mean_original_warning_delay=events.original_warning_delay.mean(),
        mean_original_persistence_delay=long.original_persistence_delay.mean(),
        original_warnings_at_onset=events.original_warning_at_onset.sum(),
        prior_warnings=events.prior_warning.sum(),
        prior_unavailable=events.prior_warning.isna().sum())


def grouped_summary(events, columns):
    return pd.DataFrame([dict(zip(columns, key, strict=True), **event_summary(group))
                         for key, group in events.groupby(columns, sort=True)])


RESAMPLES = 2000
REPORTS = ("evaluation_coverage.csv", "evaluation_holdouts.csv", "evaluation_cells.csv",
           "evaluation_differences.csv", "evaluation_history.csv", "evaluation_history_cells.csv",
           "evaluation_events.csv", "evaluation_recovery.csv", "evaluation_matched_workload.csv")


def full_season_prior(detail, baseline, plan):
    """Look back exactly one period across splits, retaining the baseline's actual status."""
    if baseline.attrs.get("benchmark_key") != request_hash(plan):
        raise SystemExit("Stale benchmark baseline. Run python -m src.benchmark_baseline.")
    previous = baseline.assign(onset=baseline.period_start + TEN_DAYS, method=METHOD)
    keys = ["method", "field_id", "onset"]
    status = previous.set_index(keys).alert_status.rename("prior_rule_status_full_season")
    return detail.join(status, on=keys, validate="many_to_one")


def recovery_counts(scores, pairs, decision):
    """Count suppressed forest periods. Paired originals repeat across simulated windows."""
    variant = decision["variant"]
    gap = decision["policy"]["minimum_peer_difference"]
    records = []

    def record(group, scope, **labels):
        blocked = group[group.direction.eq("recovery") & group.anomaly.le(-gap)
                        & group.anomaly_score.gt(decision["cutoff"])]
        records.append(dict(scope=scope, **labels, eligible_periods=len(group),
                            suppressed_periods=len(blocked), mean_suppressed_anomaly=blocked.anomaly.mean()))

    for split, group in scores[scores.method.eq(variant) & scores.eligible].groupby("split"):
        record(group, "observed", split=split, version="original")
    eligible = pairs[pairs.method.eq(variant) & pairs.eligible]
    for (split, version), group in eligible.groupby(["split", "version"]):
        record(group, "paired", split=split, version=version)
        for (magnitude, duration), cell in group.groupby(["magnitude", "duration"]):
            record(cell, "cell", split=split, version=version, magnitude=magnitude, duration=duration)
    return pd.DataFrame(records)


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


def rank_at_budget(original, targets, budget):
    """Freeze the last accepted original rank, breaking ties by field and then date."""
    candidates = original[original.eligible & original.direction.eq("negative")].sort_values(
        ["anomaly_score", "field_id", "period_start"], ascending=[False, True, True])
    if not 0 <= budget <= len(candidates):
        raise ValueError("Not enough negative forest candidates to match the rule budget.")
    if not budget:
        return original.assign(qualifying=False), targets.assign(qualifying=False)
    boundary = candidates.iloc[budget - 1]

    def ranked(rows):
        earlier = rows.field_id.lt(boundary.field_id) | (
            rows.field_id.eq(boundary.field_id) & rows.period_start.le(boundary.period_start))
        within = rows.anomaly_score.gt(boundary.anomaly_score) | (
            rows.anomaly_score.eq(boundary.anomaly_score) & earlier)
        return rows.assign(qualifying=rows.eligible & rows.direction.eq("negative") & within)

    return ranked(original), ranked(targets)


def matched_workload(plan, scores, pairs, variant):
    """Post-hoc only. Apply the same original rank boundary to every copy in a split."""
    rng = np.random.default_rng(plan["seed"])
    records = []
    for split in TESTS:
        rows = scores[scores.split.eq(split) & scores.eligible]
        fields = sorted(scores.loc[scores.split.eq(split), "field_id"].unique())
        draws = rng.integers(len(fields), size=(RESAMPLES, len(fields)))
        targets = pairs[pairs.split.eq(split)]
        targets = targets[targets.groupby("event_id").eligible.transform("all")]
        rule = rows[rows.method.eq(METHOD)]
        budget = int(rule.qualifying.sum())
        forest, ranked = rank_at_budget(rows[rows.method.eq(variant)], targets[targets.method.eq(variant)], budget)
        if len(forest) != len(rule) or forest.qualifying.sum() != budget:
            raise ValueError("Matched workloads must have identical eligible and flagged counts.")
        paired = pd.concat([targets[targets.method.eq(METHOD)], ranked], ignore_index=True)
        events = paired_outcomes(paired, pd.concat([rule, forest]), plan["baseline_rules"]["persistent_periods"])
        estimates, samples = {}, {}
        for method, original in ((METHOD, rule), (variant, forest)):
            group = events[events.method.eq(method)]
            estimates[method] = event_summary(group)
            samples[method] = bootstrap_rates(original, group, fields, draws)
        for metric in ("injected_warning_rate", "net_new_warning_rate", "injected_persistence_rate"):
            base, matched = estimates[METHOD][metric], estimates[variant][metric]
            record = dict(split=split, analysis="post_hoc", eligible=len(rule), reviews=budget,
                          review_rate=budget / len(rule), events=len(events) // 2, metric=metric,
                          rule=base, forest=matched, difference=matched - base)
            for label, sample in (("rule", samples[METHOD][metric]), ("forest", samples[variant][metric]),
                                  ("difference", samples[variant][metric] - samples[METHOD][metric])):
                record[f"{label}_ci_low"], record[f"{label}_ci_high"] = interval(sample)
            records.append(record)
    return pd.DataFrame(records)


def evaluate(plan, windows, scores, pairs):
    """Evaluate each holdout with one shared set of field draws for the two methods."""
    if any(set(frame.split) != set(TESTS) for frame in (windows, scores, pairs)):
        raise ValueError("Expected both test splits and no development rows.")
    length = plan["baseline_rules"]["persistent_periods"]
    rng = np.random.default_rng(plan["seed"])
    counts, metrics, cells, differences, details = [], [], [], [], []
    for split in TESTS:
        rows = scores[scores.split.eq(split)]
        targets = pairs[pairs.split.eq(split)]
        shared = coverage(rows[rows.method.eq(METHOD)], windows[windows.split.eq(split)], targets)
        counts.append(dict(split=split, **shared))
        usable = targets.groupby("event_id").eligible.transform("all")
        if not usable.any():
            raise ValueError(f"No comparable paired events for {split}.")
        outcomes = paired_outcomes(targets[usable], rows, length)
        details.append(outcomes)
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
            means = grouped_summary(events, ["split", "method", "magnitude", "duration"])
            cells.append(means)
            # Phase 7.8 averages over evaluable cells separately for each endpoint.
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
    detail = pd.concat(details, ignore_index=True).sort_values(["split", "method", "event_id"])
    by_history = ["split", "method", "history_complete"]
    history = grouped_summary(detail, by_history)
    history_cells = grouped_summary(detail, [*by_history, "magnitude", "duration"])
    for name in ("warning_delay", "persistence_delay", "original_warning_delay", "original_persistence_delay"):
        detail[name] = detail[name].astype("Int64")
    return (pd.DataFrame(counts), pd.DataFrame(metrics), pd.concat(cells, ignore_index=True),
            pd.DataFrame(differences), history, history_cells, detail)


def publish(tables, provenance, directory, *, reports=REPORTS, marker="evaluation_manifest.json"):
    """Stage the full set, publish the hash manifest last and roll back replacement errors."""
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, frame in zip(reports, tables, strict=True):
            frame.to_csv(stage / name, index=False, date_format="%Y-%m-%d", float_format="%.6f")
        scripts = [Path(__file__).with_name(name) for name in (
            "evaluate_holdouts.py", "validate_benchmark.py", "compare_alerts.py", "validation_sensitivity.py")]
        manifest = dict(provenance, evaluation_code_sha256=code_version(scripts),
                        csv_sha256={name: sha256(stage / name) for name in reports})
        (stage / marker).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        names = [*reports, marker]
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
    counts, metrics, cells, _, history, history_cells, detail = tables
    detail = full_season_prior(detail, pd.read_parquet(OUTPUT / "field_alerts.parquet"), plan)
    recovery = recovery_counts(scores, pairs, decision)
    matched = matched_workload(plan, scores, pairs, decision["variant"])
    publish((*tables[:-1], detail, recovery, matched), provenance, RESULTS)
    print(detail[detail.prior_warning.isna()].groupby("split").prior_rule_status_full_season.value_counts())
    print(matched.to_string(index=False))
    print(counts.to_string(index=False))
    print(metrics[["split", "method", "net_new_warnings", "original_persistent"]].to_string(index=False))
    print(history[["split", "method", "history_complete", "eligible_events", "injected_warnings",
                   "warning_misses", "mean_warning_delay"]].to_string(index=False))
    print(f"Published {len(cells)} magnitude and duration cells and {len(history_cells)} history cells.")


if __name__ == "__main__":
    main()
