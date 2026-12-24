"""Exploratory v2 benchmark: spatial-block cross-validation at equal review workload.

Neighbouring fields share weather, soil and management, so whole blocks of nearby fields are held
out together. Peers, the forest and every cutoff come from the other folds only. Four ways of
ranking a field period are compared: the statistical rule, the peer gap alone, robust Z alone and
the Isolation Forest. The 2025 holdouts were inspected before this design existed, so the results
can guide a decision but cannot confirm one.
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from src.anomaly_detection import season_stage
from src.benchmark import assign_splits, period_end_observations
from src.benchmark_baseline import load_benchmark, score_baseline
from src.benchmark_injection import candidate_windows, make_events
from src.download_imagery import request_hash, sha256
from src.features import KEYS, add_history, feature_table, period_spread
from src.field_aggregation import load_tables
from src.field_selection import PROCESSED, RESULTS, read_project
from src.process_ndvi import code_version
from src.table_io import write
from src.train_isolation_forest import anomaly_scores, fit_model

METHODS = ("rule", "gap", "robust_z", "forest")
FROZEN = "rule_frozen"
SIMPLE = ("rule", "gap", "robust_z")
RESAMPLES = 2000
RATES = {"flagged_rate": ("flagged", "periods"), "warning_rate": ("warning", "events"),
         "net_new_rate": ("net_new", "unwarned"), "persistence_rate": ("persistent", "evaluable")}
CRITERION = ("Keep the forest only if, at the primary budget with pooled equal workload, the 95% block "
             "bootstrap interval of forest minus each simple check is above zero for net-new warnings "
             "and no persistence difference is below zero.")


def field_blocks(fields, distance):
    """Label connected groups of fields whose boundaries lie within the distance."""
    near = np.array([fields.geometry.distance(shape).to_numpy() <= distance for shape in fields.geometry])
    return pd.Series(connected_components(near, directed=False)[1], index=fields.field_id.to_numpy())


def assign_folds(blocks, folds, seed):
    """Place whole blocks, largest first, into the emptiest fold."""
    sizes = blocks.value_counts().sort_index()
    if len(sizes) < folds or folds < 2:
        raise ValueError("Need at least as many blocks as folds.")
    order = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    order = sorted(order, key=lambda block: -sizes[block])
    totals, chosen = np.zeros(folds, dtype=int), {}
    for block in order:
        fold = int(np.argmin(totals))
        chosen[block] = fold
        totals[fold] += sizes[block]
    return blocks.map(chosen)


def severity(rows, method, rules, gap):
    """Larger is worse. Rows failing the method's own gate can never be flagged."""
    if method == "rule":
        return np.where(rows.robust_z <= rules["robust_z_threshold"], -rows.anomaly, -np.inf)
    if method == "gap":
        return -rows.anomaly.to_numpy()
    if method == "robust_z":
        return -rows.robust_z.to_numpy()
    return np.where(rows.anomaly <= -gap, rows.forest, -np.inf)


def budget_cutoff(values, budget):
    """Flag values strictly above the cutoff. Ties at the boundary stay unflagged together."""
    ranked = np.sort(np.asarray(values))[::-1]
    return float(ranked[budget]) if budget < len(ranked) else -np.inf


def fold_plan(plan_periods, train, test, rules):
    return dict(development_fields=sorted(train), reserved_fields=sorted(test), baseline_rules=rules,
                active_periods=[dict(start=str(p.date()), development_split="train") for p in plan_periods])


def paired_rows(scored, real, settings):
    """Lower one held-out field at a time. A target is never its own peer, so peers stay fixed."""
    windows = candidate_windows(scored[scored.split.eq("field_test")], settings["durations"])
    events = make_events(windows, settings["magnitudes"])
    base = events[["event_id", "field_id", "period_start", "duration", "magnitude"]]
    rows = base.loc[base.index.repeat(base.duration)].reset_index(drop=True)
    rows["offset"] = rows.groupby("event_id").cumcount()
    rows["period_start"] += rows.offset * pd.Timedelta(days=10)
    rows = pd.concat([rows.assign(version=v) for v in ("original", "injected")], ignore_index=True)
    metadata = ["eligible", "season_stage", "quality_status", "season_day", "within_field_spread",
                "ndvi_median", "anomaly", "mad"]
    rows = rows.join(real.set_index(KEYS)[metadata], on=KEYS, validate="many_to_one")
    drop = rows.magnitude.where(rows.version.eq("injected"), 0)
    rows["ndvi_median"] -= drop
    rows["anomaly"] -= drop
    rows["robust_z"] = 0.67449 * rows.anomaly / rows["mad"]
    rows = add_history(rows, real.set_index(KEYS).anomaly)
    return rows[rows.groupby("event_id").eligible.transform("all")].reset_index(drop=True)


def run_fold(series, spread, blocks, test, settings):
    """Return held-out original and paired rows with severities, plus training-only cutoffs."""
    rules, gap, seed = settings["rules"], settings["gap"], settings["seed"]
    train = sorted(set(blocks.index) - set(test))
    active = sorted(series.loc[series.season_stage.eq("active"), "period_start"].unique())
    plan = fold_plan(map(pd.Timestamp, active), train, test, rules)
    scored = score_baseline(assign_splits(series, plan), plan)
    real = feature_table(scored, spread, settings["start"]).join(
        scored.set_index(KEYS)[["robust_z", "mad"]], on=KEYS)
    fitted = real[real.eligible & real.split.eq("train")].reset_index(drop=True)
    original = real[real.eligible & real.split.eq("field_test")].reset_index(drop=True)
    pairs = paired_rows(scored, real, settings)

    # Forest cutoffs come from blocks its inner models never saw, like the held-out fold.
    inner = fitted.field_id.map(assign_folds(blocks[train], settings["inner_folds"], seed))
    fitted["forest"] = np.nan
    for fold in sorted(inner.unique()):
        model = fit_model(fitted[inner.ne(fold)], "relative", settings["forest"], seed)
        held = inner.eq(fold)
        fitted.loc[held, "forest"] = anomaly_scores(model, fitted[held], "relative")
    model = fit_model(fitted, "relative", settings["forest"], seed)
    for rows in (original, pairs):
        rows["forest"] = anomaly_scores(model, rows, "relative")
        for method in METHODS:
            rows[method + "_severity"] = severity(rows, method, rules, gap)
    cutoffs = {(method, share): budget_cutoff(severity(fitted, method, rules, gap), round(share * len(fitted)))
               for method in METHODS for share in settings["budgets"]}
    return original, pairs, cutoffs


def event_outcomes(pairs, flags, length):
    """One row per event: any hit, and `length` consecutive hits inside the window."""
    data = pairs[["event_id", "version", "offset"]].assign(flag=np.asarray(flags, dtype=bool))
    wide = data.pivot(index=["event_id", "version"], columns="offset", values="flag")
    grid = wide.eq(True).to_numpy()
    run = np.zeros(len(grid), dtype=int)
    longest = run.copy()
    for column in grid.T:
        run = np.where(column, run + 1, 0)
        longest = np.maximum(longest, run)
    result = pd.DataFrame(dict(warning=grid.any(axis=1), persistent=longest >= length), index=wide.index)
    result = result.unstack("version")
    info = pairs.drop_duplicates("event_id").set_index("event_id")[["field_id", "magnitude", "duration"]]
    events = info.join(pd.DataFrame(dict(
        warning=result.warning.injected, unwarned=~result.warning.original,
        net_new=result.warning.injected & ~result.warning.original,
        persistent=result.persistent.injected)))
    events["evaluable"] = events.duration >= length
    return events.reset_index()


def block_totals(original, flags, events, blocks):
    """Numerators and denominators per block, so resampling keeps neighbours together."""
    periods = pd.DataFrame(dict(block=original.field_id.map(blocks), flagged=np.asarray(flags), periods=1))
    outcomes = events.assign(block=events.field_id.map(blocks), events=1)
    columns = ["warning", "events", "net_new", "unwarned", "persistent", "evaluable"]
    return (periods.groupby("block").sum().join(outcomes.groupby("block")[columns].sum(), how="outer")
            .reindex(sorted(blocks.unique())).fillna(0).astype(float))


def rates(totals, draws=None):
    result = {}
    for name, (top, bottom) in RATES.items():
        n, d = totals[top].to_numpy(), totals[bottom].to_numpy()
        n, d = (n.sum(), d.sum()) if draws is None else (n[draws].sum(axis=1), d[draws].sum(axis=1))
        result[name] = np.divide(n, d, out=np.full(np.shape(d), np.nan), where=np.asarray(d) > 0)
    return result


def interval(values):
    values = values[np.isfinite(values)]
    return np.quantile(values, [0.025, 0.975]) if len(values) else (np.nan, np.nan)


def compare(original, pairs, cutoffs, blocks, settings):
    """Report cutoffs learned in training and cutoffs pooled to give exactly equal workload."""
    length = settings["rules"]["persistent_periods"]
    draws = np.random.default_rng(settings["seed"]).integers(
        blocks.nunique(), size=(RESAMPLES, blocks.nunique()))
    table, differences, cells = [], [], []
    frozen = -settings["rules"]["anomaly_threshold"]
    for selection in ("training_cutoff", "equal_workload"):
        for share in settings["budgets"]:
            samples, points = {}, {}
            for method in (*METHODS, FROZEN):
                column = ("rule" if method == FROZEN else method) + "_severity"
                if method == FROZEN:
                    limits = [np.nextafter(frozen, -np.inf)] * 2
                elif selection == "training_cutoff":
                    limits = [rows.fold.map({f: c[method, share] for f, c in cutoffs.items()})
                              for rows in (original, pairs)]
                else:
                    limits = [budget_cutoff(original[column], round(share * len(original)))] * 2
                flags, hits = original[column] > limits[0], pairs[column] > limits[1]
                events = event_outcomes(pairs, hits, length)
                totals = block_totals(original, flags, events, blocks)
                points[method], samples[method] = rates(totals), rates(totals, draws)
                row = dict(selection=selection, budget=share, method=method, reviews=int(flags.sum()),
                           eligible=len(original), events=len(events))
                for name in RATES:
                    row[name] = float(points[method][name])
                    row[name + "_ci_low"], row[name + "_ci_high"] = interval(samples[method][name])
                table.append(row)
                for (magnitude, duration), group in events.groupby(["magnitude", "duration"]):
                    long = group[group.evaluable]
                    cells.append(dict(selection=selection, budget=share, method=method, magnitude=magnitude,
                                      duration=duration, events=len(group), warning_rate=group.warning.mean(),
                                      persistence_rate=long.persistent.mean()))
            for method in SIMPLE:
                for name in RATES:
                    low, high = interval(samples["forest"][name] - samples[method][name])
                    differences.append(dict(
                        selection=selection, budget=share, comparison=f"forest - {method}", metric=name,
                        difference=float(points["forest"][name] - points[method][name]), ci_low=low, ci_high=high))
    return pd.DataFrame(table), pd.DataFrame(differences), pd.DataFrame(cells)


def decide(differences, primary):
    """Apply the criterion fixed before any v2 result was computed."""
    rows = differences[differences.selection.eq("equal_workload") & differences.budget.eq(primary)]
    warnings = rows[rows.metric.eq("net_new_rate")]
    persistence = rows[rows.metric.eq("persistence_rate")]
    return bool(warnings.ci_low.gt(0).all() and persistence.difference.ge(0).all())


def main():
    project = read_project()
    config = project["block_benchmark"]
    plan, series = load_benchmark(project)
    raw, _ = load_tables(project, PROCESSED)
    start = project["season"]["start"]
    spread = period_spread(period_end_observations(raw, project["season"], project["thresholds"]), start)
    series = series.drop(columns=["split", "reserved_field"])
    series["season_stage"] = season_stage(series, plan["baseline_rules"])
    settings = dict(rules=plan["baseline_rules"], start=start, seed=plan["seed"],
                    gap=project["alert_calibration"]["minimum_peer_difference"],
                    budgets=config["review_budgets"], inner_folds=config["inner_folds"],
                    magnitudes=plan["decline_magnitudes"], durations=plan["durations_periods"],
                    forest=project["isolation_forest"])
    fields = gpd.read_file(PROCESSED / "fields.gpkg", layer="original").to_crs(
        project["study_area"]["analysis_crs"])
    blocks = field_blocks(fields, config["block_distance_m"])
    folds = assign_folds(blocks, config["folds"], plan["seed"])
    originals, copies, cutoffs = [], [], {}
    for fold in range(config["folds"]):
        test = sorted(folds.index[folds.eq(fold)])
        original, pairs, cutoffs[fold] = run_fold(series, spread, blocks, test, settings)
        originals.append(original.assign(fold=fold))
        copies.append(pairs.assign(fold=fold))
        print(f"Fold {fold}: {len(test)} fields, {len(original)} periods, {pairs.event_id.nunique()} events")
    original, pairs = (pd.concat(frames, ignore_index=True) for frames in (originals, copies))
    table, differences, cells = compare(original, pairs, cutoffs, blocks, settings)
    keep = decide(differences, config["review_budgets"][0])

    RESULTS.mkdir(parents=True, exist_ok=True)
    members = pd.DataFrame(dict(field_id=blocks.index, block=blocks.to_numpy(), fold=folds.to_numpy()))
    outputs = {"block_folds.csv": members, "block_comparison.csv": table,
               "block_differences.csv": differences, "block_cells.csv": cells}
    for name, frame in outputs.items():
        write(frame, RESULTS / name)
    write(original, PROCESSED / "benchmark/block_scores.parquet")
    record = dict(status="exploratory", criterion=CRITERION, keep_forest=keep,
                  primary_budget=config["review_budgets"][0], blocks=int(blocks.nunique()),
                  largest_block=int(blocks.value_counts().max()), resamples=RESAMPLES, settings=config,
                  benchmark_key=request_hash(plan), code_sha256=code_version([Path(__file__)]),
                  csv_sha256={name: sha256(RESULTS / name) for name in outputs})
    (RESULTS / "block_decision.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(table.drop(columns=[c for c in table if "_ci_" in c]).round(3).to_string(index=False))
    print(differences[differences.budget.eq(config["review_budgets"][0])].round(3).to_string(index=False))
    print("Keep forest:", keep)


if __name__ == "__main__":
    main()
