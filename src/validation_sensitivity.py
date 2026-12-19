"""One-at-a-time validation checks with fixed models and no changes to saved inputs."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from src import score_isolation_forest as scoring
from src.anomaly_detection import PERSISTENT, TEN_DAYS
from src.benchmark import assign_splits, period_end_observations
from src.benchmark_baseline import score_baseline
from src.benchmark_injection import METHOD, endpoints
from src.download_imagery import Grid, load_manifest, sha256
from src.features import KEYS, add_history, feature_table, period_spread
from src.field_aggregation import composites, interior_indices, pixel_stats, read_ndvi
from src.field_selection import PROCESSED
from src.process_ndvi import SUMMARY, code_version, processing_key
from src.train_isolation_forest import development_rows, load_models
from src.validate_benchmark import compare_rows

MEASUREMENT_GRID = (("minimum_valid_pixel_coverage", (0.70, 0.90)),
                    ("minimum_corn_fraction", (0.95, 0.98)), ("minimum_peers", (30, 45)))
POLICY_GRID = (("recovery_only_above_deficit", (True,)), ("recovery_change", (0.03, 0.08)),
               ("spread_quantile", (0.90, 0.99)))
DECISION_GRID = (("variant", ("augmented",)), ("cutoff", (0.40, 0.45)),
                 ("anomaly_threshold", (-0.13, -0.20)), ("robust_z_threshold", (-1.5, -2.5)),
                 ("persistent_periods", (1, 3)))


def validation_source(plan):
    """Two lags plus the dip detector's lookback are the only earlier inputs needed."""
    dates = [p for p in plan["active_periods"] if p["development_split"] == "validation"]
    start = pd.Timestamp(dates[0]["start"]) - 2 * TEN_DAYS
    end = pd.Timestamp(dates[-1]["end"])
    lookback = pd.Timedelta(days=plan["quality_thresholds"]["temporal_dip_window_days"])
    raw = pd.read_parquet(PROCESSED / "field_observations.parquet", filters=[
        ("field_id", "in", plan["development_fields"]),
        ("acquisition_date", ">=", start - lookback), ("acquisition_date", "<=", end)])
    return raw, dict(start=start, end=end)


def inset_observations(project, raw, distances):
    """Change only the NDVI sampling footprint on the fixed development inventory."""
    path = PROCESSED / "fields.gpkg"
    fields = gpd.read_file(path, layer="original").to_crs(project["study_area"]["analysis_crs"])
    fields = fields[fields.field_id.isin(raw.field_id)]
    manifest = load_manifest()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    grid = Grid(**manifest["grid"])
    indices = {m: interior_indices(fields.set_geometry(fields.buffer(-m)), grid) for m in distances}
    inventory, code = sha256(path), code_version()
    rows = {m: [] for m in distances}
    for timestamp in sorted(raw.acquisition_date.unique()):
        date = timestamp.strftime("%Y-%m-%d")
        source = manifest["observations"][date]
        record = summary[date]
        if (source["status"] != "ok" or record["date"] != date
                or record["product_ids"] != source["product_ids"]
                or record["processing_key"] != processing_key(source, project, inventory, code)):
            raise ValueError(f"Stale NDVI on {date}. Run python -m src.process_ndvi --season.")
        image = read_ndvi(record, grid)
        for distance, pixels in indices.items():
            for field, positions in pixels.items():
                stats = pixel_stats(image.flat[positions], project["thresholds"])
                rows[distance].append(dict(field_id=field, acquisition_date=timestamp, **stats))
    return {m: pd.DataFrame(data) for m, data in rows.items()}


def verify_inset(project, raw):
    distance = project["thresholds"]["field_inset_m"]
    measured = inset_observations(project, raw, (distance,))[distance]
    keys = ["field_id", "acquisition_date"]
    columns = keys + ["ndvi_median", "ndvi_p10", "ndvi_p90", "valid_fraction", "valid_pixels"]
    compare_rows(measured[columns], raw[columns], keys, "Configured inset observations")


def rebuild(raw, span, plan, project, policy, template, **change):
    """Recompute the peer pool, composites and history, then retain complete validation pairs."""
    if (not set(raw.field_id).issubset(plan["development_fields"])
            or raw.acquisition_date.max() > span["end"] or not template.split.eq("validation").all()):
        raise ValueError("Only development data through validation are allowed.")
    config = project["thresholds"] | change
    use = raw.valid_fraction.ge(config["minimum_valid_pixel_coverage"]) & raw.valid_pixels.ge(
        config["minimum_valid_pixels"])
    observations = period_end_observations(raw.assign(quality_pass=use), span, config)
    observations = observations[observations.acquisition_date.ge(span["start"])]
    rules = plan["baseline_rules"].copy()
    if "minimum_peers" in change:
        rules["minimum_peers"] = change["minimum_peers"]
    local = dict(plan, development_fields=sorted(raw.field_id.unique()), reserved_fields=[], baseline_rules=rules)
    series = assign_splits(composites(observations, **span), local)
    baseline = score_baseline(series, local)
    start = project["season"]["start"]
    features = feature_table(baseline, period_spread(observations, start), start)
    history = features.set_index(KEYS).anomaly
    real = features[features.split.eq("validation")].join(
        baseline.set_index(KEYS)[["robust_z", "peer_median", "mad"]], on=KEYS)
    real = scoring.prepare(real, policy)

    # Each target is excluded from its own peers, so its event cannot change their median or MAD.
    cols = [*scoring.PAIR_KEYS, *KEYS, "magnitude"]
    pairs = template[cols].join(real.set_index(KEYS), on=KEYS, validate="many_to_one")
    available = pairs.eligible.eq(True).groupby(pairs.event_id).transform("all")
    pairs = pairs[available].copy()
    pairs["ndvi_median"] -= pairs.magnitude.where(pairs.version.eq("injected"), 0)
    pairs["anomaly"] = pairs.ndvi_median - pairs.peer_median
    pairs["robust_z"] = 0.67449 * pairs.anomaly / pairs["mad"]
    pairs = scoring.prepare(add_history(pairs, history), policy)
    return real, pairs


def check_validation(rows, pairs):
    if any(set(frame.split) != {"validation"} or frame.reserved_field.any() for frame in (rows, pairs)):
        raise ValueError("Sensitivity checks require validation rows only.")


def validation_direction(rows, policy):
    """Recompute labels from the scenario policy without altering frozen inputs."""
    data = rows.assign(direction=scoring.direction(rows, policy))
    if policy.get("recovery_only_above_deficit", False):
        deficit = data.anomaly.le(-policy["minimum_peer_difference"])
        data.loc[deficit & data.direction.eq("recovery"), "direction"] = "negative"
    return data


def paired_endpoints(targets, length):
    measured = endpoints(targets, length)
    events = measured.set_index(["method", "event_id", "version"]).unstack("version")
    return pd.DataFrame(dict(warning=events.warning.injected, original=events.warning.original,
                             persistent=events.persistent.injected,
                             can_persist=events.persistence_evaluable.injected))


def validation_scores(rows, pairs, models, decision):
    """Return workload and one paired endpoint per validation event and method."""
    check_validation(rows, pairs)
    policy = decision["policy"]
    scored = scoring.score_both(validation_direction(rows, policy), models, decision)
    targets = scoring.score_both(validation_direction(pairs, policy), models, decision)
    events = paired_endpoints(targets, decision["baseline_rules"]["persistent_periods"])
    result = {}
    for method, original in scored.groupby("method"):
        result[method] = original[original.eligible].set_index(KEYS), events.loc[method]
    return result


def summarize(setting, value, scores, reference):
    """Expose changing denominators and compare each run with the same baseline events."""
    for method, (rows, events) in scores.items():
        baseline_method = METHOD if method == METHOD else next(m for m in reference if m != METHOD)
        base_rows, base = reference[baseline_method]
        matched = base.loc[events.index]
        long = events[events.can_persist]
        common = matched.can_persist & events.can_persist
        yield dict(split="validation", setting=setting, value=value, method=method,
                   eligible=len(rows), gained_rows=len(rows.index.difference(base_rows.index)),
                   lost_rows=len(base_rows.index.difference(rows.index)),
                   reviews=rows.qualifying.sum(), persistent_reviews=rows.alert_status.eq(PERSISTENT).sum(),
                   events=len(events), excluded_events=len(base)-len(events),
                   warnings=events.warning.sum(), warning_rate=events.warning.mean(),
                   original_warnings=events.original.sum(), net_new=(events.warning & ~events.original).sum(),
                   matched_baseline_rate=matched.warning.mean(),
                   warnings_gained=(events.warning & ~matched.warning).sum(),
                   warnings_lost=(~events.warning & matched.warning).sum(),
                   persistence_evaluable=len(long), persistent=long.persistent.sum(),
                   persistence_rate=long.persistent.mean(),
                   common_persistence_events=common.sum(),
                   common_persistence_rate=events.loc[common, "persistent"].mean(),
                   matched_baseline_persistence_rate=matched.loc[common, "persistent"].mean())


def operating_curve(rows, pairs, models, decision):
    """Sweep validation thresholds on one list of paired events, without choosing a winner."""
    check_validation(rows, pairs)
    rules, variant = decision["baseline_rules"], decision["variant"]
    length = rules["persistent_periods"]
    original = scoring.score_both(rows, models, decision)
    targets = scoring.score_both(pairs, models, decision)
    points = []
    for method, setting, grid, default in (
        (METHOD, "anomaly_threshold", [i / 100 for i in range(-30, 1, 2)] + [-0.13],
         rules["anomaly_threshold"]),
        (variant, "cutoff", [i / 1000 for i in range(300, 701, 25)] + [0.405, 0.410, 0.414],
         decision["cutoff"]),
    ):
        real = original[original.method.eq(method) & original.eligible]
        copies = targets[targets.method.eq(method)]
        for value in sorted(set([*grid, default])):
            if method == METHOD:
                trial = dict(rules, anomaly_threshold=value)
                reviews = scoring.statistical(real, trial).qualifying.sum()
                alerts = scoring.statistical(copies, trial)
            else:
                reviews = scoring.classify(real, value, length).qualifying.sum()
                alerts = scoring.classify(copies, value, length)
            events = paired_endpoints(alerts, length).loc[method]
            unflagged = events[~events.original]
            long = events[events.can_persist]
            points.append(dict(split="validation", method=method, setting=setting, value=str(value),
                               frozen=value == default, eligible=len(real), reviews=reviews,
                               review_rate=reviews / len(real), events=len(events),
                               warnings=events.warning.sum(), warning_rate=events.warning.mean(),
                               previously_unwarned=len(unflagged), net_new_warnings=unflagged.warning.sum(),
                               net_new_warning_rate=unflagged.warning.mean(), persistence_evaluable=len(long),
                               persistent=long.persistent.sum(), persistence_rate=long.persistent.mean()))
    return pd.DataFrame(points)


def sensitivity(project, plan, *, include_curve=False):
    """Use saved validation events as a fixed list. Change one setting at a time."""
    models, features = load_models(project, plan)
    train, _ = development_rows(features, plan)
    inputs = scoring.frozen_inputs(project, plan, features, train)
    frozen = scoring.frozen_selection(scoring.DECISION, inputs)
    policy = frozen["policy"]
    original, targets, _ = scoring.read_inputs(plan, features, ["validation"], policy)
    reference = validation_scores(original, targets, models, frozen)
    results = list(summarize("baseline", "frozen", reference, reference))

    raw, span = validation_source(plan)

    def replay(data, **change):
        rows, pairs = rebuild(data, span, plan, project, policy, targets, **change)
        return validation_scores(rows, pairs, models, frozen)

    # Check the faster target-only simulation against the full Phase 7 injection runs.
    for method, (rows, events) in replay(raw).items():
        base_rows, base_events = reference[method]
        columns = ["anomaly_score", "alert_status"]
        compare_rows(rows.reset_index()[KEYS + columns], base_rows.reset_index()[KEYS + columns],
                     KEYS, "Validation scores")
        compare_rows(events.reset_index(), base_events.reset_index(), ["event_id"], "Validation events")

    for setting, values in MEASUREMENT_GRID:
        for value in values:
            if setting == "minimum_corn_fraction":
                scores = replay(raw[raw.corn_fraction >= value])
            else:
                scores = replay(raw, **{setting: value})
            results.extend(summarize(setting, value, scores, reference))
    verify_inset(project, raw)
    for distance, data in inset_observations(project, raw, (5, 20)).items():
        results.extend(summarize("field_inset_m", distance, replay(data), reference))

    for setting, values in DECISION_GRID:
        for value in values:
            decision = dict(frozen, baseline_rules=frozen["baseline_rules"].copy())
            if setting in decision["baseline_rules"]:
                decision["baseline_rules"][setting] = value
            else:
                decision[setting] = value
            scores = validation_scores(original, targets, models, decision)
            if setting != "persistent_periods":
                affected = METHOD if setting in decision["baseline_rules"] else decision["variant"]
                scores = {affected: scores[affected]}
            results.extend(summarize(setting, value, scores, reference))
    for setting, values in POLICY_GRID:
        for value in values:
            alternative = dict(policy, **{setting: value})
            if setting == "spread_quantile":
                alternative["spread_threshold"] = float(train.within_field_spread.quantile(value))
            scores = validation_scores(original, targets, models, dict(frozen, policy=alternative))
            variant = frozen["variant"]
            results.extend(summarize(setting, value, {variant: scores[variant]}, reference))
    relaxed = dict(frozen["baseline_rules"], anomaly_threshold=-0.13, robust_z_threshold=-1.5)
    scores = validation_scores(original, targets, models, dict(frozen, baseline_rules=relaxed))
    results.extend(summarize("anomaly_and_robust_z", "-0.13 / -1.5", {METHOD: scores[METHOD]}, reference))
    if include_curve:
        return pd.DataFrame(results), frozen, operating_curve(original, targets, models, frozen)
    return pd.DataFrame(results), frozen
