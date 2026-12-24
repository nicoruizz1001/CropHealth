"""Calibrate on validation, then score both holdouts with the saved decision."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly_detection import PERSISTENT, TEN_DAYS
from src.benchmark_baseline import load_benchmark
from src.benchmark_injection import CODE_FILES, METHOD, endpoints, summarize, write
from src.download_imagery import request_hash, sha256
from src.features import FEATURE_SETS, KEYS, OPTIONAL, paired_features
from src.field_selection import PROCESSED, RESULTS, read_project
from src.process_ndvi import code_version
from src.train_isolation_forest import anomaly_scores, development_rows, load_models, valid_inputs

OUTPUT = PROCESSED / "benchmark"
DECISION = RESULTS / "isolation_forest_selection.json"
PAIR_KEYS = ["event_id", "version", "offset"]
TESTS = ["time_test", "field_test"]


def direction(rows, policy):
    """Classify the peer difference. An improving field that still trails its peers stays negative."""
    gap = policy["minimum_peer_difference"]
    return np.select(
        [~rows.eligible, rows.anomaly.ge(gap), rows.anomaly.le(-gap),
         rows.anomaly_change.ge(policy["recovery_change"]), rows.within_field_spread.ge(policy["spread_threshold"])],
        ["unavailable", "high", "negative", "recovery", "wide spread"], default="near peers")


def apply_status(rows, hits, length):
    """Count runs within a field and split, or within one version of one synthetic event."""
    keys = ["event_id", "version"] if "event_id" in rows else ["field_id", "split"]
    data = rows.assign(qualifying=rows.eligible & hits).sort_values(keys + ["period_start"])
    adjacent = data.groupby(keys).period_start.diff().eq(TEN_DAYS)
    runs = (~adjacent | ~data.qualifying.shift(fill_value=False)).cumsum()
    data["persistence"] = data.qualifying.groupby(runs).cumsum()
    data.loc[~data.qualifying, "persistence"] = 0
    data["alert_status"] = np.select(
        [~data.eligible, data.persistence.ge(length), data.qualifying],
        ["insufficient data", PERSISTENT, "watch"], default="normal")
    return data


def statistical(rows, rules):
    data = rows.assign(method=METHOD, anomaly_score=-rows.robust_z.where(rows.eligible))
    hits = data.anomaly.le(rules["anomaly_threshold"]) & data.robust_z.le(rules["robust_z_threshold"])
    return apply_status(data, hits, rules["persistent_periods"])


def score_model(rows, model, variant):
    data = rows.assign(method=variant, anomaly_score=np.nan)
    if data.eligible.any():
        data.loc[data.eligible, "anomaly_score"] = anomaly_scores(model, data[data.eligible], variant)
    return data


def cutoff_for_budget(scored, budget):
    """Use strict > so tied scores stay together and the maximum gives zero reviews."""
    values = scored.loc[scored.direction.eq("negative") & scored.eligible, "anomaly_score"]
    if values.empty:
        raise ValueError("No eligible negative validation examples for calibration.")
    counts = values.value_counts().sort_index(ascending=False)
    # Each cutoff excludes its own ties. Include a candidate accepting every score.
    options = [(int(n), float(c)) for c, n in (counts.cumsum() - counts).items()]
    options.append((len(values), float(np.nextafter(values.min(), -np.inf))))
    return min(options, key=lambda pair: (abs(pair[0] - budget), pair[0]))[1]


def classify(scored, cutoff, length):
    hits = scored.direction.eq("negative") & scored.anomaly_score.gt(cutoff)
    return apply_status(scored, hits, length)


def prepare(rows, policy):
    data = rows.copy()
    data["history_complete"] = data[OPTIONAL].notna().all(axis=1)
    data["eligible"] = valid_inputs(data) & np.isfinite(data.robust_z)
    data["direction"] = direction(data, policy)
    return data


def read_inputs(plan, real, splits, policy):
    """Load only the requested splits. Verify paired predictors against event definitions."""
    filters = [("split", "in", splits)]
    alerts = pd.read_parquet(OUTPUT / "field_alerts.parquet", filters=filters)
    if alerts.attrs.get("benchmark_key") != request_hash(plan):
        raise SystemExit("Stale statistical baseline. Run python -m src.benchmark_baseline.")
    original = real.loc[real.split.isin(splits)].join(
        alerts.set_index(KEYS).robust_z, on=KEYS, validate="one_to_one")
    if (len(original) != len(alerts) or original.loc[original.eligible, "robust_z"].isna().any()):
        raise SystemExit("Incomplete baseline scores. Run python -m src.benchmark_baseline.")
    events = pd.read_parquet(OUTPUT / "injection_events.parquet", filters=filters)
    pairs = pd.read_parquet(OUTPUT / "injection_features.parquet", filters=filters)
    scores = pd.read_parquet(OUTPUT / "injection_scores.parquet",
                             filters=[("event_id", "in", events.event_id.tolist())])
    key = request_hash({"plan": plan, "code": code_version(CODE_FILES)})
    if any(frame.attrs.get("injection_key") != key for frame in (events, scores)):
        raise SystemExit("Stale injection data. Run python -m src.benchmark_injection.")
    expected = paired_features(real, events, scores)
    if (pairs.attrs.get("feature_key") != real.attrs["feature_key"]
            or not pairs.set_index(PAIR_KEYS).sort_index().equals(
                expected.set_index(PAIR_KEYS).sort_index())):
        raise SystemExit("Stale paired features. Run python -m src.features.")
    baseline = scores[scores.method.eq(METHOD)].set_index(PAIR_KEYS)
    pairs = pairs.join(baseline.robust_z, on=PAIR_KEYS, validate="one_to_one")
    pairs = pairs.join(original.set_index(KEYS).period_end, on=KEYS, validate="many_to_one")
    if pairs.period_end.isna().any():
        raise ValueError("Event falls outside the selected original periods.")
    original, pairs = prepare(original, policy), prepare(pairs, policy)
    # Both methods and both versions must cover every period of a compared event.
    pairs["eligible"] = pairs.groupby("event_id").eligible.transform("all")
    pairs.loc[~pairs.eligible, "direction"] = "unavailable"
    return original, pairs, events


def validation_metrics(original, pairs, events, length):
    comparable = pairs[pairs.eligible]
    measured = endpoints(comparable, length)
    summary = summarize(events, measured)
    # Give equal weight to each magnitude/duration cell within each endpoint.
    first = summary.warning_rate.mean()
    persistent = summary.persistence_rate.mean()
    if not np.isfinite([first, persistent]).all():
        raise ValueError("Need validation examples for both warning and persistence.")
    return dict(method=original.method.iloc[0], eligible=int(original.eligible.sum()),
                reviews=int(original.qualifying.sum()), events=int(summary.events.sum()),
                warning_rate=first, persistence_rate=persistent,
                objective=(first + persistent) / 2), summary


def calibrate(original, pairs, events, models, rules):
    if any(set(frame.split) != {"validation"} for frame in (original, pairs, events)):
        raise ValueError("Calibration requires validation rows only.")
    length = rules["persistent_periods"]
    base = statistical(original, rules)
    budget = int(base.qualifying.sum())
    baseline, summary = validation_metrics(base, statistical(pairs, rules), events, length)
    metrics, summaries = [baseline], [summary]
    for variant in FEATURE_SETS:
        scored = score_model(original, models[variant], variant)
        cutoff = cutoff_for_budget(scored, budget)
        targets = score_model(pairs, models[variant], variant)
        record, detail = validation_metrics(classify(scored, cutoff, length),
                                            classify(targets, cutoff, length), events, length)
        metrics.append(dict(record, cutoff=cutoff))
        summaries.append(detail)
    best = min(metrics[1:], key=lambda x: (abs(x["reviews"] - budget), x["reviews"],
                                           -x["objective"], x["method"] != "relative"))
    choice = dict(variant=best["method"], cutoff=best["cutoff"], comparison=">",
                  validation_budget=budget, validation_rows=baseline["eligible"],
                  negative_candidates=int(base.direction.eq("negative").sum()))
    return choice, pd.DataFrame(metrics), pd.concat(summaries, ignore_index=True)


def score_both(rows, models, decision):
    rules = decision["baseline_rules"]
    variant = decision["variant"]
    scored = score_model(rows, models[variant], variant)
    forest = classify(scored, decision["cutoff"], rules["persistent_periods"])
    result = pd.concat([statistical(rows, rules), forest], ignore_index=True)
    result.attrs = {"decision_key": request_hash(decision)}
    return result


def frozen_selection(path, inputs):
    if not path.is_file():
        raise SystemExit("Run python -m src.score_isolation_forest calibrate first.")
    decision = json.loads(path.read_text(encoding="utf-8"))
    key = decision.pop("decision_key", None)
    if key != request_hash(decision) or any(decision.get(k) != v for k, v in inputs.items()):
        raise SystemExit("Frozen selection changed or inputs are stale. Review calibration before scoring.")
    return decision


def frozen_inputs(project, plan, real, train):
    """Reconstruct the settings and provenance shared by scoring and the audit."""
    policy = project["alert_calibration"].copy()
    policy["spread_threshold"] = float(train.within_field_spread.quantile(policy["spread_quantile"]))
    return dict(policy=policy, baseline_rules=plan["baseline_rules"], feature_key=real.attrs["feature_key"],
                model_sha256=sha256(OUTPUT / "isolation_forest.joblib"),
                scoring_code_sha256=code_version([Path(__file__)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "score"])
    args = parser.parse_args()
    project = read_project()
    plan, _ = load_benchmark(project)
    models, real = load_models(project, plan)
    train, _ = development_rows(real, plan)
    inputs = frozen_inputs(project, plan, real, train)
    if args.stage == "calibrate":
        original, pairs, events = read_inputs(plan, real, ["validation"], inputs["policy"])
        selection, metrics, detail = calibrate(original, pairs, events, models, plan["baseline_rules"])
        decision = {**inputs, **selection}
        decision["decision_key"] = request_hash(decision)
        write(metrics, RESULTS / "validation_comparison.csv")
        write(detail, RESULTS / "validation_injections.csv")
        tmp = DECISION.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(DECISION)
        print(metrics.to_string(index=False))
        print(selection)
        return

    decision = frozen_selection(DECISION, inputs)
    original, pairs, _ = read_inputs(plan, real, TESTS, decision["policy"])
    for name, frame in (("holdout_scores", original), ("holdout_injection_scores", pairs)):
        result = score_both(frame, models, decision)
        write(result, OUTPUT / f"{name}.parquet")
        print(name, result.groupby(["split", "method"]).eligible.agg(["size", "sum"]))


if __name__ == "__main__":
    main()
