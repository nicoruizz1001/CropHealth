"""Phase 7.6: calendar-aligned benchmark features and a seasonality diagnostic."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly_detection import TEN_DAYS
from src.benchmark import period_end_observations
from src.benchmark_baseline import load_benchmark, score_baseline
from src.benchmark_injection import CODE_FILES, HOLDOUTS, METHOD, write
from src.download_imagery import request_hash, sha256
from src.field_selection import PROCESSED, RESULTS, read_project
from src.process_ndvi import code_version

KEYS = ["field_id", "period_start"]
CODE = [Path(__file__), *(Path(__file__).with_name(name) for name in ("benchmark.py", "field_aggregation.py"))]
RELATIVE = ["anomaly", "anomaly_change", "trailing_anomaly_std", "within_field_spread"]
FEATURE_SETS = {"relative": RELATIVE, "augmented": RELATIVE + ["ndvi_median", "season_day"]}
OPTIONAL = ["anomaly_change", "trailing_anomaly_std"]
DIAGNOSTICS = ["valid_observations", "mean_valid_fraction", "max_valid_fraction", "peer_count"]


def model_inputs(rows, variant="relative"):
    """Select only numeric predictors. Preserve missing history for train-only imputation."""
    return rows.loc[:, FEATURE_SETS[variant]].astype(float)


def period_spread(observations, start):
    """Median within-acquisition P90 minus P10 over dates contributing to the composite."""
    used = observations.loc[observations.quality_pass & ~observations.temporal_dip].copy()
    elapsed = pd.to_datetime(used.acquisition_date).dt.normalize() - pd.Timestamp(start)
    used["period_start"] = pd.Timestamp(start) + (elapsed // TEN_DAYS) * TEN_DAYS
    spread = used.ndvi_p90 - used.ndvi_p10
    if not np.isfinite(spread).all() or (spread < 0).any():
        raise ValueError("Invalid NDVI percentiles on a contributing acquisition.")
    used["within_field_spread"] = spread
    return used.groupby(KEYS).agg(within_field_spread=("within_field_spread", "median"),
                                  contributing_dates=("acquisition_date", "size"))


def add_history(rows, history):
    """Use the exact two prior calendar periods, including earlier context when available."""
    data = rows.copy()
    lags = []
    for lag in (1, 2):
        index = pd.MultiIndex.from_arrays([data.field_id, data.period_start - lag * TEN_DAYS])
        previous = history.reindex(index).to_numpy(dtype=float)
        if "event_id" in data:
            # The target is absent from its own peer pool. Only lags inside this
            # particular injected window shift by the event's uniform decline.
            changed = data.version.eq("injected") & data.offset.ge(lag)
            previous = previous - data.magnitude.where(changed, 0).to_numpy()
        lags.append(previous)
    current = data.anomaly.to_numpy(dtype=float)
    data["anomaly_change"] = current - lags[0]
    data["trailing_anomaly_std"] = np.std([current, *lags], axis=0, ddof=0)
    return data


def feature_table(scored, spread, season_start):
    """Keep all real rows for history and auditing. Only active, scorable rows are eligible."""
    cols = [*KEYS, "period_end", "split", "reserved_field", "season_stage",
            "quality_status", "ndvi_median", "anomaly", *DIAGNOSTICS]
    rows = scored[cols].join(spread, on=KEYS, validate="one_to_one")
    if not rows.contributing_dates.fillna(0).eq(rows.valid_observations).all():
        raise ValueError("Contributing dates disagree with period-end composites.")
    rows = rows.drop(columns="contributing_dates")
    rows["season_day"] = (rows.period_start - pd.Timestamp(season_start)).dt.days
    rows["eligible"] = (rows.season_stage.eq("active") & rows.quality_status.eq("ok")
                        & np.isfinite(rows[["ndvi_median", "anomaly", "within_field_spread"]]).all(axis=1))
    return add_history(rows, rows.set_index(KEYS).anomaly)


def paired_features(real, events, scores):
    """Build target rows for paired events without duplicating any training examples."""
    targets = scores.loc[scores.method.eq(METHOD), [
        "event_id", "version", "offset", "period_start", "ndvi_median", "anomaly"]]
    details = events[["event_id", "field_id", "magnitude", "period_start", "duration"]]
    rows = targets.merge(details.rename(columns={"period_start": "onset"}),
                         on="event_id", how="left", validate="many_to_one")
    if (len(rows) != 2 * events.duration.sum()
            or not rows.version.isin(["original", "injected"]).all()
            or not rows.offset.between(0, rows.duration - 1).all()
            or not rows.period_start.eq(rows.onset + rows.offset * TEN_DAYS).all()
            or rows.duplicated(["event_id", "version", "offset"]).any()):
        raise ValueError("Incomplete or duplicate injection scores.")
    metadata = ["split", "reserved_field", "eligible", "season_day", "within_field_spread",
                *DIAGNOSTICS]
    indexed = real.set_index(KEYS)
    rows = rows.join(indexed[metadata], on=KEYS, validate="many_to_one")
    if not rows.split.isin(HOLDOUTS).all():
        raise ValueError("Injection target outside holdouts.")
    original = indexed.reindex(pd.MultiIndex.from_frame(rows[KEYS]))
    drop = rows.magnitude.where(rows.version.eq("injected"), 0).to_numpy()
    for column in ("anomaly", "ndvi_median"):
        if not np.allclose(rows[column], original[column].to_numpy() - drop, rtol=0, atol=1e-12):
            raise ValueError("Injection scores disagree with the unmodified benchmark.")
    return add_history(rows, indexed.anomaly)


def availability(rows):
    active = rows[rows.season_stage.eq("active")].copy()
    active["missing_change"] = active.eligible & active.anomaly_change.isna()
    active["missing_variability"] = active.eligible & active.trailing_anomaly_std.isna()
    active["complete"] = active.eligible & active[OPTIONAL].notna().all(axis=1)
    return active.groupby("split", sort=False).agg(
        rows=("field_id", "size"), eligible=("eligible", "sum"), complete=("complete", "sum"),
        missing_change=("missing_change", "sum"), missing_variability=("missing_variability", "sum"),
        mean_valid_fraction=("mean_valid_fraction", "mean")).reset_index()


def seasonality_check(rows):
    """Compare squared standardized distances on identical complete development rows."""
    sample = rows[rows.eligible & rows.split.isin(["train", "validation"])].dropna(subset=OPTIONAL)
    sample = sample.reset_index(drop=True)
    training = sample.split.eq("train")
    if not training.any():
        raise ValueError("No complete training rows for seasonality check.")
    records = []
    for variant in FEATURE_SETS:
        inputs = model_inputs(sample, variant)
        train = inputs[training]
        scale = train.std(ddof=0).replace(0, 1)
        squared = ((inputs - train.mean()) / scale) ** 2
        score = squared.mean(axis=1)
        for (split, start), group in sample.groupby(["split", "period_start"]):
            idx = group.index
            contributions = squared.loc[idx].sum()
            total = contributions.sum()
            records.append(dict(variant=variant, split=split, period_start=start,
                                rows=len(idx), mean_score=score.loc[idx].mean(),
                                median_score=score.loc[idx].median(),
                                ndvi_share=contributions.get("ndvi_median", 0) / total if total else np.nan,
                                day_share=contributions.get("season_day", 0) / total if total else np.nan))
    return pd.DataFrame(records)


def feature_key(plan, season):
    injection_key = request_hash({"plan": plan, "code": code_version(CODE_FILES)})
    return request_hash({"injection_key": injection_key, "season": season,
                         "code": code_version(CODE)})


def main():
    project = read_project()
    plan, series = load_benchmark(project)
    output = PROCESSED / "benchmark"
    injection_key = request_hash({"plan": plan, "code": code_version(CODE_FILES)})
    events, scores = (pd.read_parquet(output / name) for name in
                      ("injection_events.parquet", "injection_scores.parquet"))
    if any(frame.attrs.get("injection_key") != injection_key for frame in (events, scores)):
        raise SystemExit("Stale injection data. Run python -m src.benchmark_injection.")
    # Rebuild from the hash-checked acquisition file, never its retrospective dip flags.
    observations = period_end_observations(pd.read_parquet(PROCESSED / "field_observations.parquet"),
                                           project["season"], plan["quality_thresholds"])
    start = project["season"]["start"]
    real = feature_table(score_baseline(series, plan), period_spread(observations, start), start)
    paired = paired_features(real, events, scores)
    counts = availability(real)
    comparison = seasonality_check(real)
    key = feature_key(plan, project["season"])
    for frame in (real, paired):
        frame.attrs = {"feature_key": key}
    write(real, output / "features.parquet")
    write(paired, output / "injection_features.parquet")
    write(counts, RESULTS / "feature_coverage.csv")
    write(comparison, RESULTS / "feature_seasonality.csv")
    schema = {"feature_key": key, "feature_sets": FEATURE_SETS, "optional": OPTIONAL,
              "diagnostics": DIAGNOSTICS, "history_periods": 3,
              "features_sha256": sha256(output / "features.parquet")}
    (RESULTS / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(counts.to_string(index=False))
    print(f"{len(paired)} paired target rows across {len(events)} events")


if __name__ == "__main__":
    main()
