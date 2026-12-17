"""Score period-end composites using only the saved development reference fields."""

import json

import pandas as pd

from src.anomaly_detection import PERSISTENT, alert_key, detect, rank_episodes
from src.benchmark import assign_splits
from src.download_imagery import request_hash, sha256
from src.field_selection import PROCESSED, RESULTS, read_project


def score_baseline(series, plan):
    """Use the same reference population for development and reserved targets."""
    expected = assign_splits(series, plan)
    if not expected[["split", "reserved_field"]].equals(series[["split", "reserved_field"]]):
        raise ValueError("Benchmark split labels disagree with the saved plan.")
    return detect(series, plan["baseline_rules"], reference_fields=plan["development_fields"])


def summarize(alerts):
    active = alerts[alerts.season_stage.eq("active")]
    return active.groupby("split", sort=False).agg(
        rows=("field_id", "size"), scored=("robust_z", "count"),
        min_peers=("peer_count", "min"), max_peers=("peer_count", "max"),
        watches=("alert_status", lambda x: x.eq("watch").sum()),
        persistent=("alert_status", lambda x: x.eq(PERSISTENT).sum()),
    ).reset_index()


def compare_episodes(original, baseline, fields):
    """Keep both sides of changed date ranges and episodes unique to either run."""
    keys = ["field_id", "period_start", "period_end"]
    episodes = rank_episodes(original).merge(
        rank_episodes(baseline), how="outer", on=keys,
        suffixes=("_phase6", "_benchmark"), validate="one_to_one", indicator=True,
    )
    episodes["match"] = episodes.pop("_merge").map(
        {"both": "both", "left_only": "phase6_only", "right_only": "benchmark_only"})
    for col in ("rank_phase6", "rank_benchmark", "periods_phase6", "periods_benchmark"):
        episodes[col] = episodes[col].astype("Int64")
    splits = baseline[["field_id", "period_start", "split"]]
    comparison = (episodes.merge(splits, on=["field_id", "period_start"], validate="many_to_one")
                  .merge(fields[["field_id", "sample_rank"]], on="field_id", validate="many_to_one")
                  .sort_values(["rank_phase6", "rank_benchmark"]))
    first = ["sample_rank", "split", "match", *keys]
    return comparison[first + [c for c in comparison if c not in first]]


def load_benchmark(project):
    """Return the saved split plan and period-end series after checking they are current."""
    series_path = PROCESSED / "benchmark" / "field_timeseries.parquet"
    plan_path = RESULTS / "benchmark_splits.json"
    if not plan_path.exists() or not series_path.exists():
        raise SystemExit("Missing benchmark inputs. Run python -m src.benchmark.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if (plan.get("series_sha256") != sha256(series_path)
            or plan["baseline_rules"] != project["anomaly_detection"]
            or any(project["thresholds"][k] != v for k, v in plan["quality_thresholds"].items())
            or any(sha256(PROCESSED / k) != v for k, v in plan["input_sha256"].items())):
        raise SystemExit("Stale benchmark inputs. Run python -m src.benchmark.")
    return plan, pd.read_parquet(series_path)


def main():
    project = read_project()
    output = PROCESSED / "benchmark"
    plan, series = load_benchmark(project)
    if not (PROCESSED / "field_alerts.parquet").exists():
        raise SystemExit("Missing Phase 6 alerts. Run python -m src.anomaly_detection.")
    original = pd.read_parquet(PROCESSED / "field_alerts.parquet")
    if original.attrs.get("alert_key") != alert_key(project, PROCESSED):
        raise SystemExit("Stale Phase 6 comparison. Run python -m src.anomaly_detection.")

    baseline = score_baseline(series, plan)
    summary = summarize(baseline)
    comparison = compare_episodes(original, baseline, pd.read_parquet(PROCESSED / "fields.parquet"))
    baseline.attrs["benchmark_key"] = request_hash(plan)
    baseline.to_parquet(output / "field_alerts.parquet", index=False)
    summary.to_csv(RESULTS / "benchmark_baseline.csv", index=False)
    comparison.to_csv(RESULTS / "benchmark_episodes.csv", index=False,
                      date_format="%Y-%m-%d", float_format="%.6f")
    print(summary.to_string(index=False))
    print(comparison.loc[comparison.status_phase6.eq(PERSISTENT)
                         | comparison.status_benchmark.eq(PERSISTENT)].to_string(index=False))


if __name__ == "__main__":
    main()
