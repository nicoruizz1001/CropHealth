"""Phase 8.7. Put the frozen v1 and exploratory v2 results side by side and list changed alerts."""

import pandas as pd

from src.anomaly_report import load_alerts
from src.features import KEYS
from src.field_selection import PROCESSED, RESULTS, ROOT, read_project
from src.table_io import write

V1_RATES = {"flagged_rate": "flagged_rate", "injected_warning_rate": "warning_rate",
            "net_new_warning_rate": "net_new_rate", "injected_persistence_rate": "persistence_rate"}


def evaluation_table(v1, v2):
    """Keep the two designs in separate rows. Their events and denominators differ."""
    limits = {old + end: new + end for old, new in V1_RATES.items() for end in ("", "_ci_low", "_ci_high")}
    first = v1.rename(columns={**limits, "flagged_field_periods": "reviews", "split": "scope",
                               "eligible_field_periods": "eligible", "eligible_events": "events"})
    first = first.assign(benchmark="v1", status="frozen holdout, cutoffs from validation", budget=float("nan"))
    second = v2.rename(columns={"selection": "scope"}).assign(benchmark="v2", status="exploratory block cross-validation")
    columns = ["benchmark", "status", "scope", "budget", "method", "reviews", "eligible", "events", *limits.values()]
    return pd.concat([first[columns], second[columns]], ignore_index=True)


def alert_changes(before, after, ranks):
    """List every active field period whose alert status differs between the two versions."""
    columns = ["ndvi_median", "anomaly", "robust_z", "alert_status"]
    merged = before.set_index(KEYS)[columns + ["season_stage"]].merge(
        after.set_index(KEYS)[columns], left_index=True, right_index=True, suffixes=("_v1", "_v2"),
        validate="one_to_one")
    changed = merged[merged.season_stage.eq("active") & merged.alert_status_v1.ne(merged.alert_status_v2)]
    return changed.drop(columns="season_stage").reset_index().merge(ranks, on="field_id", validate="many_to_one")


def main():
    v1, v2 = pd.read_csv(ROOT / "results/evaluation_holdouts.csv"), pd.read_csv(RESULTS / "block_comparison.csv")
    write(evaluation_table(v1, v2), RESULTS / "evaluation.csv")
    after = load_alerts(read_project())
    snapshot = PROCESSED / "benchmark_v1/inputs/field_alerts.parquet"
    if not snapshot.exists():
        print("No local v1 alert snapshot. Kept the existing alert_changes.csv.")
        return
    ranks = pd.read_parquet(PROCESSED / "fields.parquet", columns=["field_id", "sample_rank"])
    changes = alert_changes(pd.read_parquet(snapshot), after, ranks)
    write(changes, RESULTS / "alert_changes.csv")
    print(f"{len(changes)} alert changes between v1 and v2")


if __name__ == "__main__":
    main()
