"""Phase 8.4. Compare original field periods and run separate validation-only checks."""

import numpy as np
import pandas as pd

from src.anomaly_detection import PERSISTENT
from src.benchmark_injection import METHOD
from src.download_imagery import request_hash, sha256
from src.evaluate_holdouts import publish
from src.field_selection import PROCESSED, RESULTS, inventory_hash, read_project
from src.score_isolation_forest import TESTS
from src.validate_benchmark import validate
from src.validation_sensitivity import sensitivity


REPORTS = ("evaluation_workload.csv", "evaluation_overlap.csv", "evaluation_cases.csv",
           "validation_sensitivity.csv", "validation_operating_curve.csv")


def compare(scores, variant):
    """One review per qualifying field period. Never count injected copies here."""
    keys = ["split", "field_id", "period_start"]
    if ("event_id" in scores or set(scores.split) != set(TESTS)
            or set(scores.method) != {METHOD, variant} or scores.duplicated(keys + ["method"]).any()):
        raise ValueError("Expected unique original holdout field periods for both methods.")
    rule = scores[scores.method.eq(METHOD)].set_index(keys).sort_index()
    forest = scores[scores.method.eq(variant)].set_index(keys).sort_index()
    if not rule[["eligible", "period_end"]].equals(forest[["eligible", "period_end"]]):
        raise ValueError("Different field periods or eligibility across methods.")
    if (scores.qualifying & ~scores.eligible).any() or not np.isfinite(
            scores.loc[scores.eligible, "anomaly_score"]).all():
        raise ValueError("Invalid alert or missing eligible score.")

    cases = rule[["period_end", "eligible", "quality_status", "ndvi_median", "anomaly",
                  "robust_z", "anomaly_change", "direction", "history_complete"]].copy()
    cases["agreement"] = np.select(
        [~rule.eligible, rule.qualifying & forest.qualifying, rule.qualifying, forest.qualifying],
        ["unavailable", "both", "rule_only", "forest_only"], default="neither")
    for label, rows in (("rule", rule), ("forest", forest)):
        cases[f"{label}_score"] = rows.anomaly_score
        cases[f"{label}_status"] = rows.alert_status
    cases = cases.reset_index()

    workload, overlap = [], []
    for split in TESTS:
        block = cases[cases.split.eq(split)]
        counts = block.agreement.value_counts()
        both = counts.get("both", 0)
        union = both + counts.get("rule_only", 0) + counts.get("forest_only", 0)
        overlap.append(dict(split=split, eligible=block.eligible.sum(), unavailable=(~block.eligible).sum(),
                            neither=counts.get("neither", 0), both=both,
                            rule_only=counts.get("rule_only", 0), forest_only=counts.get("forest_only", 0),
                            union=union, jaccard=both / union if union else np.nan))
        for method in (METHOD, variant):
            eligible = scores[scores.split.eq(split) & scores.method.eq(method) & scores.eligible]
            flagged = eligible[eligible.qualifying]
            values = eligible.anomaly_score
            workload.append(dict(
                split=split, method=method, eligible=len(eligible), reviews=len(flagged),
                review_rate=eligible.qualifying.mean(), fields_reviewed=flagged.field_id.nunique(),
                watches=flagged.alert_status.eq("watch").sum(),
                persistent=flagged.alert_status.eq(PERSISTENT).sum(),
                minimum=values.min(), p10=values.quantile(0.10), median=values.median(),
                p90=values.quantile(0.90), p95=values.quantile(0.95), maximum=values.max()))
    return pd.DataFrame(workload), pd.DataFrame(overlap), cases


def main():
    project = read_project()
    plan, _, scores, _ = validate()
    checks, decision, curve = sensitivity(project, plan, include_curve=True)
    if request_hash(decision) != scores.attrs["decision_key"]:
        raise SystemExit("Frozen decision changed during comparison.")
    workload, overlap, cases = compare(scores, decision["variant"])
    inventory = PROCESSED / "fields.parquet"
    ranks = pd.read_parquet(inventory, columns=["field_id", "sample_rank"])
    cases = cases.join(ranks.set_index("field_id"), on="field_id", validate="many_to_one")
    provenance = dict(decision_key=request_hash(decision), feature_key=decision["feature_key"],
                      model_sha256=decision["model_sha256"], fields_sha256=sha256(inventory),
                      geometry_sha256=inventory_hash(PROCESSED / "fields.gpkg"), sensitivity_split="validation")
    publish((workload, overlap, cases, checks, curve), provenance, RESULTS, reports=REPORTS,
            marker="comparison_manifest.json")
    print(workload.to_string(index=False))
    print(overlap.to_string(index=False))
    print(f"Published {len(checks)} validation comparisons and {len(curve)} operating points.")


if __name__ == "__main__":
    main()
