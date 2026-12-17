"""Fit and persist both Phase 7 Isolation Forest pipelines on original training rows."""

import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.benchmark import assign_splits
from src.benchmark_baseline import load_benchmark
from src.benchmark_injection import write
from src.download_imagery import sha256
from src.features import FEATURE_SETS, KEYS, OPTIONAL, feature_key, model_inputs
from src.field_selection import PROCESSED, RESULTS, read_project
from src.process_ndvi import code_version

REQUIRED = [name for name in FEATURE_SETS["augmented"] if name not in OPTIONAL]


def load_features(project, plan):
    path = PROCESSED / "benchmark/features.parquet"
    schema_path = RESULTS / "feature_schema.json"
    if not path.exists() or not schema_path.exists():
        raise SystemExit("Missing features. Run python -m src.features.")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    key = feature_key(plan, project["season"])
    if (schema.get("feature_key") != key or schema.get("feature_sets") != FEATURE_SETS
            or schema.get("optional") != OPTIONAL or schema.get("features_sha256") != sha256(path)):
        raise SystemExit("Stale feature schema or measurements. Run python -m src.features.")
    rows = pd.read_parquet(path)
    if rows.attrs.get("feature_key") != key:
        raise SystemExit("Mismatched feature metadata. Run python -m src.features.")
    return rows, schema


def load_models(project, plan):
    """Verify the current features and training run before opening the local joblib file."""
    rows, schema = load_features(project, plan)
    path = PROCESSED / "benchmark/isolation_forest.joblib"
    config_path = RESULTS / "isolation_forest.json"
    if not path.is_file() or not config_path.is_file():
        raise SystemExit("Missing models. Run python -m src.train_isolation_forest.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config.get("schema") != schema
            or config.get("settings") != dict(project["isolation_forest"], random_state=plan["seed"])
            or config.get("training_code_sha256") != code_version([Path(__file__)])
            or config.get("model_sha256") != sha256(path)):
        raise SystemExit("Stale or mismatched models. Run python -m src.train_isolation_forest.")
    return joblib.load(path), rows


def valid_inputs(rows):
    """Use the same measurement requirements for both pipelines and synthetic targets."""
    missing = {"eligible", *REQUIRED} - set(rows)
    if missing:
        raise ValueError(f"Missing scoring columns: {sorted(missing)}")
    values = rows[REQUIRED].to_numpy(dtype=float, na_value=np.nan)
    valid = rows.eligible.eq(True).fillna(False) & np.isfinite(values).all(axis=1)
    # Paired target rows carry eligibility but omit the original status columns.
    if "season_stage" in rows:
        valid &= rows.season_stage.eq("active").fillna(False)
    if "quality_status" in rows:
        valid &= rows.quality_status.eq("ok").fillna(False)
    return valid


def development_rows(rows, plan):
    """Verify saved assignments before selecting original active training and validation data."""
    if {"event_id", "version", "magnitude"} & set(rows) or rows.duplicated(KEYS).any():
        raise ValueError("Expected unique original field periods without injections.")
    labels = ["split", "reserved_field"]
    if not rows[labels].equals(assign_splits(rows, plan)[labels]):
        raise ValueError("Feature rows disagree with the saved field or time splits.")
    usable = valid_inputs(rows) & ~rows.reserved_field
    parts = []
    for split in ("train", "validation"):
        part = rows[usable & rows.split.eq(split)].sort_values(KEYS)
        if part.empty:
            raise ValueError(f"No eligible {split} rows.")
        parts.append(part)
    return tuple(parts)


def fit_model(train, variant, settings, seed):
    """Pass essential values through and learn only the optional medians."""
    if (not train.split.eq("train").all() or train.reserved_field.any()
            or not valid_inputs(train).all() or "event_id" in train):
        raise ValueError("Only eligible original training rows may be fitted.")
    inputs = model_inputs(train, variant)
    if inputs[OPTIONAL].isna().all().any():
        raise ValueError("Cannot learn a median without observed training values.")
    preprocess = ColumnTransformer(
        [("history", SimpleImputer(strategy="median"), OPTIONAL)],
        remainder="passthrough", verbose_feature_names_out=False,
    )
    model = Pipeline([("preprocess", preprocess),
                      ("forest", IsolationForest(random_state=seed, **settings))])
    return model.fit(inputs)


def anomaly_scores(model, rows, variant):
    """Larger scores mean more unusual observations. Direction is assessed in step 7.8."""
    if not valid_inputs(rows).all():
        raise ValueError("Cannot score ineligible rows or non-finite essential measurements.")
    return -model.score_samples(model_inputs(rows, variant))


def validation_summary(scores):
    rows = []
    for variant in FEATURE_SETS:
        for date, group in scores.groupby("period_start"):
            values = group[variant]
            rows.append(dict(variant=variant, period_start=date, rows=len(values),
                             median=values.median(), p90=values.quantile(0.90), maximum=values.max()))
    return pd.DataFrame(rows)


def history_summary(scores):
    """Expose score shifts after gaps, keeping acquisition periods separate."""
    return (scores.melt(id_vars=["period_start", "history_complete"], value_vars=list(FEATURE_SETS),
                        var_name="variant", value_name="score")
            .groupby(["variant", "period_start", "history_complete"]).score
            .agg(rows="size", median="median", mean="mean").reset_index())


def main():
    project = read_project()
    plan, _ = load_benchmark(project)
    rows, schema = load_features(project, plan)
    train, validation = development_rows(rows, plan)
    settings = project["isolation_forest"]
    seed = plan["seed"]
    output = PROCESSED / "benchmark"
    models = {}
    scores = validation[KEYS].copy()
    scores["history_complete"] = validation[OPTIONAL].notna().all(axis=1)
    details = {}
    for variant in FEATURE_SETS:
        start = perf_counter()
        model = fit_model(train, variant, settings, seed)
        print(f"{variant}: fitted {len(train)} rows in {perf_counter() - start:.3f} s")
        models[variant] = model
        scores[variant] = anomaly_scores(model, validation, variant)
        preprocess = model.named_steps["preprocess"]
        details[variant] = {
            "transformed_columns": preprocess.get_feature_names_out().tolist(),
            "history_medians": dict(zip(OPTIONAL, preprocess.named_transformers_["history"].statistics_)),
            "samples_per_tree": model.named_steps["forest"].max_samples_,
        }

    path = output / "isolation_forest.joblib"
    tmp = path.with_suffix(".joblib.tmp")
    joblib.dump(models, tmp, compress=3)
    restored = joblib.load(tmp)
    for variant, model in restored.items():
        np.testing.assert_array_equal(anomaly_scores(model, validation, variant), scores[variant])
    tmp.replace(path)

    config = {
        "schema": schema, "settings": dict(settings, random_state=seed),
        "training": {"rows": len(train), "fields": train.field_id.nunique(),
                     "first_period": str(train.period_start.min().date()),
                     "last_period_end": str(train.period_end.max().date()),
                     "optional_missing": train[OPTIONAL].isna().sum().to_dict()},
        "missingness": {"reject_missing_or_nonfinite": REQUIRED, "training_median": OPTIONAL},
        "variants": details, "score": "-score_samples", "alert_threshold": None,
        "model_sha256": sha256(path), "training_code_sha256": code_version([Path(__file__)]),
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "joblib", "scikit-learn")}},
    }
    (RESULTS / "isolation_forest.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = validation_summary(scores)
    write(summary, RESULTS / "isolation_forest_validation.csv")
    write(history_summary(scores), RESULTS / "isolation_forest_history.csv")
    print(summary.to_string(index=False))
    print(f"Reload verified for both models on {len(validation)} validation rows.")


if __name__ == "__main__":
    main()
