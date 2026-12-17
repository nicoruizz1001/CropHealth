import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import train_isolation_forest as training
from src.benchmark import assign_splits
from src.features import FEATURE_SETS, KEYS, OPTIONAL, add_history
from src.train_isolation_forest import anomaly_scores, development_rows, fit_model


def sample():
    dates = pd.date_range("2025-06-01", periods=6, freq="10D")
    plan = {
        "development_fields": ["a", "b", "c"],
        "reserved_fields": ["d"],
        "active_periods": [
            {"start": str(day.date()), "development_split": split}
            for day, split in zip(dates, ["train"] * 4 + ["validation", "time_test"])
        ],
    }
    rows = pd.MultiIndex.from_product([list("abcd"), dates], names=KEYS).to_frame(index=False)
    rows = assign_splits(rows, plan)
    rows["season_day"] = (rows.period_start - dates[0]).dt.days
    rows["anomaly"] = np.linspace(-0.1, 0.1, len(rows)) ** 2
    rows["ndvi_median"] = 0.75 + rows.anomaly
    rows["within_field_spread"] = np.linspace(0.05, 0.2, len(rows))
    rows = rows.assign(eligible=True, season_stage="active", quality_status="ok")
    return add_history(rows, rows.set_index(KEYS).anomaly), plan


@pytest.mark.parametrize("variant", FEATURE_SETS)
def test_holdouts_do_not_affect_medians_or_trees(variant):
    rows, plan = sample()
    train, validation = development_rows(rows, plan)
    assert len(train) == 12 and len(validation) == 3
    assert train[OPTIONAL].isna().any().all()
    settings = {"n_estimators": 10, "n_jobs": 1}
    model = fit_model(train, variant, settings, 42)
    changed = rows.copy()
    changed.loc[changed.split.ne("train"), FEATURE_SETS[variant]] = 1000.0
    other, _ = development_rows(changed.sample(frac=1, random_state=7), plan)
    refit = fit_model(other, variant, settings, 42)
    for pipeline in (model, refit):
        medians = pipeline.named_steps["preprocess"].named_transformers_["history"].statistics_
        np.testing.assert_allclose(medians, train[OPTIONAL].median())
    for a, b in zip(model.named_steps["forest"].estimators_, refit.named_steps["forest"].estimators_):
        np.testing.assert_array_equal(a.tree_.threshold, b.tree_.threshold)
        np.testing.assert_array_equal(a.tree_.feature, b.tree_.feature)
    # Changing a later observation cannot affect earlier features or fixed-model scores.
    rows.loc[rows.split.eq("time_test"), "anomaly"] = -0.7
    recomputed = add_history(rows, rows.set_index(KEYS).anomaly)
    _, earlier = development_rows(recomputed, plan)
    np.testing.assert_array_equal(anomaly_scores(model, validation, variant),
                                  anomaly_scores(model, earlier, variant))


def test_rejects_missing_essentials_and_skips_ineligible_rows():
    rows, plan = sample()
    rows.loc[0, "ndvi_median"] = np.nan
    rows.loc[1, "within_field_spread"] = np.inf
    rows.loc[2, "eligible"] = False
    rows.loc[4, "anomaly"] = np.nan
    train, validation = development_rows(rows, plan)
    assert len(train) == 9 and len(validation) == 2
    with pytest.raises(ValueError, match="median"):
        fit_model(train.assign(anomaly_change=np.nan), "relative", {}, 42)


def test_refuses_injections_and_reserved_fields_relabelled_as_training():
    rows, plan = sample()
    with pytest.raises(ValueError, match="original"):
        development_rows(rows.assign(event_id="synthetic"), plan)
    rows.loc[rows.field_id.eq("d"), ["split", "reserved_field"]] = ["train", False]
    with pytest.raises(ValueError, match="saved"):
        development_rows(rows, plan)


@pytest.mark.parametrize("variant", FEATURE_SETS)
def test_scoring_rejects_entire_invalid_batch_but_allows_missing_history(variant):
    rows, plan = sample()
    train, validation = development_rows(rows, plan)
    model = fit_model(train, variant, {"n_estimators": 5}, 42)
    paired = validation.drop(columns=["quality_status", "season_stage"]).assign(event_id="copy")
    paired[OPTIONAL] = np.nan
    assert np.isfinite(anomaly_scores(model, paired, variant)).all()
    for column, value in [("eligible", False), ("anomaly", np.nan), ("season_day", np.inf),
                          ("within_field_spread", -np.inf), ("ndvi_median", np.nan),
                          ("quality_status", "insufficient peers"), ("season_stage", "late")]:
        invalid = validation.astype({"season_day": float})
        invalid.loc[invalid.index[1], column] = value
        with pytest.raises(ValueError, match="Cannot score"):
            anomaly_scores(model, invalid, variant)
    with pytest.raises(ValueError, match="eligible"):
        anomaly_scores(model, paired.drop(columns="eligible"), variant)
    with pytest.raises(ValueError, match="Cannot score"):
        anomaly_scores(model, paired.assign(eligible=pd.NA), variant)


@pytest.mark.parametrize("changed", ["features", "schema", "model", "settings", "code"])
def test_model_loader_checks_artifacts_before_deserialization(tmp_path, monkeypatch, changed):
    monkeypatch.setattr(training, "PROCESSED", tmp_path)
    monkeypatch.setattr(training, "RESULTS", tmp_path)
    monkeypatch.setattr(training, "feature_key", lambda plan, season: "key")
    monkeypatch.setattr(training.joblib, "load", lambda path: pytest.fail("Read stale model"))
    directory = tmp_path / "benchmark"
    directory.mkdir()
    features = directory / "features.parquet"
    model = directory / "isolation_forest.joblib"
    rows, plan = sample()
    plan["seed"] = 42
    rows.attrs["feature_key"] = "key"
    rows.to_parquet(features)
    model.write_bytes(b"test")
    schema = {"feature_key": "key", "feature_sets": FEATURE_SETS, "optional": OPTIONAL,
              "features_sha256": training.sha256(features)}
    (tmp_path / "feature_schema.json").write_text(json.dumps(schema))
    config = {"schema": schema, "settings": {"random_state": 42},
              "model_sha256": training.sha256(model),
              "training_code_sha256": training.code_version([Path(training.__file__)])}
    if changed == "features":
        features.write_bytes(b"changed")
    elif changed == "schema":
        config["schema"]["features_sha256"] = "another training dataset"
    elif changed == "model":
        model.write_bytes(b"changed")
    elif changed == "settings":
        config["settings"]["random_state"] = 99
    else:
        config["training_code_sha256"] = "old"
    (tmp_path / "isolation_forest.json").write_text(json.dumps(config))
    with pytest.raises(SystemExit, match="Stale"):
        training.load_models({"season": {}, "isolation_forest": {}}, plan)
