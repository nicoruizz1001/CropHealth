"""Phase 9.4-9.6. Forecast each field's next ten-day NDVI and test whether that helps.

Every input is known when the current period ends. Tuning uses 2024 only, and 2025 is scored once.
"""

import itertools
import json

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src import block_benchmark as bb
from src.anomaly_detection import TEN_DAYS
from src.field_selection import MAIN_SEASON, read_project
from src.season_comparison import (BUDGET, OUTPUT, SEASONS, benchmark_inputs, compare, equal_limits,
                                   season_project, season_root)
from src.table_io import write

FEATURES = ["last_ndvi", "periods_since_last", "ndvi_lag1", "ndvi_lag2", "change", "mean3", "std3",
            "peer_median", "gap_to_peers", "target_day", "baseline_now", "baseline_next", "baseline_change"]
BASELINES = {"last_valid": "last_ndvi", "seasonal_median": "baseline_next", "last_plus_usual_change": "usual_change"}
GRID = [dict(target=t, max_depth=d, min_child_weight=w, objective=o) for t, d, w, o in itertools.product(
    ("level", "change"), (2, 3, 4), (5, 20), ("reg:squarederror", "reg:absoluteerror"))]


def season_grid(year):
    """Field by period NDVI, using composites as they stood when each period ended."""
    series = pd.read_parquet(season_root(year) / "data/processed/benchmark/field_timeseries.parquet")
    period = (series.period_start - pd.Timestamp(season_project(year)["season"]["start"])) // TEN_DAYS
    return series.assign(period=period).pivot(index="field_id", columns="period", values="ndvi_median")


def peer_medians(grid):
    """Median of the other fields in each period."""
    values = grid.to_numpy(dtype=float)
    result = np.full_like(values, np.nan)
    for i in range(len(values)):
        others = np.delete(values, i, axis=0)
        known = np.isfinite(others).any(axis=0)
        result[i, known] = np.nanmedian(others[:, known], axis=0)
    return result


def seasonal_baseline(grids, year):
    """Median over earlier seasons' field medians. All missing when there are none."""
    past = [grids[y].median().to_numpy() for y in grids if y < year]
    if not past:
        return np.full(grids[year].shape[1], np.nan)
    stacked = np.array(past)
    result = np.full(stacked.shape[1], np.nan)
    known = np.isfinite(stacked).any(axis=0)
    result[known] = np.nanmedian(stacked[:, known], axis=0)
    return result


def make_features(values, peers, baseline):
    """One row per series and target period, from values up to the period before the target."""
    count = values.shape[1]
    position = np.where(np.isfinite(values), np.arange(count), -1)
    last = np.maximum.accumulate(position, axis=1)
    rows = []
    for target in range(1, count):
        now = target - 1
        latest = last[:, now]
        known = latest >= 0
        value = np.where(known, values[np.arange(len(values)), np.maximum(latest, 0)], np.nan)
        window = pd.DataFrame(values[:, max(0, now - 2):now + 1])
        lag = [values[:, now - k] if now >= k else np.full(len(values), np.nan) for k in (0, 1, 2)]
        # Measure usual change from the period of the last valid value, not from a missing one.
        usual = baseline[target] - np.where(known, baseline[np.maximum(latest, 0)], np.nan)
        rows.append(pd.DataFrame({
            "series": np.arange(len(values)), "period": target, "last_ndvi": value,
            "periods_since_last": np.where(known, now - latest, np.nan), "ndvi_lag1": lag[1], "ndvi_lag2": lag[2],
            "change": lag[0] - lag[1], "mean3": window.mean(axis=1), "std3": window.std(axis=1, ddof=0),
            "peer_median": peers[:, now], "gap_to_peers": lag[0] - peers[:, now], "target_day": target * 10,
            "baseline_now": baseline[now], "baseline_next": baseline[target],
            "baseline_change": baseline[target] - baseline[now], "usual_change": value + usual}))
    return pd.concat(rows, ignore_index=True)


def season_samples(grids, year):
    grid = grids[year]
    rows = make_features(grid.to_numpy(dtype=float), peer_medians(grid), seasonal_baseline(grids, year))
    rows["observed"] = grid.to_numpy(dtype=float)[rows.series, rows.period]
    rows["field_id"] = grid.index.to_numpy()[rows.series]
    rows["season"] = year
    return rows[rows.observed.notna() & rows.last_ndvi.notna()].reset_index(drop=True)


def fit(rows, params, seed):
    settings = {k: v for k, v in params.items() if k != "target"}
    offset = rows.last_ndvi if params["target"] == "change" else 0
    model = XGBRegressor(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         random_state=seed, n_jobs=1, tree_method="hist", **settings)
    return model.fit(rows[FEATURES], rows.observed - offset)


def predict(model, rows, params):
    values = model.predict(rows[FEATURES]).astype(float)
    return values + (rows.last_ndvi.to_numpy() if params["target"] == "change" else 0)


def errors(rows, columns, by=()):
    """MAE, RMSE and sample count, optionally by season, period or field."""
    result = []
    for key, group in (rows.groupby(list(by)) if by else [((), rows)]):
        for name, column in columns.items():
            residual = group.observed - group[column]
            result.append(dict(zip(by, key)) | dict(method=name, samples=len(group), mae=residual.abs().mean(),
                                                    rmse=float(np.sqrt((residual ** 2).mean()))))
    return pd.DataFrame(result)


def error_differences(rows, blocks, seed, scopes):
    """Forecast minus baseline absolute error, resampling whole blocks of fields."""
    draws = np.random.default_rng(seed).integers(blocks.nunique(), size=(bb.RESAMPLES, blocks.nunique()))
    result = []
    for scope, mask in scopes.items():
        part = rows[mask]
        for name, column in BASELINES.items():
            gap = (part.observed - part.forecast).abs() - (part.observed - part[column]).abs()
            totals = gap.groupby(part.field_id.map(blocks)).agg(["sum", "size"]).reindex(
                sorted(blocks.unique())).fillna(0).to_numpy()
            sampled = totals[draws].sum(axis=1)
            low, high = np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975])
            result.append(dict(scope=scope, baseline=name, samples=len(part), difference=gap.mean(),
                               ci_low=low, ci_high=high))
    return pd.DataFrame(result)


def shortfall_severity(rows, grids, model, params):
    """Forecast minus observed for benchmark rows. Injected copies carry their own lowered history."""
    grid = grids[MAIN_SEASON]
    start = pd.Timestamp(season_project(MAIN_SEASON)["season"]["start"])
    injected = "event_id" in rows
    keys = ["event_id", "version"] if injected else ["field_id"]
    series = rows.drop_duplicates(keys).reset_index(drop=True)
    where = grid.index.get_indexer(series.field_id)
    values = grid.to_numpy(dtype=float)[where].copy()
    if injected:
        onset = ((series.period_start - series.offset * TEN_DAYS - start) // TEN_DAYS).to_numpy()
        for i, row in enumerate(series.itertuples()):
            if row.version == "injected":
                values[i, onset[i]:onset[i] + row.duration] -= row.magnitude
    made = make_features(values, peer_medians(grid)[where], seasonal_baseline(grids, MAIN_SEASON))
    made = made[made.last_ndvi.notna()]
    made["forecast"] = predict(model, made, params)
    order = pd.MultiIndex.from_frame(series[keys]) if injected else pd.Index(series.field_id)
    ids = pd.MultiIndex.from_frame(rows[keys]) if injected else pd.Index(rows.field_id)
    target = pd.MultiIndex.from_arrays([order.get_indexer(ids), (rows.period_start - start) // TEN_DAYS])
    forecast = made.set_index(["series", "period"]).forecast.reindex(target).to_numpy()
    return np.where(np.isfinite(forecast), forecast - rows.ndvi_median.to_numpy(), -np.inf)


def main():
    seed = read_project()["random_seed"]
    grids = {year: season_grid(year) for year in SEASONS}
    samples = {year: season_samples(grids, year) for year in SEASONS}
    early = pd.concat([samples[2022], samples[2023]], ignore_index=True)
    tuning = pd.DataFrame([params | dict(mae_2024=float(np.abs(
        samples[2024].observed - predict(fit(early, params, seed), samples[2024], params)).mean())) for params in GRID])
    best = GRID[int(tuning.mae_2024.idxmin())]
    history = pd.concat([early, samples[2024]], ignore_index=True)
    model = fit(history, best, seed)

    test = samples[MAIN_SEASON].copy()
    test["forecast"] = predict(model, test, best)
    start = pd.Timestamp(season_project(MAIN_SEASON)["season"]["start"])
    test["period_start"] = start + test.period * TEN_DAYS
    rules = read_project()["anomaly_detection"]
    middle = test.period_start + TEN_DAYS / 2
    scopes = {"whole season": pd.Series(True, index=test.index),
              "June-August": middle.between(rules["active_start"], rules["active_end"])}
    columns = {"xgboost": "forecast", **BASELINES}
    data = benchmark_inputs(MAIN_SEASON)
    differences = error_differences(test, data["blocks"], seed, scopes)
    overall = pd.concat([errors(test[mask], columns).assign(scope=name) for name, mask in scopes.items()])

    for name in ("original", "pairs"):
        data[name]["forecast_severity"] = shortfall_severity(data[name], grids, model, best)
    alerts = compare(data, {m: (f"{m}_severity", equal_limits(data["original"], f"{m}_severity"))
                            for m in ("rule", "forest", "forecast")})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = {"forecast_tuning.csv": tuning, "forecast_errors.csv": overall,
               "forecast_errors_by_period.csv": errors(test, columns, ["period_start"]),
               "forecast_errors_by_field.csv": errors(test, columns, ["field_id"]),
               "forecast_differences.csv": differences, "forecast_alerts.csv": alerts}
    for name, frame in outputs.items():
        write(frame, OUTPUT / name)
    decision = dict(parameters=best, training_samples=len(history), test_samples=len(test), budget=BUDGET,
                    adds_value=bool(differences.ci_high.lt(0).all()))
    (OUTPUT / "forecast_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(overall.round(4).to_string(index=False), differences.round(4).to_string(index=False),
          alerts.round(3).to_string(index=False), json.dumps(decision), sep="\n\n")


if __name__ == "__main__":
    main()
