"""Prepare the Phase 7 period-end data and fixed field/time splits offline."""

import json

import numpy as np
import pandas as pd

from src.anomaly_detection import TEN_DAYS, season_stage
from src.download_imagery import sha256
from src.field_aggregation import composites, flag_temporal_dips, load_tables
from src.field_selection import PROCESSED, RESULTS, read_project

TIME_SPLITS = ("train", "validation", "time_test")


def period_end_observations(observations, season, thresholds):
    """Recompute dip flags using only acquisitions available at each period close."""
    data = observations.drop(columns="temporal_dip", errors="ignore").reset_index(drop=True)
    dates = pd.to_datetime(data.acquisition_date).dt.normalize()
    data["acquisition_date"] = dates
    data["temporal_dip"] = False
    lookback = pd.Timedelta(days=thresholds["temporal_dip_window_days"])
    end = pd.Timestamp(season["end"])
    for start in pd.date_range(season["start"], end, freq=TEN_DAYS):
        cutoff = min(start + TEN_DAYS - pd.Timedelta(days=1), end)
        # A prior passing neighbour may be in the previous period. Never revise it.
        history = data.loc[dates.between(start - lookback, cutoff)]
        flags = flag_temporal_dips(history, thresholds)
        current = dates.between(start, cutoff)
        data.loc[current, "temporal_dip"] = flags.loc[data.index[current]]
    return data


def split_plan(field_ids, periods, settings, seed):
    """Choose fields and dates without consulting NDVI, alerts or missingness."""
    ids = sorted(field_ids)
    n = round(len(ids) * settings["reserved_field_fraction"])
    if not 0 < n < len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Expected unique fields and two nonempty field groups.")
    reserved = set(np.random.default_rng(seed).choice(ids, n, replace=False).tolist())
    sizes = settings["active_periods"]
    periods = periods.sort_values("period_start")
    if (any(sizes[s] <= 0 for s in TIME_SPLITS)
            or sum(sizes[s] for s in TIME_SPLITS) != len(periods)
            or not periods.period_start.diff().iloc[1:].eq(TEN_DAYS).all()):
        raise ValueError("Split sizes must cover all consecutive active periods exactly.")
    labels = np.repeat(TIME_SPLITS, [sizes[s] for s in TIME_SPLITS])
    return {
        "seed": seed,
        "development_fields": sorted(set(ids) - reserved),
        "reserved_fields": sorted(reserved),
        "active_periods": [
            {"start": str(row.period_start.date()), "end": str(row.period_end.date()),
             "development_split": str(label)}
            for row, label in zip(periods.itertuples(), labels, strict=True)
        ],
        "decline_magnitudes": settings["decline_magnitudes"],
        "durations_periods": settings["durations_periods"],
    }


def assign_splits(series, plan):
    """Retain off-season context without making it an experiment target."""
    development, reserved = set(plan["development_fields"]), set(plan["reserved_fields"])
    if development & reserved or set(series.field_id) != development | reserved:
        raise ValueError("Field inventory does not match the split plan.")
    data = series.copy()
    mapping = {pd.Timestamp(p["start"]): p["development_split"] for p in plan["active_periods"]}
    data["split"] = data.period_start.map(mapping).fillna("context")
    data["reserved_field"] = data.field_id.isin(plan["reserved_fields"])
    data.loc[data.reserved_field & data.period_start.isin(mapping), "split"] = "field_test"
    return data


def split_counts(series, durations):
    """Count candidate windows, allowing overlap but never crossing gaps or splits."""
    rows = []
    for split in (*TIME_SPLITS, "field_test"):
        block = series[series.split.eq(split)]
        grid = block.pivot(index="period_start", columns="field_id", values="ndvi_median")
        grid = grid.reindex(pd.date_range(grid.index.min(), grid.index.max(), freq=TEN_DAYS))
        measured = grid.notna()
        row = {"split": split, "fields": len(grid.columns), "periods": len(grid),
               "rows": grid.size, "measured": int(measured.sum().sum())}
        for duration in durations:
            complete = measured.rolling(duration).sum().eq(duration)
            row[f"windows_{duration}"] = int(complete.sum().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    project = read_project()
    settings = project["benchmark"]
    season = project["season"]
    thresholds = project["thresholds"]
    paths = [PROCESSED / name for name in ("fields.parquet", "field_observations.parquet")]
    hashes = {path.name: sha256(path) for path in paths}
    fields = pd.read_parquet(paths[0])
    raw, _ = load_tables(project, PROCESSED)
    if (set(fields.field_id) != set(raw.field_id)
            or not fields.crop_class.eq(project["crop"]["cdl_class"]).all()
            or not raw.groupby("acquisition_date").field_id.nunique().eq(len(fields)).all()):
        raise ValueError("Expected a complete field inventory for each acquisition.")
    passed = (raw.valid_fraction.ge(thresholds["minimum_valid_pixel_coverage"])
              & raw.valid_pixels.ge(thresholds["minimum_valid_pixels"]) & ~raw.haze)
    if not passed.equals(raw.quality_pass) or not np.isfinite(raw.loc[passed, "ndvi_median"]).all():
        raise ValueError("Inconsistent observation quality. Rerun src.field_aggregation.")

    observations = period_end_observations(raw, season, thresholds)
    series = composites(observations, **season)
    series["season_stage"] = season_stage(series, project["anomaly_detection"])
    periods = series.loc[series.season_stage.eq("active"), ["period_start", "period_end"]]
    plan = split_plan(fields.field_id, periods.drop_duplicates(), settings, project["random_seed"])
    series = assign_splits(series, plan)
    counts = split_counts(series, plan["durations_periods"])
    plan["input_sha256"] = hashes
    plan["baseline_rules"] = project["anomaly_detection"]
    plan["quality_thresholds"] = {k: thresholds[k] for k in (
        "minimum_valid_pixel_coverage", "minimum_valid_pixels",
        "temporal_dip_drop", "temporal_dip_window_days", "haze_excess_max", "haze_reference_ceiling")}
    plan["dip_policy"] = "confirmed_by_period_end"
    output = PROCESSED / "benchmark"
    output.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    observations.to_parquet(output / "field_observations.parquet", index=False)
    series.to_parquet(output / "field_timeseries.parquet", index=False)
    plan["series_sha256"] = sha256(output / "field_timeseries.parquet")
    (RESULTS / "benchmark_splits.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    counts.to_csv(RESULTS / "benchmark_counts.csv", index=False)
    print(counts.to_string(index=False))
    print(f"{observations.temporal_dip.sum()} dips confirmed by period end")


if __name__ == "__main__":
    main()
