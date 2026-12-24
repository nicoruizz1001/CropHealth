"""Compare each field with the other selected corn fields in its ten-day period."""

from pathlib import Path

import numpy as np
import pandas as pd

from src import field_aggregation
from src.download_imagery import request_hash, sha256
from src.field_selection import PROCESSED, RESULTS, inventory_hash, read_project
from src.process_ndvi import code_version
from src.table_io import staged_table, write

PERSISTENT = "persistent negative anomaly"
TEN_DAYS = pd.Timedelta(days=10)


def alert_key(project, processed):
    """Bind scores to detection logic, settings, inventory and Phase 5 tables."""
    inputs = ("fields.parquet", "field_timeseries.parquet",
              "field_observations.parquet")
    return request_hash({
        "code": code_version([Path(__file__), Path(field_aggregation.__file__)]),
        "inventory": inventory_hash(processed / "fields.gpkg"),
        "settings": {name: project[name] for name in
                     ("anomaly_detection", "thresholds", "crop", "season")},
        "files": {name: sha256(processed / name) for name in inputs},
    })


def peer_stats(values, rules, reference_mask=None):
    """Score every target against measured reference fields in the same period."""
    eligible = np.isfinite(values)
    if reference_mask is not None:
        eligible &= reference_mask
    indices = np.flatnonzero(eligible)
    rows = []
    for i, value in enumerate(values):
        peers = values[indices[indices != i]]
        median = mad = anomaly = z = np.nan
        if len(peers) >= rules["minimum_peers"]:
            median = np.median(peers)
            mad = np.median(np.abs(peers - median))
            anomaly = value - median
            if mad > rules["mad_floor"]:
                z = 0.67449 * anomaly / mad
        if np.isnan(value):
            quality = "missing observation"
        elif np.isnan(median):
            quality = "insufficient peers"
        elif np.isnan(z):
            quality = "unstable MAD"
        else:
            quality = "ok"
        rows.append((len(peers), median, mad, anomaly, z, quality))
    return rows


def season_stage(data, rules):
    """Assign whole composites by the midpoint of their inclusive date range."""
    start, end = pd.Timestamp(rules["active_start"]), pd.Timestamp(rules["active_end"])
    mid = data.period_start + (data.period_end - data.period_start) / 2
    return np.select([mid < start, mid >= end + pd.Timedelta(days=1)],
                     ["early", "late"], default="active")


def detect(series, rules, *, reference_fields=None):
    """Keep all periods and break alert streaks at every gap or ineligible row."""
    start, end = pd.Timestamp(rules["active_start"]), pd.Timestamp(rules["active_end"])
    if (start > end or rules["minimum_peers"] < 1 or rules["mad_floor"] < 0
            or rules["persistent_periods"] < 2):
        raise ValueError("Invalid anomaly detection settings.")
    keys = ["field_id", "period_start"]
    data = series.copy()
    for column in ("period_start", "period_end"):
        data[column] = pd.to_datetime(data[column])
    if (data.empty or data[keys + ["period_end"]].isna().any().any()
            or data.duplicated(keys).any()):
        raise ValueError("Expected unique, non-null field/period keys and period ends.")
    if (data.groupby("period_start").period_end.nunique() != 1).any():
        raise ValueError("Fields must share the same period boundaries.")
    if (data.ndvi_median.dropna().abs() > 1).any():
        raise ValueError("NDVI must be within [-1, 1].")
    data = data.sort_values(["period_start", "field_id"]).reset_index(drop=True)
    stats = []
    for _, group in data.groupby("period_start", sort=False):
        mask = None if reference_fields is None else group.field_id.isin(reference_fields).to_numpy()
        stats.extend(peer_stats(group.ndvi_median.to_numpy(dtype=float), rules, mask))
    columns = ["peer_count", "peer_median", "mad", "anomaly", "robust_z", "quality_status"]
    data[columns] = pd.DataFrame(stats, columns=columns)
    data["season_stage"] = season_stage(data, rules)
    data["below_thresholds"] = ((data.anomaly <= rules["anomaly_threshold"])
                                & (data.robust_z <= rules["robust_z_threshold"]))
    data = data.sort_values(keys).reset_index(drop=True)
    active = data.season_stage == "active"
    hit = active & data.below_thresholds
    consecutive = data.groupby("field_id").period_start.diff().eq(TEN_DAYS)
    if "split" in data:
        # A warning in training or validation cannot start a held-out episode.
        consecutive &= data.split.eq(data.split.shift())
    # Start a new run after a miss, a missing period, or a change of field.
    runs = (~consecutive | ~hit.shift(fill_value=False)).cumsum()
    data["persistence"] = hit.groupby(runs).cumsum().where(hit, 0)
    data["alert_status"] = np.select(
        [data.quality_status != "ok", ~active,
         data.persistence >= rules["persistent_periods"], hit],
        ["insufficient data", "outside window", PERSISTENT, "watch"], default="normal"
    )
    return data


def add_evidence(alerts):
    """Report the images behind each streak so far, and whether a watch could be followed up.

    Two ten-day periods can rest on images only days apart. A watch is not assessable when the
    next period is outside the active window or has no scorable measurement.
    """
    data = alerts.sort_values(["field_id", "period_start"]).reset_index(drop=True)
    hits = data[data.persistence > 0]
    streak = hits.groupby(hits.persistence.eq(1).cumsum())
    data["evidence_start"] = streak.first_image.cummin()
    data["evidence_end"] = hits.last_image
    data["image_span_days"] = (data.evidence_end - data.evidence_start).dt.days
    data["image_count"] = streak.valid_observations.cumsum()
    scorable = data.season_stage.eq("active") & data.quality_status.eq("ok")
    adjacent = data.groupby("field_id").period_start.diff().eq(TEN_DAYS)
    followed = (scorable & adjacent).shift(-1, fill_value=False)
    data["persistence_check"] = np.select(
        [data.alert_status.eq(PERSISTENT), data.alert_status.eq("watch") & followed,
         data.alert_status.eq("watch")], ["confirmed", "assessed", "not assessable"], default=None)
    return data


def rank_episodes(alerts):
    """Rank complete streaks, including the watch that began each persistent event."""
    hits = alerts.loc[alerts.persistence > 0].sort_values(["field_id", "period_start"])
    evidence = ("evidence_start", "evidence_end", "image_span_days", "image_count", "persistence_check")
    episodes = hits.groupby(hits.persistence.eq(1).cumsum()).agg(
        field_id=("field_id", "first"), period_start=("period_start", "first"),
        period_end=("period_end", "last"), periods=("persistence", "max"),
        status=("alert_status", "last"), worst_anomaly=("anomaly", "min"),
        cumulative_deficit=("anomaly", "sum"),
        **{name: (name, "last") for name in evidence if name in hits},
    )
    episodes["cumulative_deficit"] *= -1
    episodes = episodes.assign(persistent=episodes.status.eq(PERSISTENT)).sort_values(
        ["persistent", "cumulative_deficit", "periods", "field_id", "period_start"],
        ascending=[False, False, False, True, True],
    ).drop(columns="persistent").reset_index(drop=True)
    episodes.insert(0, "rank", episodes.index + 1)
    return episodes


def main():
    project = read_project()
    _, series = field_aggregation.load_tables(project, PROCESSED)
    key = alert_key(project, PROCESSED)
    fields = pd.read_parquet(PROCESSED / "fields.parquet")
    if (not fields.crop_class.eq(project["crop"]["cdl_class"]).all()
            or set(fields.field_id) != set(series.field_id)):
        raise ValueError("Expected the selected corn inventory and matching time series.")
    alerts = add_evidence(detect(series, project["anomaly_detection"]))
    episodes = rank_episodes(alerts).merge(fields[["field_id", "sample_rank"]],
                                            on="field_id", validate="many_to_one")
    # PyArrow persists DataFrame attributes in the Parquet metadata.
    alerts.attrs["alert_key"] = key
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Publish the key-bearing Parquet last, only after the CSV replacement succeeds.
    with staged_table(alerts, PROCESSED / "field_alerts.parquet"):
        write(episodes, RESULTS / "ranked_alerts.csv")
    print(pd.crosstab(alerts.season_stage, alerts.alert_status).to_string())
    print(f"{len(episodes)} episodes, {episodes.status.eq(PERSISTENT).sum()} persistent")


if __name__ == "__main__":
    main()
