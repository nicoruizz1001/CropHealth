"""Phase 11. Write the small sample tables, the scene list and the case study figure."""

import json

import geopandas as gpd
import matplotlib.dates as mdates
import pandas as pd
from matplotlib import pyplot as plt

from src.anomaly_detection import PERSISTENT
from src.anomaly_report import (AMBER, CREDIT, INK, RED, load_alerts, review_panel, save,
                                verify_review_inputs)
from src.download_imagery import load_manifest
from src.field_aggregation import load_tables
from src.field_selection import PROCESSED, RESULTS, ROOT, read_project
from src.process_ndvi import SUMMARY
from src.table_io import write

SAMPLE = ROOT / "data/sample"


def scene_list(manifest):
    """One row per downloaded acquisition, enough to find and verify the same products."""
    rows = [dict(date=day, product_id=";".join(entry["product_ids"]), sensing_time=entry["sensing_time"],
                 platform=entry["platform"], relative_orbit=entry["relative_orbit"],
                 scene_cloud_cover=entry["scene_cloud_cover"], request_sha256=entry["request_sha256"],
                 reflectance_sha256=entry["files"]["reflectance"]["sha256"],
                 quality_sha256=entry["files"]["quality"]["sha256"])
            for day, entry in sorted(manifest["observations"].items()) if entry["status"] == "ok"]
    return pd.DataFrame(rows)


def case_fields(alerts, fields):
    """Pair the largest persistent episode with the nearest fully measured field that never alerted."""
    active = alerts[alerts.season_stage.eq("active")]
    hits = active[active.persistence > 0]
    ever = hits.loc[hits.alert_status.eq(PERSISTENT), "field_id"].unique()
    flagged = (-hits[hits.field_id.isin(ever)].groupby("field_id").anomaly.sum()).idxmax()
    normal = active.groupby("field_id").alert_status.agg(lambda s: s.eq("normal").all())
    shapes = fields.set_index("field_id").geometry
    distance = shapes[normal[normal].index].distance(shapes[flagged])
    return flagged, distance.idxmin(), float(distance.min())


def case_study(alerts, observations, fields, manifest, summary, project, output):
    flagged, normal, _ = case_fields(alerts, fields)
    ranks = fields.set_index("field_id").sample_rank
    event = alerts[alerts.field_id.eq(flagged) & (alerts.persistence > 0)]
    start, end = event.period_start.min(), event.period_end.max()
    rows = observations[observations.field_id.isin([flagged, normal]) & observations.quality_pass
                        & ~observations.temporal_dip & observations.acquisition_date.between(start, end)]
    days = rows.groupby("acquisition_date").field_id.nunique()
    days = sorted(days[days.eq(2)].index)
    shapes = fields.set_index("field_id")[["sample_rank", "geometry"]]
    verify_review_inputs(manifest, summary, shapes, observations, {d: {flagged, normal} for d in days}, project)

    fig = plt.figure(figsize=(15, 8.8))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.1])
    top.subplots_adjust(top=0.84, bottom=0.09)
    bottom.subplots_adjust(top=0.93, bottom=0.13, hspace=0.2)
    axes = top.subplots(1, 2, sharey=True)
    grid = bottom.subplots(2, 2 * len(days), squeeze=False)
    for i, (field_id, label) in enumerate([(flagged, "persistent alert"), (normal, "no alerts")]):
        data = alerts[alerts.field_id.eq(field_id)].sort_values("period_start")
        active = data[data.season_stage.eq("active")]
        ax = axes[i]
        ax.axvspan(active.period_start.min(), active.period_end.max(), color="#e3ecea", label="Alert season")
        ax.plot(data.period_start, data.peer_median, "--", color="#768491", label="Peer median")
        ax.plot(data.period_start, data.ndvi_median, ".-", color=INK, label="Field")
        for status, color, marker in (("watch", AMBER, "D"), (PERSISTENT, RED, "s")):
            hit = data[data.alert_status.eq(status)]
            if len(hit):
                ax.scatter(hit.period_start, hit.ndvi_median, color=color, marker=marker, s=50, zorder=4,
                           label=status.capitalize())
        ax.set_title(f"Field {ranks[field_id]}, {label}", loc="left", color=INK)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        for j, day in enumerate(days):
            key = f"{day:%Y-%m-%d}"
            pair = grid[i, 2 * j:2 * j + 2]
            review_panel(pair, shapes.geometry[field_id], manifest["observations"][key], summary[key])
            value = rows[rows.field_id.eq(field_id) & rows.acquisition_date.eq(day)].ndvi_median.item()
            pair[0].set_title(f"{day:%b %d}", fontsize=9, y=1.02)
            pair[1].set_title(f"NDVI {value:.2f}", fontsize=9, y=1.02)
        grid[i, 0].text(-0.1, 0.5, f"Field {ranks[field_id]}", transform=grid[i, 0].transAxes, ha="right",
                        va="center", color=INK)
    axes[0].set_ylabel("Ten-day NDVI")
    top.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, -0.09), ncol=5, frameon=False)
    bottom.supxlabel("True color and NDVI (yellow 0 to green 1)   •   Magenta = masked   •   Cyan = field interior\n"
                     + CREDIT, fontsize=9)
    save(fig, output)


def main():
    project = read_project()
    alerts = load_alerts(project)
    observations, _ = load_tables(project, PROCESSED)
    manifest = load_manifest()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    interiors = gpd.read_file(PROCESSED / "fields.gpkg", layer="interior").to_crs(project["imagery"]["grid_crs"])
    boundaries = gpd.read_file(PROCESSED / "fields.geojson")

    SAMPLE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write(scene_list(manifest), ROOT / "data/scenes.csv")
    pilots = boundaries[boundaries.is_pilot].sort_values("sample_rank")
    (SAMPLE / "fields.geojson").write_text(pilots.to_json(drop_id=True) + "\n", encoding="utf-8")
    ranks = pilots.set_index("field_id").sample_rank
    for name, table in (("observations", observations.drop(columns="product_ids")), ("alerts", alerts)):
        rows = table[table.field_id.isin(ranks.index)].copy()
        rows.insert(0, "sample_rank", rows.field_id.map(ranks))
        write(rows.sort_values(["sample_rank", rows.columns[2]]), SAMPLE / f"{name}.csv")
    case_study(alerts, observations, interiors, manifest, summary, project, RESULTS / "case_study.png")
    flagged, normal, distance = case_fields(alerts, interiors)
    rank = interiors.set_index("field_id").sample_rank
    print(f"Case study: field {rank[flagged]} and field {rank[normal]}, {distance:.0f} m apart")


if __name__ == "__main__":
    main()
