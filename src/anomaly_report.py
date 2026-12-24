"""Render the Phase 6 maps, field comparisons and imagery review offline."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import rasterio
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import geometry_window
from rasterio.plot import plotting_extent

from src.anomaly_detection import PERSISTENT, alert_key, rank_episodes
from src.download_imagery import Grid, load_manifest, sha256
from src.field_aggregation import interior_indices, pixel_stats, read_ndvi
from src.field_selection import PROCESSED, RESULTS, ROOT, SEASON, inventory_hash, read_project
from src.process_ndvi import SUMMARY, code_version, processing_key

INK = "#19374a"
RED = "#a3223a"
AMBER = "#e38b23"
MISSING = "#b7bcc4"
CREDIT = f"Ames, Iowa   /   Modified Copernicus Sentinel data ({SEASON}) and USDA NASS"


def load_alerts(project):
    path = PROCESSED / "field_alerts.parquet"
    if not path.is_file():
        raise SystemExit("Missing alerts. Run python -m src.anomaly_detection.")
    alerts = pd.read_parquet(path, engine="pyarrow")
    if alerts.attrs.get("alert_key") != alert_key(project, PROCESSED):
        raise SystemExit("Stale or unversioned alerts. Run python -m src.anomaly_detection.")
    return alerts


def save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def anomaly_map(active, fields, output):
    periods = list(active.groupby("period_start"))
    rows = (len(periods) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(12, 3.6 * rows), squeeze=False,
                             layout="constrained")
    norm = Normalize(-0.3, 0.3)
    cmap = plt.get_cmap("RdBu")
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (start, period) in zip(axes.flat, periods):
        layer = fields.join(period.set_index("field_id"))
        colors = cmap(norm(layer.anomaly.to_numpy()))
        colors[layer.quality_status.ne("ok")] = matplotlib.colors.to_rgba(MISSING)
        layer.plot(ax=ax, color=colors, edgecolor="#53606d", linewidth=0.4)
        marked = layer[layer.alert_status.eq(PERSISTENT)]
        points = marked.geometry.representative_point()
        for row in marked.itertuples():
            p = row.geometry.representative_point()
            # Fan out labels for nearby fields on the 10 m grid.
            nearby = points[points.distance(p) < 1200]
            offset = 14 * ((nearby.y < p.y).sum() - (len(nearby) - 1) / 2)
            ax.annotate(str(row.sample_rank), (p.x, p.y), xytext=(16, offset),
                        textcoords="offset points", color=RED, weight="bold", fontsize=8,
                        va="center", bbox=dict(fc="white", ec="none", pad=0.6),
                        arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
        end = period.period_end.iloc[0]
        ax.set_title(f"{start:%b %d} – {end:%b %d}    /    {period.robust_z.count()} scored",
                     fontsize=11, color=INK)
        ax.margins(0.07)
    fig.suptitle(f"Corn fields relative to their peers   /   {SEASON}", fontsize=17, color=INK)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), ax=axes, orientation="horizontal",
                       shrink=0.7, aspect=45, extend="both", pad=0.02)
    bar.set_label("Field NDVI minus peer median     •     Gray = unavailable     •     Numbers = persistent field sample ranks"
                  + "\n" + CREDIT)
    save(fig, output / "anomaly_map.png")


def review_fields(active, episodes, seed):
    # Require a full active season of normal scores for the comparison sample.
    normal = active.groupby("sample_rank").alert_status.agg(lambda s: s.eq("normal").all())
    controls = normal[normal].sample(n=min(3, normal.sum()), random_state=seed)
    persistent = episodes.loc[episodes.status.eq(PERSISTENT), "sample_rank"].unique()
    eligible = episodes.status.eq("watch") & ~episodes.sample_rank.isin(persistent)
    watches = episodes.loc[eligible, "sample_rank"].head(1)
    return {**dict.fromkeys(persistent[:5], "Persistent"), **dict.fromkeys(watches, "Watch"),
            **dict.fromkeys(controls.index, "Normal")}


def trajectories(alerts, selected, output):
    rows = (len(selected) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(13, 3 * rows), squeeze=False,
                             sharex=True, sharey=True)
    for ax, (rank, label) in zip(axes.flat, selected.items()):
        data = alerts[alerts.sample_rank.eq(rank)].sort_values("period_start")
        active = data[data.season_stage.eq("active")]
        ax.axvspan(active.period_start.min(), active.period_end.max(), color="#f0f5f4")
        ax.plot(data.period_start, data.peer_median, "--", color="#768491", lw=1.6)
        ax.plot(data.period_start, data.ndvi_median, ".-", color=INK, lw=1.7)
        for status, color in [("watch", AMBER), (PERSISTENT, RED)]:
            flagged = data[data.alert_status.eq(status)]
            ax.scatter(flagged.period_start, flagged.ndvi_median, color=color, s=48, zorder=4)
        ax.set_title(f"Field {rank}   /   {label}", color=INK, loc="left", fontsize=11)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(selected):]:
        ax.set_visible(False)
    fig.suptitle("Ten-day NDVI   /   Selected fields and their peers", fontsize=17, color=INK)
    fig.legend(handles=[Line2D([], [], color=INK, label="Field"),
                        Line2D([], [], color="#768491", ls="--", label="Peer median"),
                        Patch(color="#f0f5f4", label="Active periods"),
                        Patch(color=AMBER, label="Watch"), Patch(color=RED, label="Persistent")],
               loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, frameon=False)
    fig.supxlabel("Period start   /   Gaps indicate missing values     •     " + CREDIT, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    save(fig, output / "anomaly_trajectories.png")


def review_panel(ax_pair, field, entry, summary):
    """Use the shared Phase 3 grid. Mask reasons other than zero are drawn in magenta."""
    with rasterio.open(ROOT / entry["files"]["reflectance"]["path"]) as src:
        win = geometry_window(src, [field], pad_x=8, pad_y=8)
        rgb = src.read([3, 2, 1], window=win).transpose(1, 2, 0)
        extent = plotting_extent(rgb[:, :, 0], src.window_transform(win))
    with rasterio.open(ROOT / summary["files"]["ndvi"]["path"]) as src:
        ndvi = src.read(1, window=win)
    with rasterio.open(ROOT / summary["files"]["mask"]["path"]) as src:
        mask = src.read(1, window=win)
    ax_pair[0].imshow(np.sqrt(np.clip(rgb / 0.25, 0, 1)), extent=extent, interpolation="nearest")
    ax_pair[1].imshow(np.ma.masked_where(mask != 0, ndvi), cmap=plt.get_cmap("YlGn").with_extremes(
        bad="#d95caa"), vmin=0, vmax=1, extent=extent, interpolation="nearest")
    for ax in ax_pair:
        for part in getattr(field, "geoms", [field]):
            for ring in [part.exterior, *part.interiors]:
                ax.plot(*ring.xy, color="#00dcff", lw=0.9)
        ax.set_axis_off()


def verify_review_inputs(manifest, summary, fields, observations, dates, project):
    """Check every acquisition key and verify pixels for the dates that will be shown."""
    inventory = inventory_hash(PROCESSED / "fields.gpkg")
    code_hash = code_version()
    try:
        grid = Grid(**manifest["grid"])
        indices = interior_indices(fields.reset_index(), grid)
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit("Invalid imagery grid. Run python -m src.download_imagery --season.") from exc
    table = observations.set_index(["acquisition_date", "field_id"])
    for day in observations.acquisition_date.unique():
        date = day.strftime("%Y-%m-%d")
        try:
            source = manifest["observations"][date]
            if source["status"] != "ok":
                raise ValueError("Missing acquisition")
            if day in dates:
                rgb = source["files"]["reflectance"]
                if sha256(ROOT / rgb["path"]) != rgb["sha256"]:
                    raise ValueError("Changed reflectance")
        except (KeyError, OSError, ValueError, TypeError) as exc:
            raise SystemExit(f"Invalid imagery for {date}. Run python -m src.download_imagery --season.") from exc
        try:
            record = summary[date]
            if (record["date"] != date or record["product_ids"] != source["product_ids"]
                    or record["processing_key"] != processing_key(source, project, inventory, code_hash)):
                raise ValueError("Stale NDVI record")
            if day not in dates:
                continue
            image = read_ndvi(record, grid, root=ROOT)
        except (KeyError, OSError, ValueError, TypeError) as exc:
            raise SystemExit(f"Invalid NDVI for {date} ({exc}). Run python -m src.process_ndvi --season.") from exc
        for field_id in dates[day]:
            stats = pixel_stats(image.flat[indices[field_id]], project["thresholds"])
            key = (day, field_id)
            if (key not in table.index
                    or list(table.at[key, "product_ids"]) != record["product_ids"]
                    or not np.isclose(table.at[key, "ndvi_median"], stats["ndvi_median"],
                                      rtol=0, atol=1e-12, equal_nan=True)
                    or table.at[key, "valid_fraction"] != stats["valid_fraction"]
                    or table.at[key, "quality_pass"] != (stats["quality_pass"] and not table.at[key, "haze"])):
                raise SystemExit(f"Stale field statistics for {field_id} on {date}. "
                                 "Run python -m src.field_aggregation then python -m src.anomaly_detection.")


def imagery_review(selected, fields, episodes, output):
    if episodes.empty:
        return
    observations = pd.read_parquet(PROCESSED / "field_observations.parquet")
    observations["acquisition_date"] = pd.to_datetime(observations.acquisition_date)
    try:
        manifest = load_manifest()
    except (OSError, ValueError) as exc:
        raise SystemExit("Invalid imagery manifest. Run python -m src.download_imagery --season.") from exc
    try:
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit("Missing or invalid summary. Run python -m src.process_ndvi --season.") from exc
    # Review each selected event over its own dates, with controls alongside the top event.
    events = episodes.drop_duplicates("sample_rank").set_index("sample_rank")
    samples = fields.reset_index().set_index("sample_rank")
    windows = {}
    for rank, label in selected.items():
        event = events.iloc[0] if label == "Normal" else events.loc[rank]
        windows.setdefault((event.period_start, event.period_end), []).append(rank)
    panels = []
    dates = {}
    for (start, end), ranks in windows.items():
        sample = samples.loc[ranks]
        rows = observations[observations.field_id.isin(sample.field_id)
                            & observations.acquisition_date.between(start, end)]
        used = rows.quality_pass & ~rows.temporal_dip
        days = sorted(rows.loc[used, "acquisition_date"].unique())
        for day in days:
            dates.setdefault(day, set()).update(sample.field_id)
        panels.append((start, end, ranks, rows, days))
    verify_review_inputs(manifest, summary, fields, observations, dates, read_project())
    for start, end, ranks, rows, days in panels:
        fig, axes = plt.subplots(len(ranks), len(days) * 2, squeeze=False,
                                 figsize=(3.8 * len(days), 2.05 * len(ranks) + 1.4))
        for i, rank in enumerate(ranks):
            field = samples.loc[rank]
            for j, day in enumerate(days):
                date = day.strftime("%Y-%m-%d")
                pair = axes[i, 2*j:2*j+2]
                review_panel(pair, field.geometry, manifest["observations"][date], summary[date])
                obs = rows[(rows.field_id == field.field_id) & (rows.acquisition_date == day)].iloc[0]
                result = f"{obs.ndvi_median:.3f}" if obs.quality_pass and not obs.temporal_dip else "excluded"
                pair[0].set_title(f"{day:%b %d}  ·  {obs.valid_fraction:.0%} valid", fontsize=9)
                pair[1].set_title(f"NDVI  {result}", fontsize=9)
            axes[i, 0].text(-0.1, 0.5, f"Field {rank}\n{selected[rank]}", transform=axes[i, 0].transAxes,
                            ha="right", va="center", fontsize=10, color=INK)
        fig.suptitle(f"Source imagery   /   {start:%b %d} – {end:%b %d, %Y}", color=INK, fontsize=15)
        fig.supxlabel("RGB and NDVI (yellow 0 to green 1)   •   Magenta = masked   •   Cyan = field interior"
                      + "\n" + CREDIT, fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98), w_pad=0.3)
        save(fig, output / f"alert_review_{start:%Y%m%d}_{end:%Y%m%d}.png")


def publish_figures(output):
    """Replace figures only after rendering succeeds, including runs with no alerts."""
    current = {path.name for path in output.glob("*.png")}
    for name in current:
        (output / name).replace(RESULTS / name)
    for path in RESULTS.glob("*.png"):
        generated = (path.name == "anomaly_trajectories.png"
                     or re.fullmatch(r"alert_review_[0-9]{8}(?:_[0-9]{8})?\.png", path.name))
        if generated and path.name not in current and path.is_file():
            path.unlink()


def main():
    project = read_project()
    alerts = load_alerts(project)
    fields = gpd.read_file(PROCESSED / "fields.gpkg", layer="interior").to_crs(
        project["imagery"]["grid_crs"]).set_index("field_id")[["sample_rank", "geometry"]]
    episodes = rank_episodes(alerts).join(fields.sample_rank, on="field_id")
    active = alerts[alerts.season_stage.eq("active")]
    alerts = alerts.join(fields.sample_rank, on="field_id")
    selected = review_fields(alerts[alerts.season_stage.eq("active")], episodes, project["random_seed"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as tmp:
        output = Path(tmp)
        if selected:
            imagery_review(selected, fields, episodes, output)
        anomaly_map(active, fields, output)
        if selected:
            trajectories(alerts, selected, output)
        publish_figures(output)
    print("Review sample:", {int(k): v for k, v in selected.items()})


if __name__ == "__main__":
    main()
