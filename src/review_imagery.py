"""Phase 8.5. Review original holdout imagery without changing frozen decisions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.features import geometry_mask, geometry_window
from rasterio.plot import plotting_extent

from src.anomaly_report import CREDIT, INK, verify_review_inputs
from src.benchmark import period_end_observations
from src.benchmark_baseline import load_benchmark
from src.cloud_masking import CLOUD_OR_SHADOW, NEAR_CLOUD, VALID
from src.download_imagery import load_manifest, request_hash, sha256
from src.field_selection import PROCESSED, RESULTS, ROOT, inventory_hash, read_project
from src.process_ndvi import SUMMARY, code_version
from src.score_isolation_forest import DECISION, TESTS, frozen_inputs, frozen_selection
from src.train_isolation_forest import development_rows, load_features


NOTES = ROOT / "data/imagery_review_notes.csv"
RUBRIC = ["cloud_edges", "mixed_pixels", "alignment", "timing", "local_clustering"]
MASK = {"Valid": "#e1eae9", "Cloud / shadow": "#a63377", "Buffer": "#efac41", "Other": "#374456"}


def load_cases(project):
    plan, _ = load_benchmark(project)
    real, _ = load_features(project, plan)
    train, _ = development_rows(real, plan)
    decision = frozen_selection(DECISION, frozen_inputs(project, plan, real, train))
    manifest = json.loads((RESULTS / "comparison_manifest.json").read_text(encoding="utf-8"))
    path = RESULTS / "evaluation_cases.csv"
    scripts = [Path(__file__).with_name(name) for name in (
        "evaluate_holdouts.py", "validate_benchmark.py", "compare_alerts.py", "validation_sensitivity.py")]
    expected = dict(decision_key=request_hash(decision), feature_key=decision["feature_key"],
                    model_sha256=decision["model_sha256"], fields_sha256=sha256(PROCESSED / "fields.parquet"),
                    geometry_sha256=inventory_hash(PROCESSED / "fields.gpkg"), evaluation_code_sha256=code_version(scripts))
    if (any(manifest.get(k) != v for k, v in expected.items())
            or manifest.get("csv_sha256", {}).get(path.name) != sha256(path)):
        raise SystemExit("Stale review cases. Run python -m src.compare_alerts.")
    return pd.read_csv(path, parse_dates=["period_start", "period_end"]), manifest


def sample_cases(cases, seed):
    """Draw up to two per nonempty split and agreement group, then hide group order."""
    keys = ["field_id", "period_start"]
    if ("event_id" in cases or cases.duplicated(keys).any() or not cases.split.isin(TESTS).all()
            or not cases.eligible.eq(cases.agreement.ne("unavailable")).all()):
        raise ValueError("Expected unique original holdout cases with consistent eligibility.")
    rows = cases[cases.eligible].sort_values(keys)
    if rows.empty or not rows.agreement.isin(["both", "neither", "rule_only", "forest_only"]).all():
        raise ValueError("Missing or invalid agreement groups.")
    rng = np.random.default_rng(seed)
    groups = rows.groupby(["split", "agreement"], sort=True)
    selected = pd.concat([g.sample(n=min(2, len(g)), random_state=rng) for _, g in groups])
    selected = selected.sample(frac=1, random_state=rng, ignore_index=True)
    selected.insert(0, "case_id", [f"R{i+1:02}" for i in range(len(selected))])
    return selected


def review_dates(case, observations):
    """Keep every in-period image and bracket it with the nearest usable acquisitions."""
    rows = observations[observations.field_id.eq(case.field_id)].sort_values("acquisition_date")
    days = rows.acquisition_date
    usable = rows.quality_pass & ~rows.temporal_dip
    inside = days.between(case.period_start, case.period_end)
    median = rows.loc[inside & usable, "ndvi_median"].median()
    if not np.isclose(median, case.ndvi_median, atol=5.01e-7, rtol=0):  # Six-decimal case CSV
        raise ValueError(f"{case.case_id} does not reproduce the frozen period median.")
    frames = pd.concat([rows[usable & days.lt(case.period_start)].tail(1), rows[inside],
                        rows[usable & days.gt(case.period_end)].head(1)]).copy()
    frames["role"] = np.select(
        [frames.acquisition_date.lt(case.period_start), frames.acquisition_date.gt(case.period_end),
         ~frames.quality_pass, frames.temporal_dip],
        ["Before", "After", "Low quality", "Dip"], default="Used")
    frames["case_id"] = case.case_id
    return frames[["case_id", "acquisition_date", "role", "valid_fraction", "ndvi_median"]]


def evidence_key(case, frames, manifest, summary, geometry_hash):
    """Bind visual notes to the field, window, geometry, exact images and their use."""
    images = []
    for frame in frames.itertuples():
        day = str(frame.acquisition_date.date())
        files = summary[day]["files"]
        images.append([day, frame.role, manifest["observations"][day]["files"]["reflectance"]["sha256"],
                       files["ndvi"]["sha256"], files["mask"]["sha256"]])
    return request_hash([case.field_id, str(case.period_start), str(case.period_end), geometry_hash, images])[:16]


def attach_notes(sample, notes):
    keys = ["case_id", "evidence_key"]
    merged = sample.merge(notes[keys + RUBRIC], on=keys, how="left", validate="one_to_one")
    if len(notes) != len(sample) or merged[RUBRIC].replace(r"^\s*$", np.nan, regex=True).isna().any().any():
        raise ValueError("Missing or stale imagery notes. Review the current --prepare panels.")
    return merged


def show_frame(axes, outline, interior, source, files):
    with rasterio.open(ROOT / source["files"]["reflectance"]["path"]) as src:
        window = geometry_window(src, [outline], pad_x=25, pad_y=25)
        transform = src.window_transform(window)
        rgb = src.read([3, 2, 1], window=window).transpose(1, 2, 0)
    with rasterio.open(ROOT / files["ndvi"]["path"]) as src:
        ndvi = src.read(1, window=window)
    with rasterio.open(ROOT / files["mask"]["path"]) as src:
        mask = src.read(1, window=window)
    extent = plotting_extent(mask, transform)
    classes = np.select([mask == VALID, mask == CLOUD_OR_SHADOW, mask == NEAR_CLOUD], [0, 1, 2], 3)
    opts = dict(extent=extent, interpolation="nearest")
    axes[0].imshow(np.sqrt(np.clip(rgb / 0.25, 0, 1)), **opts)
    axes[1].imshow(np.ma.masked_where(mask != VALID, ndvi), vmin=0, vmax=1,
                   cmap=plt.get_cmap("YlGn").with_extremes(bad="#455264"), **opts)
    axes[2].imshow(classes, cmap=ListedColormap(list(MASK.values())), vmin=0, vmax=3, **opts)
    for ax in axes:
        for polygon, color, style in [(outline, "#111825", "-"), (interior, "#00eaff", "--")]:
            for part in getattr(polygon, "geoms", [polygon]):
                for ring in [part.exterior, *part.interiors]:
                    ax.plot(*ring.xy, color=color, lw=0.85, ls=style)
        ax.set_axis_off()
    pixels = classes[geometry_mask([interior], mask.shape, transform, invert=True)]
    return (float((pixels == 0).mean()), int((pixels == 1).sum()), int((pixels == 2).sum()))


def render(case, frames, outline, interior, manifest, summary, path):
    fig, axes = plt.subplots(len(frames), 3, squeeze=False, figsize=(9, 2.3 * len(frames) + 1.6))
    fig.subplots_adjust(left=0.167, right=0.99, wspace=0.02, hspace=0.036,
                        top=1 - 0.85 / fig.get_figheight(), bottom=0.78 / fig.get_figheight())
    try:
        fig.suptitle(f"{case.case_id}    /    {case.period_start:%d %b} – {case.period_end:%d %b %Y}",
                     color=INK, fontsize=15, y=1 - 0.1 / fig.get_figheight())
        for ax, label in zip(axes[0], ["Sentinel-2 RGB", "NDVI   •   yellow 0 to green 1", "Quality mask"]):
            ax.set_title(label, color=INK, fontsize=10)
        counts = []
        for row, frame in zip(axes, frames.itertuples(), strict=True):
            day = str(frame.acquisition_date.date())
            valid, clouds, buffer = show_frame(row, outline, interior, manifest["observations"][day],
                                               summary[day]["files"])
            if valid != frame.valid_fraction:
                raise ValueError(f"Mask coverage disagrees with {case.case_id} on {day}.")
            counts.append((clouds, buffer))
            median = f"{frame.ndvi_median:.3f}" if np.isfinite(frame.ndvi_median) else "—"
            y = (row[0].get_position().y0 + row[0].get_position().y1) / 2
            fig.text(0.025, y, f"{frame.acquisition_date:%d %b}\n{frame.role}\n{frame.valid_fraction:.1%} valid\nNDVI {median}",
                     color=INK if frame.role == "Used" else "#637387", va="center", linespacing=1.5)
        fig.legend(handles=[Patch(color=v, label=k) for k, v in MASK.items()], loc="lower center",
                   bbox_to_anchor=(0.5, 0.38 / fig.get_figheight()), ncol=4, frameon=False, fontsize=9)
        fig.text(0.5, 0.1 / fig.get_figheight(), "Black = field boundary    /    Cyan = sampled interior\n" + CREDIT,
                 ha="center", color=INK, fontsize=9)
        fig.savefig(path, dpi=110)
    finally:
        plt.close(fig)
    frames[["cloud_shadow_pixels", "buffer_pixels"]] = counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Render unlabeled panels for a new review.")
    args = parser.parse_args(argv)
    project = read_project()
    cases, comparison = load_cases(project)
    sample = sample_cases(cases, project["random_seed"])
    manifest = load_manifest()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    raw = pd.read_parquet(PROCESSED / "field_observations.parquet")
    observations = period_end_observations(raw, project["season"], project["thresholds"])
    original, interior = (gpd.read_file(PROCESSED / "fields.gpkg", layer=layer).set_index("field_id")
                          .to_crs(project["imagery"]["grid_crs"]) for layer in ("original", "interior"))
    panels, dates, keys = {}, {}, []
    for case in sample.itertuples():
        frames = review_dates(case, observations)
        panels[case.case_id] = frames
        keys.append(evidence_key(case, frames, manifest, summary, comparison["geometry_sha256"]))
        for day in frames.acquisition_date:
            dates.setdefault(day, set()).add(case.field_id)
    sample["evidence_key"] = keys
    sample["panel"] = sample.case_id + ".png"
    report = sample[["case_id", "evidence_key"]] if args.prepare else attach_notes(sample, pd.read_csv(NOTES))
    verify_review_inputs(manifest, summary, interior, observations, dates, project)
    output = (PROCESSED if args.prepare else RESULTS) / "imagery_review"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for case in sample.itertuples():
            render(case, panels[case.case_id], original.at[case.field_id, "geometry"],
                   interior.at[case.field_id, "geometry"], manifest, summary, stage / case.panel)
        for name, frame in [("acquisitions.csv", pd.concat(panels.values())), ("review.csv", report)]:
            frame.to_csv(stage / name, index=False, date_format="%Y-%m-%d", float_format="%.6f")
        record = dict(seed=project["random_seed"], cases_sha256=comparison["csv_sha256"]["evaluation_cases.csv"],
                      code_sha256=code_version([Path(__file__)]),
                      files={p.name: sha256(p) for p in sorted(stage.iterdir())})
        for name in record["files"]:
            (stage / name).replace(output / name)
        for path in output.glob("R[0-9][0-9].png"):
            if path.name not in record["files"]:
                path.unlink()
        marker = stage / "manifest.json"
        marker.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        marker.replace(output / marker.name)
    print(f"Saved {len(sample)} panels covering {len(dates)} acquisition dates in {output}.")


if __name__ == "__main__":
    main()
