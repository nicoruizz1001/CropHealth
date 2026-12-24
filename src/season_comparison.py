"""Phase 9.1-9.5. Test the 2025 alert rule on 2022-2024 and build a multi-year baseline.

The checks and their pass criteria were fixed in docs/phase9_protocol.md before any earlier
season's imagery was downloaded.
"""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from matplotlib import pyplot as plt

from src import block_benchmark as bb
from src.anomaly_detection import PERSISTENT, TEN_DAYS, season_stage
from src.benchmark import period_end_observations
from src.download_imagery import sha256
from src.features import period_spread
from src.field_selection import MAIN_SEASON, PROJECT, pixel_counts, read_project, shift_season
from src.table_io import write
from src.train_isolation_forest import anomaly_scores, fit_model

SEASONS = (2022, 2023, 2024, 2025)
OUTPUT = PROJECT / "results/seasons"
PROTOCOL = PROJECT / "docs/phase9_protocol.md"
BUDGET = 0.05
MAX_REVIEWS, MIN_NET_NEW, SHORTFALL, MIN_OVERLAP = 0.08, 0.40, -0.10, 0.80
OLD_THRESHOLD = -0.15


def season_root(year):
    return PROJECT if year == MAIN_SEASON else PROJECT / f"data/seasons/{year}"


def season_project(year):
    project = read_project()
    return project if year == MAIN_SEASON else shift_season(project, year)


def table(year, name, layer="original"):
    path = season_root(year) / "data/processed" / name
    if not path.exists():
        raise SystemExit(f"Missing {name} for {year}. Run python run_pipeline.py --season {year} --download")
    return pd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path, layer=layer)


def benchmark_inputs(year):
    """Rebuild the block benchmark rows for one season from its saved, checksummed split plan."""
    project, config = season_project(year), read_project()["block_benchmark"]
    plan = json.loads((season_root(year) / "results/v2/benchmark_splits.json").read_text(encoding="utf-8"))
    path = season_root(year) / "data/processed/benchmark/field_timeseries.parquet"
    if sha256(path) != plan["series_sha256"] or plan["baseline_rules"] != project["anomaly_detection"]:
        raise SystemExit(f"Stale {year} benchmark. Run python run_pipeline.py --season {year}")
    start = project["season"]["start"]
    raw = table(year, "field_observations.parquet")
    spread = period_spread(period_end_observations(raw, project["season"], project["thresholds"]), start)
    series = pd.read_parquet(path).drop(columns=["split", "reserved_field"])
    series["season_stage"] = season_stage(series, plan["baseline_rules"])
    settings = dict(rules=plan["baseline_rules"], start=start, seed=plan["seed"], budgets=[BUDGET],
                    gap=project["alert_calibration"]["minimum_peer_difference"], inner_folds=config["inner_folds"],
                    magnitudes=plan["decline_magnitudes"], durations=plan["durations_periods"],
                    forest=project["isolation_forest"])
    fields = table(year, "fields.gpkg").to_crs(project["study_area"]["analysis_crs"])
    blocks = bb.field_blocks(fields, config["block_distance_m"])
    folds = bb.assign_folds(blocks, config["folds"], plan["seed"])
    originals, copies = [], []
    for fold in range(config["folds"]):
        original, pairs, _ = bb.run_fold(series, spread, blocks, sorted(folds.index[folds.eq(fold)]), settings)
        originals.append(original)
        copies.append(pairs.assign(event_id=str(fold) + "-" + pairs.event_id.astype(str)))
    return dict(original=pd.concat(originals, ignore_index=True), pairs=pd.concat(copies, ignore_index=True),
                blocks=blocks, settings=settings)


def equal_limits(rows, column, share=BUDGET):
    return bb.budget_cutoff(rows[column], round(share * len(rows)))


def compare(data, methods, reference="rule"):
    """Rates per method, plus reference minus each method, resampling whole blocks.

    ``methods`` maps a label to a severity column and a cutoff.
    """
    original, pairs, blocks = data["original"], data["pairs"], data["blocks"]
    length = data["settings"]["rules"]["persistent_periods"]
    draws = np.random.default_rng(data["settings"]["seed"]).integers(
        blocks.nunique(), size=(bb.RESAMPLES, blocks.nunique()))
    points, samples, rows = {}, {}, []
    for label, (column, cutoff) in methods.items():
        flags = original[column] > cutoff
        totals = bb.block_totals(original, flags, bb.event_outcomes(pairs, pairs[column] > cutoff, length), blocks)
        points[label], samples[label] = bb.rates(totals), bb.rates(totals, draws)
    for label in methods:
        row = dict(method=label, reviews=int((original[methods[label][0]] > methods[label][1]).sum()),
                   eligible=len(original), events=pairs.event_id.nunique())
        for name in ("net_new_rate", "persistence_rate"):
            low, high = bb.interval(samples[label][name])
            gap_low, gap_high = bb.interval(samples[reference][name] - samples[label][name])
            row |= {name: float(points[label][name]), f"{name}_ci_low": low, f"{name}_ci_high": high,
                    f"rule_minus_{name}": float(points[reference][name] - points[label][name]),
                    f"rule_minus_{name}_ci_low": gap_low, f"rule_minus_{name}_ci_high": gap_high}
        rows.append(row)
    return pd.DataFrame(rows)


def rule_check(year, data):
    """Frozen thresholds, then every method at the same workload."""
    def fixed(threshold):
        return "rule_severity", np.nextafter(-threshold, -np.inf)

    methods = {"rule": ("rule_severity", equal_limits(data["original"], "rule_severity")),
               "rule_frozen": fixed(data["settings"]["rules"]["anomaly_threshold"]),
               "rule_old_threshold": fixed(OLD_THRESHOLD)}
    methods |= {m: (f"{m}_severity", equal_limits(data["original"], f"{m}_severity"))
                for m in ("gap", "robust_z", "forest")}
    return compare(data, methods).assign(season=year)


def confirm_rule(checks):
    """Apply protocol section 1 to the three seasons that never informed a setting."""
    result = {}
    for year, rows in checks[checks.season.lt(MAIN_SEASON)].groupby("season"):
        rows = rows.set_index("method")
        frozen, forest = rows.loc["rule_frozen"], rows.loc["forest"]
        result[int(year)] = dict(
            workload=bool(frozen.reviews / frozen.eligible <= MAX_REVIEWS),
            sensitivity=bool(frozen.net_new_rate >= MIN_NET_NEW),
            beats_forest=bool(forest.rule_minus_net_new_rate_ci_low > 0))
    return result


def forest_by_year(inputs, test_years=(2024, 2025)):
    """Fit the forest on earlier seasons only and compare it with the rule on a later one."""
    tables = []
    for year in test_years:
        train = pd.concat([inputs[y]["original"] for y in SEASONS if y < year], ignore_index=True)
        train = train.assign(split="train", reserved_field=False)
        data = dict(inputs[year])
        model = fit_model(train, "relative", data["settings"]["forest"], data["settings"]["seed"])
        for name in ("original", "pairs"):
            rows = data[name].copy()
            rows["forest"] = anomaly_scores(model, rows, "relative")
            rows["forest_severity"] = bb.severity(rows, "forest", data["settings"]["rules"], data["settings"]["gap"])
            data[name] = rows
        methods = {m: (f"{m}_severity", equal_limits(data["original"], f"{m}_severity")) for m in ("rule", "forest")}
        tables.append(compare(data, methods).assign(season=year, training_rows=len(train)))
    return pd.concat(tables, ignore_index=True)


def period_medians(series, year, start):
    """Median, spread and count over all measured corn fields in each ten-day period."""
    data = series.assign(period=(series.period_start - pd.Timestamp(start)) // TEN_DAYS)
    grouped = data.groupby("period").ndvi_median
    return pd.DataFrame(dict(season=year, period_start=data.groupby("period").period_start.first(),
                             fields=grouped.count(), median=grouped.median(), p10=grouped.quantile(0.1),
                             p90=grouped.quantile(0.9))).reset_index()


def area_baseline(medians, minimum_seasons=2):
    """Compare each season with earlier seasons only, and mark area-wide shortfalls."""
    rows = []
    for row in medians.itertuples():
        past_rows = medians[medians.season.lt(row.season) & medians.period.eq(row.period) & medians["median"].notna()]
        past = past_rows["median"]
        enough = len(past) >= minimum_seasons and pd.notna(row.median)
        gap = row.median - past.median() if enough else np.nan
        rows.append(dict(baseline_seasons=len(past), baseline_min_fields=past_rows.fields.min() if len(past) else 0,
                         baseline=past.median() if len(past) else np.nan,
                         baseline_low=past.min() if len(past) else np.nan,
                         baseline_high=past.max() if len(past) else np.nan, area_anomaly=gap,
                         area_shortfall=bool(enough and gap <= SHORTFALL and row.median < past.min())))
    return pd.concat([medians.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def match_fields(fields, reference):
    """Mutual best overlaps covering at least 80% of the union."""
    pairs = gpd.overlay(fields[["field_id", "geometry"]], reference[["field_id", "geometry"]].rename(
        columns={"field_id": "matched_id"}), how="intersection", keep_geom_type=True)
    pairs["shared"] = pairs.area
    pairs = pairs.groupby(["field_id", "matched_id"], as_index=False).shared.sum()
    area, other = fields.set_index("field_id").area, reference.set_index("field_id").area
    pairs["overlap"] = pairs.shared / (pairs.field_id.map(area) + pairs.matched_id.map(other) - pairs.shared)
    best = (pairs.overlap.eq(pairs.groupby("field_id").overlap.transform("max"))
            & pairs.overlap.eq(pairs.groupby("matched_id").overlap.transform("max")))
    return pairs.loc[best & pairs.overlap.ge(MIN_OVERLAP), ["field_id", "matched_id", "overlap"]]


def suspect_fields(year):
    """Fields under 80% corn and soybeans in the sharper 2025 map, so possibly never cropland."""
    interiors = table(year, "fields.gpkg", "interior")
    with rasterio.open(PROJECT / "data/raw/usda/cdl_2025_10m.tif") as raster:
        shapes = interiors.to_crs(raster.crs).geometry
        crops = [sum(pixel_counts(raster, g, c)[0] for c in (1, 5)) / max(pixel_counts(raster, g, 1)[1], 1)
                 for g in shapes]
    return set(interiors.field_id[np.array(crops) < 0.8])


def without(data, fields):
    """Drop fields from the comparison. Peer medians and fitted models stay as they were."""
    keep = {name: data[name][~data[name].field_id.isin(fields)].reset_index(drop=True)
            for name in ("original", "pairs")}
    return data | keep | dict(blocks=data["blocks"][~data["blocks"].index.isin(fields)])


def alert_summary(year, alerts, fields, matches):
    active = alerts[alerts.season_stage.eq("active")]
    hits = active[active.persistence > 0]
    return dict(season=year, fields=len(fields), matched_to_2025=len(matches), field_periods=len(active),
                scored=int(active.quality_status.eq("ok").sum()), alert_periods=len(hits),
                alert_fields=hits.field_id.nunique(),
                persistent_fields=hits.loc[hits.alert_status.eq(PERSISTENT), "field_id"].nunique(),
                alert_rate=len(hits) / active.quality_status.eq("ok").sum())


def figure(medians, checks):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    colors = dict(zip(SEASONS, ("#00b894", "#f47230", "#6a4ce2", "#257de0")))
    for year, rows in medians.groupby("season"):
        left.plot(rows.period * 10 + 5, rows["median"], ".-", color=colors[year], lw=2.4 if year == 2025 else 1.6,
                  label=str(year))
    left.set_xticks([0, 30, 61, 91, 122, 153, 183], ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"])
    left.set(title="Median NDVI of all corn fields", ylim=(0, 1))
    left.legend(frameon=False)
    names = {"rule": "Rule", "robust_z": "Robust Z", "forest": "Isolation Forest"}
    marks = {"rule": ("#257de0", "o"), "robust_z": ("#f47230", "s"), "forest": ("#00b894", "D")}
    for i, (method, name) in enumerate(names.items()):
        rows = checks[checks.method.eq(method)].sort_values("season")
        x = rows.season + (i - 1) * 0.16
        right.errorbar(x, 100 * rows.net_new_rate, fmt=marks[method][1], color=marks[method][0], ms=8, capsize=0, lw=2,
                       yerr=100 * np.abs(rows[["net_new_rate_ci_low", "net_new_rate_ci_high"]].to_numpy().T
                                         - rows.net_new_rate.to_numpy()), label=name)
    right.set_xticks(SEASONS)
    right.set(title="Injected declines newly caught, 5% of periods reviewed (%)", ylim=(0, 100))
    right.legend(frameon=False, ncol=3, loc="upper center")
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Ames, Iowa   /   Modified Copernicus Sentinel data (2022–2025) and USDA NASS", fontsize=9)
    fig.savefig(OUTPUT / "seasons.png", dpi=145, facecolor="white")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    crs = read_project()["study_area"]["analysis_crs"]
    reference = table(MAIN_SEASON, "fields.gpkg").to_crs(crs)
    inputs, summaries, medians, matches = {}, [], [], []
    for year in SEASONS:
        inputs[year] = benchmark_inputs(year)
        fields = table(year, "fields.gpkg").to_crs(crs)
        matched = match_fields(fields, reference)
        matches.append(matched.assign(season=year))
        summaries.append(alert_summary(year, table(year, "field_alerts.parquet"), fields, matched))
        medians.append(period_medians(table(year, "field_timeseries.parquet"), year,
                                      season_project(year)["season"]["start"]))
        print(f"{year}: {len(fields)} fields, {len(inputs[year]['original'])} scored periods")
    checks = pd.concat([rule_check(year, inputs[year]) for year in SEASONS], ignore_index=True)
    suspects = {year: suspect_fields(year) for year in SEASONS[:-1]}
    exploratory = pd.concat([rule_check(year, without(inputs[year], fields)).assign(excluded_fields=len(fields))
                             for year, fields in suspects.items()], ignore_index=True)
    forest = forest_by_year(inputs)
    baseline = area_baseline(pd.concat(medians, ignore_index=True))
    outputs = {"alerts_by_season.csv": pd.DataFrame(summaries), "rule_by_season.csv": checks,
               "rule_without_suspect_fields.csv": exploratory,
               "forest_by_season.csv": forest, "area_baseline.csv": baseline,
               "field_matches.csv": pd.concat([m for m in matches[:-1]], ignore_index=True)}
    for name, frame in outputs.items():
        write(frame, OUTPUT / name)
    figure(baseline, checks)
    confirmed = confirm_rule(checks)
    later = forest[forest.method.eq("forest")]
    decision = dict(protocol_sha256=sha256(PROTOCOL), rule_checks=confirmed,
                    rule_confirmed=all(all(c.values()) for c in confirmed.values()),
                    adopt_forest=bool(later.rule_minus_net_new_rate_ci_high.lt(0).all()),
                    csv_sha256={name: sha256(OUTPUT / name) for name in outputs})
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: decision[k] for k in ("rule_checks", "rule_confirmed", "adopt_forest")}, indent=1))


if __name__ == "__main__":
    main()
