"""Run the CropWatch pipeline as separate, resumable stages.

    python run_pipeline.py                 offline stages, skipping those already up to date
    python run_pipeline.py --download      also fetch USDA data, the catalog and imagery
    python run_pipeline.py --pilot         five fields and four dates only
    python run_pipeline.py --season 2024   another season, kept under data/seasons/
    python run_pipeline.py --list          show the stages
    python run_pipeline.py detect report   run chosen stages

A stage is skipped when its settings, code, inputs and saved outputs are all unchanged.
"""

import argparse
import ast
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = Path("data/interim/logs")
STATE = Path("data/interim/pipeline_state.json")
P, B, R = "data/processed/", "data/processed/benchmark/", "results/v2/"
log = logging.getLogger("cropwatch")


def data_root():
    """The 2025 data live in the project folder. Other seasons have their own."""
    season = os.environ.get("CROPWATCH_SEASON", "2025")
    return ROOT if season == "2025" else ROOT / "data/seasons" / season


@dataclass(frozen=True)
class Stage:
    name: str
    module: str
    about: str
    needs: tuple = ()
    outputs: tuple = ()
    args: tuple = ()
    group: str = "field"  # download, field or benchmark


SOURCES = [
    Stage("usda", "src.download_usda", "Download USDA field boundaries and crop pixels", (),
          ("data/raw/usda/csb_2018_2025.geojson", "data/raw/usda/cdl_2025_10m.tif"), group="download"),
    Stage("catalog", "src.catalog", "Search the Sentinel-2 catalog", (),
          ("data/interim/s2_catalog.parquet",), group="download"),
    Stage("imagery", "src.download_imagery", "Download Sentinel-2 imagery", ("catalog",),
          ("data/raw/sentinel2/manifest.json",), ("--season",), "download"),
    Stage("fields", "src.field_selection", "Select corn fields", ("usda",),
          (P + "fields.gpkg", P + "fields.parquet", P + "fields.geojson")),
]
STAGES = SOURCES + [
    Stage("ndvi", "src.process_ndvi", "Mask clouds and compute NDVI", ("fields", "imagery"),
          ("data/interim/ndvi/ndvi_summary.json",), ("--season",)),
    Stage("aggregate", "src.field_aggregation", "Build field observations and ten-day composites",
          ("catalog", "fields", "ndvi"), (P + "field_observations.parquet", P + "field_timeseries.parquet")),
    Stage("detect", "src.anomaly_detection", "Compare fields with their peers and flag alerts",
          ("fields", "aggregate"), (P + "field_alerts.parquet", R + "ranked_alerts.csv")),
    Stage("report", "src.anomaly_report", "Draw alert maps, trajectories and imagery", ("detect", "ndvi"),
          (R + "anomaly_map.png",)),
    Stage("release", "src.release_files", "Write sample data, the scene list and the case study",
          ("detect", "ndvi"), ("data/sample/alerts.csv", "data/sample/observations.csv",
                               "data/sample/fields.geojson", "data/scenes.csv", R + "case_study.png")),
    Stage("benchmark", "src.benchmark", "Freeze benchmark splits and period-end data", ("aggregate",),
          (B + "field_timeseries.parquet", R + "benchmark_splits.json"), group="benchmark"),
    Stage("baseline", "src.benchmark_baseline", "Score the statistical rule", ("benchmark", "detect"),
          (B + "field_alerts.parquet", R + "benchmark_baseline.csv"), group="benchmark"),
    Stage("inject", "src.benchmark_injection", "Score paired synthetic declines", ("baseline",),
          (B + "injection_scores.parquet", B + "injection_events.parquet"), group="benchmark"),
    Stage("features", "src.features", "Build model features", ("inject",),
          (B + "features.parquet", B + "injection_features.parquet", R + "feature_schema.json"), group="benchmark"),
    Stage("train", "src.train_isolation_forest", "Fit Isolation Forest", ("features",),
          (B + "isolation_forest.joblib", R + "isolation_forest.json"), group="benchmark"),
    Stage("calibrate", "src.score_isolation_forest", "Choose the forest cutoff on validation data", ("train",),
          (R + "isolation_forest_selection.json",), ("calibrate",), "benchmark"),
    Stage("score", "src.score_isolation_forest", "Score the holdouts", ("calibrate",),
          (B + "holdout_scores.parquet",), ("score",), "benchmark"),
    Stage("evaluate", "src.evaluate_holdouts", "Evaluate both methods on the holdouts", ("score",),
          (R + "evaluation_holdouts.csv", R + "evaluation_manifest.json"), group="benchmark"),
    Stage("compare", "src.compare_alerts", "Compare workload, overlap and sensitivity", ("score",),
          (R + "comparison_manifest.json", R + "validation_sensitivity.csv"), group="benchmark"),
    Stage("blocks", "src.block_benchmark", "Cross-validate methods across spatial blocks", ("benchmark",),
          (R + "block_comparison.csv", R + "block_decision.json"), group="benchmark"),
    Stage("summary", "src.comparison_report", "Combine v1 and v2 results", ("blocks", "detect"),
          (R + "evaluation.csv",), group="benchmark"),
    Stage("validate", "src.validate_benchmark", "Replay and check the frozen benchmark", ("score",),
          group="benchmark"),
]


def pilot_stages(project):
    dates = tuple(part for day in project["analysis_dates"] for part in ("--date", day))
    return SOURCES[:2] + [
        Stage("imagery", "src.download_imagery", "Download four pilot dates", ("catalog",),
              SOURCES[2].outputs, dates, "download"),
        SOURCES[3],
        Stage("ndvi", "src.process_ndvi", "Mask clouds and compute NDVI for four dates", ("fields", "imagery"),
              ("data/interim/ndvi/ndvi_summary.json",)),
        Stage("aggregate", "src.field_aggregation", "Build pilot field tables", ("fields", "ndvi"),
              (P + "pilot/field_observations.parquet", P + "pilot/field_timeseries.parquet"), ("--pilot",)),
    ]


def season_stages():
    """Alerts and the block benchmark for a season other than 2025."""
    from src.field_selection import CDL, CSB, SEASON, SUBSTITUTE_CDL
    needed = (CSB, CDL) if CDL.exists() or SEASON not in SUBSTITUTE_CDL else (CSB,)
    raw = tuple(f"data/raw/usda/{path.name}" for path in needed)
    keep = ("usda", "catalog", "imagery", "fields", "ndvi", "aggregate", "detect", "report", "benchmark", "blocks")
    return [replace(s, outputs=raw) if s.name == "usda" else s for s in STAGES if s.name in keep]


def check_settings(project):
    """Stop on settings that would run but give meaningless results."""
    def day(value):
        return date.fromisoformat(str(value))

    season, rules, limits = project["season"], project["anomaly_detection"], project["thresholds"]
    start, end = day(season["start"]), day(season["end"])
    checks = {
        "season start must be before its end": start < end,
        "analysis_dates must fall inside the season": all(start <= day(d) <= end for d in project["analysis_dates"]),
        "active dates must be ordered and inside the season":
            start <= day(rules["active_start"]) < day(rules["active_end"]) <= end,
        "anomaly_threshold and robust_z_threshold must be negative":
            rules["anomaly_threshold"] < 0 and rules["robust_z_threshold"] < 0,
        "coverage and corn limits must be between 0 and 1": all(
            0 < limits[k] <= 1 for k in ("minimum_valid_pixel_coverage", "minimum_corn_fraction", "minimum_cdl_coverage")),
        "review_budgets must be between 0 and 1": all(0 < b < 1 for b in project["block_benchmark"]["review_budgets"]),
    }
    problems = [message for message, passed in checks.items() if not passed]
    if problems:
        raise SystemExit("Invalid config/project.yaml: " + "; ".join(problems))


def module_files(module, found=None):
    """Return a module and every project module it imports."""
    found = {} if found is None else found
    path = ROOT / (module.replace(".", "/") + ".py")
    if module in found or not path.is_file():
        return found
    found[module] = path
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            for name in [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]:
                module_files(name, found)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_files(alias.name, found)
    return found


def digest(name):
    """Hash one output, or return None when it or a raster it lists is missing."""
    path = data_root() / name
    if not path.is_file():
        return None
    if path.suffix == ".gpkg":
        from src.field_selection import inventory_hash
        return inventory_hash(path)
    data = path.read_bytes()
    if path.name in ("manifest.json", "ndvi_summary.json"):
        records = json.loads(data)
        for record in records.get("observations", records).values():
            if any(not (data_root() / f["path"]).is_file() for f in record.get("files", {}).values()):
                return None
    return hashlib.sha256(data).hexdigest()


def fingerprint(stage, stages, project):
    inputs = {name: digest(name) for need in stage.needs for name in stages[need].outputs}
    # Ignore line endings so a fresh checkout does not look like a code change.
    code = {name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name, path in module_files(stage.module).items()}
    content = json.dumps([stage.args, project, code, inputs], sort_keys=True, default=str)
    return hashlib.sha256(content.encode()).hexdigest()


def read_state():
    try:
        return json.loads((data_root() / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state):
    path = data_root() / STATE
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def up_to_date(record, key, outputs):
    return bool(record) and record["key"] == key and record["outputs"] == outputs and None not in outputs.values()


def execute(stage, verbose):
    """Run one stage in its own process and keep its full output in a log file."""
    path = data_root() / LOGS / f"{stage.name}.log"
    lines = []
    with path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen([sys.executable, "-u", "-X", "utf8", "-m", stage.module, *stage.args], cwd=ROOT,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for line in process.stdout:
            handle.write(line)
            lines.append(line.rstrip())
            if verbose:
                log.info("  %s", line.rstrip())
        code = process.wait()
    if code:
        if not verbose:
            for line in lines[-12:]:
                log.error("  %s", line)
        raise SystemExit(f"Stage '{stage.name}' failed with exit code {code}. Full output: {path.relative_to(ROOT)}")


def run(selected, stages, project, *, prefix="", force=False, dry_run=False, verbose=False):
    state, stale = read_state(), set()
    real = [name for s in stages.values() if s.group == "field" for name in s.outputs]
    for number, stage in enumerate(selected, 1):
        label = f"[{number}/{len(selected)}] {stage.name}"
        missing = [name for need in stage.needs if need not in stale for name in stages[need].outputs
                   if digest(name) is None]
        if missing:
            source = next(need for need in stage.needs if set(missing) & set(stages[need].outputs))
            hint = f"python run_pipeline.py {'--pilot ' if prefix else ''}{source}"
            if stages[source].group == "download":
                hint = f"python run_pipeline.py {'--pilot ' if prefix else ''}--download"
            raise SystemExit(f"Stage '{stage.name}' needs {missing[0]}, or a file it lists. Run {hint}")
        key = fingerprint(stage, stages, project)
        outputs = {name: digest(name) for name in stage.outputs}
        if not force and not stale & set(stage.needs) and up_to_date(state.get(prefix + stage.name), key, outputs):
            log.info("%s: up to date", label)
            continue
        if dry_run:
            stale.add(stage.name)
            log.info("%s: would run", label)
            continue
        log.info("%s: %s", label, stage.about)
        protected = {name: digest(name) for name in real} if stage.group == "benchmark" else {}
        state.pop(prefix + stage.name, None)
        save_state(state)
        began = time.monotonic()
        execute(stage, verbose)
        changed = [name for name, value in protected.items() if digest(name) != value]
        if changed:
            raise SystemExit(f"Benchmark stage '{stage.name}' changed real results: {', '.join(changed)}")
        outputs = {name: digest(name) for name in stage.outputs}
        if None in outputs.values():
            absent = [name for name, value in outputs.items() if value is None]
            raise SystemExit(f"Stage '{stage.name}' finished without writing {', '.join(absent)}")
        state[prefix + stage.name] = dict(key=key, outputs=outputs)
        save_state(state)
        log.info("%s: done in %.0fs", label, time.monotonic() - began)


def choose(stages, names, start, download):
    unknown = (set(names) | ({start} if start else set())) - set(stages)
    if unknown:
        raise SystemExit(f"Unknown stage: {', '.join(sorted(unknown))}. Use --list to see them.")
    chosen = list(stages.values())
    if start:
        chosen = chosen[list(stages).index(start):]
    if names:
        chosen = [stage for stage in chosen if stage.name in names]
    blocked = [stage.name for stage in chosen if stage.group == "download" and stage.name in names]
    if blocked and not download:
        raise SystemExit(f"{', '.join(blocked)} uses the network. Add --download to allow it.")
    return [stage for stage in chosen if download or stage.group != "download"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", help="Stages to run (default: all offline stages)")
    parser.add_argument("--from", dest="start", metavar="STAGE", help="Start at this stage")
    parser.add_argument("--pilot", action="store_true", help="Run the small pilot through field tables")
    parser.add_argument("--season", type=int, default=2025, choices=range(2022, 2026), help="Season to run (default: 2025)")
    parser.add_argument("--download", action="store_true", help="Allow stages that use the network")
    parser.add_argument("--force", action="store_true", help="Run stages even when up to date")
    parser.add_argument("--dry-run", action="store_true", help="Show what would run")
    parser.add_argument("--list", action="store_true", help="List the stages and exit")
    parser.add_argument("--verbose", action="store_true", help="Show each stage's output")
    args = parser.parse_args(argv)

    if args.pilot and args.season != 2025:
        parser.error("--pilot is only for 2025")
    os.environ["CROPWATCH_SEASON"] = str(args.season)
    from src.field_selection import read_project
    project = read_project()
    check_settings(project)
    chosen = pilot_stages(project) if args.pilot else STAGES if args.season == 2025 else season_stages()
    stages = {stage.name: stage for stage in chosen}
    if args.list:
        for stage in stages.values():
            print(f"{stage.name:<10} {stage.group:<10} {stage.about}")
        return
    selected = choose(stages, args.stages, args.start, args.download)
    (data_root() / LOGS).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True,
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(data_root() / LOGS / "pipeline.log", encoding="utf-8")])
    if not args.dry_run and any(stage.name in ("catalog", "imagery") for stage in selected):
        from src.auth import SentinelHubAuth
        try:
            SentinelHubAuth()
        except RuntimeError as exc:
            raise SystemExit(f"{exc} See README.md for the setup steps.") from exc
    began = time.monotonic()
    run(selected, stages, project, prefix="pilot:" if args.pilot else "", force=args.force,
        dry_run=args.dry_run, verbose=args.verbose)
    log.info("Finished in %.0fs", time.monotonic() - began)


if __name__ == "__main__":
    main()
