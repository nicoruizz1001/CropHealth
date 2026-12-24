# CropWatch

CropWatch finds corn fields whose satellite greenness falls behind nearby corn fields. It covers 79 fields around Ames, Iowa, for the 2025 season, using free Sentinel-2 imagery and USDA field data.

An alert means "look here". It is not a diagnosis: late planting, early maturity, harvest and missed cloud can all cause one, and no field in this project has a verified stress record.

![Peer comparison for every field and ten-day period](results/v2/anomaly_map.png)

## Results

- **Alerts.** 35 field periods were flagged in June–August 2025, covering 24 fields. Nine fields had persistent alerts, meaning two or more ten-day periods in a row.
- **Method.** A simple statistical rule is the default. Isolation Forest was tested and not adopted: with 34 reviews each, it newly caught 32% of synthetic declines, against 51% for the rule.
- **Example.** The [case study](docs/case_study.md) follows one flagged field and its unflagged neighbor.

These benchmark figures come from artificial declines in one season. They measure sensitivity, not how often an alert is right.

## How it works

```mermaid
flowchart LR
    A[USDA fields and crop pixels] --> C[79 corn fields]
    B[Sentinel-2 imagery, 75 dates] --> D[Cloud mask and NDVI]
    C --> E[Field values and ten-day medians]
    D --> E
    E --> F[Comparison with peer fields]
    F --> G[Alerts, maps, case study]
    E --> H[Benchmark with synthetic declines]
    H --> I[Method comparison]
```

1. **Fields.** Keep USDA field boundaries of at least 5 ha where at least 90% of pixels are corn, inset by 10 m.
2. **Imagery.** Mask cloud, shadow and haze. Compute NDVI, a measure of green vegetation, at 10 m.
3. **Field values.** Take each field's median NDVI per image, reject images with less than 80% clear pixels, then take ten-day medians.
4. **Alerts.** Compare each field with the median of the other corn fields in the same ten days. Flag it when its NDVI is at least 0.10 lower and its robust Z is −2 or below. The second flag in a row makes the alert persistent.
5. **Benchmark.** Inject artificial declines into copies of held-out fields and count how many each method catches at equal review workload. The copies are kept in separate files and never reach the real alerts.

The settings are in [`config/project.yaml`](config/project.yaml).

## Install

Requires Python 3.11. Tested on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests need no downloads or credentials.

## Set up imagery access

Downloading imagery needs a free [Copernicus Data Space](https://dataspace.copernicus.eu/) account. USDA data needs none.

1. In the [Sentinel Hub dashboard](https://shapps.dataspace.copernicus.eu/dashboard/), create an OAuth client under your user settings.
2. Copy `.env.example` to `.env` and fill in the client ID and secret. Git ignores `.env`.
3. Run `python -m src.check_catalog_access` to test it.

## Run

Start with the pilot: four dates, and field tables for five fields.

```powershell
python run_pipeline.py --pilot --download
```

Then run the full season. It downloads 75 dates, about 1.4 GB and 1,600 processing units, so check your [quota](https://documentation.dataspace.copernicus.eu/Quotas.html) first.

```powershell
python run_pipeline.py --download
```

Once the data is local, everything runs offline:

| Command | What it does |
| --- | --- |
| `python run_pipeline.py` | Run every offline stage that is out of date |
| `python run_pipeline.py --dry-run` | Show what would run |
| `python run_pipeline.py --list` | List the stages |
| `python run_pipeline.py detect report` | Run chosen stages |
| `python run_pipeline.py --from benchmark` | Run from one stage onward |

A stage is skipped only when its settings, code, inputs and outputs are unchanged, so an interrupted run continues where it stopped. Logs are in `data/interim/logs/`. With `--download`, files are fetched once, then again only if they go missing or their code or settings change.

The [scene list](data/scenes.csv) gives the exact product and checksum for every date used here.

## Evaluation

Fields within 50 m of each other were held out together in five folds. Each method reviewed 34 of 685 field periods. Ranges are 95% intervals from resampling groups of neighboring fields.

| Method | Declines newly caught | Caught two periods in a row |
| --- | ---: | ---: |
| Robust Z only | 72% [70, 76] | 57% [53, 66] |
| **Statistical rule (default)** | 51% [49, 56] | 43% [40, 52] |
| NDVI gap only | 38% [37, 41] | 36% [34, 41] |
| Isolation Forest | 32% [30, 36] | 25% [22, 32] |

**Why not robust Z alone?** It scores highest, but when peers are nearly identical it flags tiny differences: 12 of its 34 reviews had gaps smaller than 0.10 NDVI. The rule requires a meaningful gap as well.

These results are exploratory, because the 2025 data had already been inspected when the design was chosen. The [technical notes](data/README.md) cover the original frozen benchmark, the corrections made since, and every check.

## Limitations

- **One season.** The thresholds were chosen and tested on 2025 data. Another season is needed to confirm them.
- **No ground truth.** Nobody visited these fields, so the share of correct alerts is unknown.
- **Cloud.** 233 of 1,738 field periods have no usable image, and some thin cloud still gets through. Alerts based on one or two images are weak evidence.
- **Relative only.** A problem affecting every field equally does not show up.
- **Estimated inputs.** USDA boundaries and crop types can be wrong, and the field list was built after the season.
- **Neighbors are alike.** One group holds 35 of the 79 fields, so the intervals are approximate.

## Repository

| Path | Contents |
| --- | --- |
| `run_pipeline.py` | Runs the pipeline |
| `src/`, `tests/` | Pipeline code and tests |
| `config/` | Settings and study area |
| `notebooks/` | Field selection, NDVI and season checks |
| `data/sample/` | Tables for the five pilot fields ([data dictionary](docs/data_dictionary.md)) |
| `results/v2/` | Current results. Start with `overview.html` |
| `results/` | Original benchmark, frozen at tag `benchmark-v1` |

Large files under `data/raw`, `data/interim` and `data/processed` stay out of Git and can be regenerated with the commands above.

## Data and credits

- **Sentinel-2 Level-2A**, via the Copernicus Data Space Ecosystem. This repository contains modified Copernicus Sentinel data 2025. [Legal notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
- **Crop Sequence Boundaries 2018–2025**, released March 27, 2026. [USDA National Agricultural Statistics Service](https://www.nass.usda.gov/research-and-science/crop-sequence-boundaries).
- **Cropland Data Layer 2025, 10 m**, released February 27, 2026. [USDA National Agricultural Statistics Service](https://www.nass.usda.gov/research-and-science/cropland/release).

Neither Copernicus nor USDA endorses this project.
