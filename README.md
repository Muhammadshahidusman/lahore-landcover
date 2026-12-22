# Lahore land cover from free labels

How well does a land cover classifier trained on EuroSAT (European Sentinel-2 tiles) work in Lahore, Pakistan, and can free label sources replace hand labelling there?

The study cuts a Sentinel-2 RGB composite of Lahore District (January to March 2026, 10 m) into 64 × 64 pixel tiles (640 m) and works with five classes: Urban, Agricultural, Natural, Water and Other. It then:

1. trains ResNet50 models on EuroSAT and applies them to Lahore without any Lahore labels (zero-shot);
2. measures how good two free label sources are, OpenStreetMap and Google Dynamic World, against blind human labels;
3. fine-tunes models on free labels only, at several label budgets;
4. draws a wall-to-wall land cover map of the district at 160 m from free labels only.

Test tiles come from spatial blocks (8 × 8 tiles, 5.12 km) that are kept apart from the training pool, and confidence intervals come from a bootstrap over these blocks.

## Folder layout

```
lulc/                  shared code: config (paths, classes, thresholds, OSM tag rules), tiles, OSM, models, metrics
scripts/               the pipeline, steps 01 to 15 (see below)
tests/test_core.py     unit tests for the split, labels and statistics
notebooks/             lahore_data_acquisition.ipynb: Sentinel-2 composite from Google Earth Engine
work/
  tile_index.csv       every tile: grid position, spatial block, role (test / pool / buffer / invalid), coordinates
  tile_meta.json       grid of the composite: CRS, transform, size, tile and split settings
  osm_labels.csv       OpenStreetMap class fractions and weak label per tile
  reference_fractions.csv  Dynamic World class fractions per tile
  gold_labels.csv      Dynamic World reference label per tile
  dw_check/            human sample 1: tile sheet and returned labels
  independent_check/   human sample 2: tile sheet and returned labels of both interpreters
  natural_recheck/     blind recheck of 40 tiles of sample 1
results/lahore_osm/    all result tables (CSV, JSON)
  map/                 final land cover map (GeoTIFF, PNG), area per class, map summary
data/osm/download_meta.json   what was downloaded from OpenStreetMap, and when
paper_figures/
  fig_scripts/         one script per figure, plus the small input files they read (data/)
  Figures/             the figures as PNG
```

The large inputs are not in the repository: EuroSAT, the Sentinel-2 composite, the OpenStreetMap GeoPackage and the trained models (`*.pth`). The section *Getting the data* explains how to get them.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.10.

```
uv sync
```

`pyproject.toml` installs PyTorch 1.13.1 built for CUDA 11.7. Steps 05, 06, 07 and 10 train or run networks and are meant for a GPU. Everything else, including the tests and the figures, runs on a CPU.

Earth Engine steps read the project ID from an environment variable. Put it in a `.env` file in the project folder (it is git-ignored):

```
GEE_PROJECT_ID=your-earth-engine-project
```

Run the tests:

```
uv run python tests/test_core.py
```

## Getting the data

**EuroSAT.** Download the RGB version (27,000 JPEG tiles, 64 × 64 px, 10 classes) from https://github.com/phelber/EuroSAT. Put all JPEGs in one flat folder, `data/Eurosat_Dataset/`, named `<Class>_<id>.jpg` (for example `AnnualCrop_12.jpg`).

**Sentinel-2 composite.** Run `notebooks/lahore_data_acquisition.ipynb`. It takes `COPERNICUS/S2_SR_HARMONIZED` from 2026-01-01 to 2026-03-30, keeps scenes under 10 % cloud, masks clouds with the QA60 band, takes the median of bands B4, B3 and B2, and exports it to Google Drive at 10 m in EPSG:32643. The notebook reads the district boundary from an Earth Engine asset, `projects/<GEE_PROJECT_ID>/assets/Lahore_Project/District_Lahore`: upload your own boundary there, or change `ASSET_PATH`. The boundary is Lahore District (administrative level 2) from the OCHA Common Operational Datasets (COD-AB), Humanitarian Data Exchange, https://data.humdata.org/dataset/cod-ab-pak, licence CC BY-IGO. Save the export as `data/Lahore_Dataset/lahore_rgb_2023.tif`. The file name says 2023, but the imagery is from January to March 2026.

**OpenStreetMap.** `scripts/02_download_osm.py` downloads the features into `data/osm/lahore_osm.gpkg` through the Overpass API. By default it asks for the OSM state of 2026-02-15, the middle of the imagery window. According to `data/osm/download_meta.json`, the labels in this repository were built from current OSM data downloaded on 2026-10-13 (no snapshot date). OSM keeps changing, so a new download will not match exactly.

**Dynamic World.** `scripts/04b_reference_labels.py` reads `GOOGLE/DYNAMICWORLD/V1` on Earth Engine for the same months. You need an Earth Engine login.

**Natural Earth.** Only needed to rebuild the locator map of Figure 1 (see `paper_figures/fig_scripts/00_prepare_data.py`). The simplified outlines are already in `paper_figures/fig_scripts/data/`.

## Pipeline

Run from the project folder, in this order. Every `work/` and `results/` file in the repository comes from one of these steps.

| Step | Command | What it does |
|---|---|---|
| 01 | `uv run python scripts/01_build_tile_index.py` | tile grid, spatial blocks, test and pool roles |
| 02 | `uv run python scripts/02_download_osm.py` | download OpenStreetMap (`--no-snapshot` for current data) |
| 03 | `uv run python scripts/03_build_osm_labels.py` | OSM class fractions and weak labels per tile |
| 04b | `uv run python scripts/04b_reference_labels.py` | Dynamic World reference labels per tile (Earth Engine) |
| 04c | `uv run python scripts/04c_dw_check.py build` then `score` | human sample 1: blind labelling pages, then scores |
| 05 | `uv run python scripts/05_train_eurosat.py --seeds 42 43 44` | train the EuroSAT models (GPU) |
| 06 | `uv run python scripts/06_zero_shot_eval.py` | EuroSAT models in Lahore without Lahore labels |
| 07 | `uv run python scripts/07_finetune_curves.py` | fine-tuning with free labels at several budgets (GPU, long) |
| 08 | `uv run python scripts/08_osm_label_quality.py` | OSM label coverage and agreement |
| 09 | `uv run python scripts/09_plot_results.py` | label-efficiency plot |
| 10 | `uv run python scripts/10_make_map.py` | final land cover map (GPU) |
| 11 | `uv run python scripts/11_paper_outputs.py` | collects tables, figures and maps into `new_Result/` |
| 13 | `uv run python scripts/13_paper_tables.py` | formatted tables |
| 14 | `uv run python scripts/14_independent_check.py build` then `score` | human sample 2 on fresh test tiles, two interpreters |
| 15 | `uv run python scripts/15_natural_recheck.py build` then `score` | blind recheck of 40 tiles of sample 1 |

`scripts/04_review_set.py` (`build` / `merge`) is an alternative to step 04b for a fully hand-labelled reference set. It was not used for the results here, and `merge` overwrites `work/gold_labels.csv`. Step 07 was repeated with `--save-preds` and the same seeds (`finetune_curves_v3.csv`, `finetune_preds.csv`), and `uv run python scripts/14_independent_check.py curves` scores those runs on sample 2 (`independent_check_curves.csv`, `independent_check_curves_runs.csv`).

The `build` commands write HTML labelling pages. An interpreter labels the tiles on the page without seeing any free label or model output, and exports a CSV into the `returned/` folder. `score` then reads these CSVs.

## Figures

```
uv run python paper_figures/fig_scripts/run_all_figures.py
```

This redraws all 14 figures into `paper_figures/Figures/` from `paper_figures/fig_scripts/data/` alone. It needs no GPU, no models and no large data. `paper_figures/fig_scripts/README.md` lists which data each figure uses, and explains the two `prepare` scripts that refill `data/` when the results change.

## Main results

All numbers are read from the files named. Accuracies against human labels are re-weighted to the whole test set, because the human samples are stratified by Dynamic World class.

**EuroSAT models** (`eurosat_indomain.csv`). On EuroSAT's own random test split, three ResNet50 seeds reach 98.84 % to 98.86 % accuracy. EuroSAT has no coordinates, so this split is random, not spatial.

**Zero-shot in Lahore** (`zero_shot_summary.csv`, four classes, scored against the Dynamic World reference labels of the test tiles, mean ± SD of 3 seeds). With EuroSAT channel statistics, the models reach 54.4 % ± 3.9 %, 44.5 points below their EuroSAT accuracy. Standardising the input with Lahore's own channel statistics, which needs no labels, raises this to 91.9 % ± 1.8 %, 7.0 points below.

**Against blind human labels** (`natural_recheck.csv`, columns `n_first` and `acc_w_first`, for sample 1; `independent_check.csv` for sample 2; `n` = tiles scored):

| Labels or model | Sample 1: n | Sample 1: accuracy | Sample 2: n | Sample 2: accuracy [95 % CI] |
|---|---|---|---|---|
| Dynamic World as published | 163 | 71.5 % | 160 | 81.3 % [70.1, 90.2] |
| Dynamic World, bare counted as Urban | 180 | 80.9 % | 171 | 90.4 % [84.7, 95.6] |
| OpenStreetMap | 20 | 80.3 % | 21 | 95.3 % [80.1, 100] |
| Final map, 4 classes | 173 | 83.5 % | 187 | 86.4 % [80.2, 92.3] |
| Final map, 5 classes | 194 | 73.8 % | 189 | 85.3 % [78.5, 91.7] |
| Zero-shot, EuroSAT statistics (mean of 3 seeds) | 173 | 39.0 % | 187 | 48.3 % |
| Zero-shot, Lahore statistics (mean of 3 seeds) | 173 | 79.0 % | 187 | 83.7 % |

In sample 1, Dynamic World's 95 % CI is [59.1, 81.6], and its kappa is 0.43 (`dw_check_summary.json`). Of the 40 tiles that Dynamic World calls Other (its bare ground class), the interpreter put only 2.5 % in Other (`dw_check_per_class.csv`). This led to the rule "bare counts as Urban". Sample 2 was drawn afterwards from test tiles that played no part in choosing the rule.

**OpenStreetMap labels** (`osm_label_quality.csv`). With the default threshold (one class covers at least 60 % of the tile), OSM labels only 433 of 3,738 reference tiles (11.6 %). Where it gives a label, it agrees with the Dynamic World reference on 94.5 % of 385 tiles [89.4, 98.3]. A stricter threshold raises agreement and lowers coverage: at 80 %, 7.6 % coverage and 96.5 % agreement.

**Fine-tuning on free labels** (`finetune_curves_v2.csv`, four-class weighted accuracy against human sample 1, mean of 3 seeds). With Dynamic World labels (bare counted as Urban), ImageNet and EuroSAT starting weights and the random forest baseline all score 82.4 % to 84.6 % at every budget from 25 to 1,000 training tiles. In sample 1, more free labels did not raise accuracy. On sample 2 (`independent_check_curves.csv`), with 1,000 corrected tiles, EuroSAT weights reached 89.3 %, ImageNet weights 88.4 % and the random forest 83.9 %.

**Final map** (`map/map_summary.json`, `map/area_by_class.csv`). The map was trained on 2,248 pool tiles with Dynamic World labels (bare counted as Urban), starting from ImageNet weights, and is written at 160 m. It covers 1,762.9 km²:

| Class | km² | Share |
|---|---|---|
| Urban | 791.4 | 44.9 % |
| Agricultural | 936.6 | 53.1 % |
| Natural | 10.6 | 0.6 % |
| Water | 24.3 | 1.4 % |
| Other | 0.0 | 0.0 % |

Against human sample 1, the map finds 95.3 % of Urban tiles and 100 % of Agricultural tiles, and none of the Natural, Water or Other tiles (`map_vs_human` in `map_summary.json`). The training set held only 5 Natural and 5 Water tiles, and no Other tiles.

## Label reliability

The human labels are the reference for every accuracy above, so their reliability limits what the results can show.

- **Sample 2.** A second interpreter labelled a random 100 of the 200 tiles. The two interpreters agreed on 80 of 100 tiles (Cohen's kappa 0.66, `independent_check_agreement.json`).
- **Sample 1.** 40 tiles were rechecked blind: the 19 tiles first labelled Natural, mixed with 21 others. The two interpreters agreed on 13 of the 40. Most tiles first labelled Natural were relabelled Agricultural (`natural_recheck_labels.csv`).

The first labels of sample 1 remain the main result. The recheck covers only part of the sample, and mainly one class, so its recalculated accuracies (`acc_w_recheck` in `natural_recheck.csv`) are a sensitivity check only. **Natural, Water and Other are not reliable**, neither in the human labels nor in the map: they are rare in the samples, most tiles first labelled Natural changed class in the recheck, and the map finds none of them in sample 1. Only Urban and Agricultural are well supported.

## Data sources and licences

- **Copernicus Sentinel-2**: contains modified Copernicus Sentinel data 2026, free and open under the Copernicus data licence. Used for the composite and the image crops in `paper_figures/fig_scripts/data/`.
- **Google Dynamic World V1**: CC BY 4.0. Used in `work/reference_fractions.csv`, `work/gold_labels.csv` and the results derived from them.
- **OpenStreetMap**: © OpenStreetMap contributors, Open Database License (ODbL) 1.0. Used in `work/osm_labels.csv`, `major_roads.geojson` and `rivers.geojson`.
- **EuroSAT** (Helber et al., 2019): see https://github.com/phelber/EuroSAT for its licence. Only three EuroSAT images are included, in `paper_figures/fig_scripts/data/example_tiles/`.
- **Natural Earth**: public domain. Used for the locator outlines of Figure 1.
- **Inter** font: SIL Open Font License, see `paper_figures/fig_scripts/data/fonts/Inter_LICENSE.txt`.

## Licence

- Code: MIT, see `LICENSE`.
- Labels, results, map and figures: CC BY 4.0.
- Files derived from OpenStreetMap (`work/osm_labels.csv`, `data/osm/download_meta.json`, `major_roads.geojson`, `rivers.geojson`): ODbL 1.0.

`LICENSE-DATA.md` lists which file falls under which licence, and the third-party terms above.
