# Data licences

The code (`lulc/`, `scripts/`, `tests/`, `notebooks/`, the `.py` files in `paper_figures/fig_scripts/`) is under the MIT licence, see `LICENSE`.
The data files are under the licences below.

## CC BY 4.0: labels, results, map and figures

Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/legalcode

Copyright (c) 2026 Muhammad Shahid Usman. Covers every data file not listed under the other headings, in particular:

- `work/tile_index.csv`, `work/tile_meta.json`
- the human labels and tile sheets in `work/dw_check/`, `work/independent_check/` and `work/natural_recheck/`
- `work/gold_labels.csv` and `work/reference_fractions.csv`, derived from Google Dynamic World V1 (CC BY 4.0)
- `results/lahore_osm/`, including the land cover map in `results/lahore_osm/map/`
- `paper_figures/Figures/` and the files in `paper_figures/fig_scripts/data/` not listed below

Attribution: name the author and this repository. Files derived from Dynamic World or Sentinel-2 also need the attributions below.

## ODbL 1.0: files derived from OpenStreetMap

Open Database License 1.0, https://opendatacommons.org/licenses/odbl/1-0/

© OpenStreetMap contributors. Covers:

- `work/osm_labels.csv`
- `data/osm/download_meta.json`
- `paper_figures/fig_scripts/data/major_roads.geojson`
- `paper_figures/fig_scripts/data/rivers.geojson`

## Third-party data kept under its own terms

- **Copernicus Sentinel-2.** The image crops in `paper_figures/fig_scripts/data/` (`lahore_rgb_20m.tif`, `detail_*_rgb_10m.tif`, `example_tiles/lahore_*.png`) contain modified Copernicus Sentinel data 2026.
- **Google Dynamic World V1.** CC BY 4.0. Attribution: Dynamic World V1, produced by Google and the World Resources Institute.
- **EuroSAT.** `paper_figures/fig_scripts/data/example_tiles/eurosat_*.jpg` are three images from EuroSAT (Helber et al., 2019), see https://github.com/phelber/EuroSAT for its licence.
- **Natural Earth.** `locator_*.geojson` are simplified from Natural Earth, public domain.
- **Inter font.** `paper_figures/fig_scripts/data/fonts/` is under the SIL Open Font License 1.1, see `Inter_LICENSE.txt` there.
