# Figure scripts

Each script draws one figure of the paper from the files in `data/` and saves it as a PNG (500 dpi, 7.2 inches wide) in `../Figures`.

| Script | Figure | Data used |
|---|---|---|
| `figure1_study_area.py` | 1, study area and test design | `locator_*.geojson`, `lahore_rgb_20m.tif`, `district_outline.geojson`, `test_blocks.geojson`, `major_roads.geojson`, `rivers.geojson`, `tiles.csv` |
| `figure2_workflow.py` | 2, flowchart | none, drawn in code |
| `figure3_network.py` | 3, network diagram | `example_tiles/` |
| `figure4_learning_curves.py` | 4, learning curves | `training_history.csv` |
| `figure5_example_tiles.py` | 5, example tiles | `example_tiles/` |
| `figure6_confusion.py` | 6, confusion matrices | `model_scores.csv`, `lahore_landcover_160m.tif`, `tiles.csv` |
| `figure7_feature_space.py` | 7, feature space (t-SNE) | `feature_embedding.csv` |
| `figure8_confidence.py` | 8, confidence and accuracy | `model_scores.csv` |
| `figure9_gradcam.py` | 9, Grad-CAM maps | `gradcam.npz`, `gradcam.csv` |
| `figure10_free_label_maps.py` | 10, maps of the free labels | `tiles.csv`, `district_outline.geojson` |
| `figure11_label_errors.py` | 11, Dynamic World against human labels | `tiles.csv` |
| `figure12_training_labels.py` | 12, number of training labels | `training_runs.csv`, `training_runs_second_sample.csv` |
| `figure13_land_cover_map.py` | 13, final map | `lahore_landcover_160m.tif`, `mapped_area.csv`, `district_outline.geojson` |
| `figure14_map_details.py` | 14, details of the map | `detail_*_rgb_10m.tif`, `lahore_landcover_160m.tif` |

`style.py` holds the colours, fonts, north arrow, scale bar and output resolution shared by all figures.
`run_all_figures.py` draws all fourteen. The two `prepare` scripts refill `data/` and are only needed if the results change:
`00_prepare_data.py` copies the project results, and `01_prepare_model_outputs.py` runs the three saved EuroSAT models again (needs PyTorch and scikit-learn).

## Run

From the project folder:

    uv run python paper_figures/fig_scripts/run_all_figures.py

Needs numpy, pandas, matplotlib, rasterio, pyproj and Pillow (geopandas only for `00_prepare_data.py`), which the project environment already has.

## Data

- `tiles.csv`: 4,113 tiles with position (EPSG:32643, metres), role, free labels and both sets of human labels (main interpreter).
- `lahore_rgb_20m.tif`, `detail_*_rgb_10m.tif`: Sentinel-2 composite, January to March 2026, reflectance 0 to 3,000 scaled to 0 to 255.
- `district_outline.geojson`: edge of the valid pixels of the composite, not an official boundary file.
- `lahore_landcover_160m.tif`: 0 Urban, 1 Agricultural, 2 Natural, 3 Water, 4 Other, 255 no data.
- `locator_*.geojson`: country and province outlines from Natural Earth (public domain), simplified. Jammu and Kashmir is kept as a separate disputed region.
- `major_roads.geojson`, `rivers.geojson`: motorways, trunk and primary roads, and rivers near the district, from OpenStreetMap.
- `training_runs.csv`: one row per training run; `h_acc4_w` is the accuracy shown (first human sample).
- `training_runs_second_sample.csv`: the same experiment, repeated with the same seeds; `acc4_w` is the accuracy in the second human sample.
- `training_history.csv`: loss per epoch of every network, read from the training logs.
- `model_scores.csv`: predicted class and confidence of the three source models for the EuroSAT test images and human sample 1. `confidence` is the summed probability of the predicted shared class; `weight` is the stratum weight.
- `feature_embedding.csv`: joint t-SNE of the 2,048 features of the seed 42 model. `feature_neighbours.csv`: classes of the 10 most similar EuroSAT images of each Lahore tile.
- `gradcam.npz`, `gradcam.csv`: Grad-CAM maps of the seed 42 model for the tile of median confidence in each class.
- `zero_shot_predictions.csv`: predictions as first recorded by step 06, kept as a check.
- `fonts/`: Inter, under the SIL Open Font License.

Satellite images are brightened or lightened in Figures 1, 9 and 14 for display only. The tiles in Figure 5 are shown unchanged.
Sources: Copernicus Sentinel-2 data 2026; Google Dynamic World V1 (CC BY 4.0); OpenStreetMap contributors (ODbL); EuroSAT.
