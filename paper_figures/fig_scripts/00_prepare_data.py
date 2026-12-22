"""Collects the inputs of the paper figures into the folder data/, except the network outputs (01_prepare_model_outputs.py).

You only need this script if the project results change. The figure scripts read
data/ alone, so the folder fig_scripts can be moved or shared by itself.

    python 00_prepare_data.py                       # project folder found automatically
    python 00_prepare_data.py --project ../..

The country and province outlines of Figure 1 come from Natural Earth. To rebuild them, download the GeoJSON files
ne_50m_admin_0_countries and ne_10m_admin_1_states_provinces and add --natural-earth <their folder>.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.features import shapes, sieve
from rasterio.transform import Affine

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TILE = 64            # pixels per tile
REFL_MAX = 3000.0    # reflectance shown as white, as in the analysis

# Detail windows of Figure 14 in map metres (EPSG:32643): left, top, side length
DETAILS = {"ravi": (420500, 3489500, 9000), "fringe": (445500, 3484500, 9000)}

# Example tiles of Figure 5: EuroSAT file names and Lahore tile numbers
EUROSAT_EXAMPLES = {"Urban": "Residential_207", "Agricultural": "AnnualCrop_12", "Water": "River_105"}
LAHORE_EXAMPLES = {"Urban": 2183, "Agricultural": 4449, "Water": 4195}


def corrected(rf):
    """Dynamic World tile label with bare ground counted as Urban."""
    f = pd.DataFrame({"Urban": rf.dw_built + rf.dw_bare, "Agricultural": rf.dw_crops,
                      "Natural": rf.dw_trees + rf.dw_grass + rf.dw_flooded_vegetation + rf.dw_shrub_and_scrub,
                      "Water": rf.dw_water, "Other": rf.dw_snow_and_ice})
    return f.idxmax(axis=1).where(f.max(axis=1) >= 0.60, "Mixed")


def human(folder, pattern):
    d = pd.concat([pd.read_csv(p) for p in sorted(folder.glob(pattern))])
    return d.drop_duplicates("tile_id", keep="last").set_index("tile_id").label


def write_rgb(path, rgb, transform, crs):
    with rasterio.open(path, "w", driver="GTiff", width=rgb.shape[1], height=rgb.shape[0], count=3,
                       dtype="uint8", crs=crs, transform=transform, compress="deflate", predictor=2,
                       tiled=True) as dst:
        dst.write(rgb.transpose(2, 0, 1))


def vector_layers(root, tiles):
    """Major roads, rivers near the district and the outline of the test blocks, in EPSG:32643."""
    import geopandas as gpd
    from shapely.geometry import box
    gpkg = root / "data" / "osm" / "lahore_osm.gpkg"
    edge = gpd.read_file(DATA / "district_outline.geojson").set_crs(32643, allow_override=True).buffer(0)
    roads = gpd.read_file(gpkg, layer="roads").to_crs(32643)
    roads = roads[roads.highway.isin(["motorway", "trunk", "primary"])]
    rivers = gpd.read_file(gpkg, layer="waterways").to_crs(32643)
    rivers = rivers[rivers.waterway == "river"]
    test = tiles[tiles.role == "test"]
    blocks = gpd.GeoSeries([box(x - 320, y - 320, x + 320, y + 320) for x, y in zip(test.x, test.y)], crs=32643)
    for name, g in (("major_roads", gpd.clip(roads, edge)[["highway", "geometry"]]), ("rivers", gpd.clip(rivers, edge.buffer(6500))[["geometry"]]),
                    ("test_blocks", gpd.GeoDataFrame(geometry=[blocks.union_all().buffer(0.5)], crs=32643))):
        g = g.copy(); g["geometry"] = g.simplify(15)
        (DATA / f"{name}.geojson").write_text(g.to_json(to_wgs84=False))


def locator_layers(folder):
    """Countries, provinces and the disputed region around Pakistan, in longitude and latitude."""
    import geopandas as gpd
    from shapely.geometry import box
    window = box(52, 15, 92, 46)
    c = gpd.read_file(folder / "ne_50m_admin_0_countries.geojson")
    c = gpd.clip(c[["NAME", "geometry"]], window)
    p = gpd.read_file(folder / "ne_10m_admin_1_states_provinces.geojson")[["name", "adm0_a3", "geometry"]]
    disputed = p[p.name.isin(["Northern Areas", "Azad Kashmir", "Jammu and Kashmir", "Ladakh"]) | (p.adm0_a3 == "KAS")].copy()
    disputed["held"] = disputed.adm0_a3.replace({"KAS": "IND"})
    disputed = disputed.dissolve("held").reset_index()[["held", "geometry"]]
    prov = p[(p.adm0_a3 == "PAK") & ~p.name.isin(["Northern Areas", "Azad Kashmir"])].copy()
    prov["name"] = prov.name.replace({"F.A.T.A.": "Khyber Pakhtunkhwa", "K.P.": "Khyber Pakhtunkhwa", "Baluchistan": "Balochistan", "Sind": "Sindh", "F.C.T.": "Islamabad"})
    prov = prov.dissolve("name").reset_index()[["name", "geometry"]]
    for name, g in (("locator_countries", c), ("locator_provinces", prov), ("locator_disputed", disputed)):
        g = g.copy(); g["geometry"] = g.simplify(0.02)
        (DATA / f"{name}.geojson").write_text(g.to_json())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=HERE.parents[1])
    ap.add_argument("--natural-earth", type=Path, default=None)
    args = ap.parse_args()
    root = args.project
    work, res = root / "work", root / "results" / "lahore_osm"
    DATA.mkdir(exist_ok=True)
    (DATA / "example_tiles").mkdir(exist_ok=True)

    # 1. Satellite scene: full-resolution detail windows and a 20 m overview
    with rasterio.open(root / "data" / "Lahore_Dataset" / "lahore_rgb_2023.tif") as src:
        arr = np.nan_to_num(src.read([1, 2, 3]).astype("float32"))
        t, crs = src.transform, src.crs
    rgb = np.clip(arr / REFL_MAX * 255, 0, 255).astype("uint8").transpose(1, 2, 0)
    for name, (x, y, side) in DETAILS.items():
        c, r, n = int((x - t.c) / t.a), int((t.f - y) / t.a), int(side / t.a)
        write_rgb(DATA / f"detail_{name}_rgb_10m.tif", rgb[r:r + n, c:c + n],
                  t * Affine.translation(c, r), crs)
    h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
    small = rgb[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3)).round().astype("uint8")
    write_rgb(DATA / "lahore_rgb_20m.tif", small, t * Affine.scale(2), crs)

    # 2. Outline of the mapped area, traced from the valid pixels of the scene
    valid = sieve((small.max(axis=2) > 0).astype("uint8"), 5000)
    rings = [g for g, v in shapes(valid, transform=t * Affine.scale(2)) if v == 1]
    ring = max(rings, key=lambda g: len(g["coordinates"][0]))
    (DATA / "district_outline.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:32643"}},
         "features": [{"type": "Feature", "properties": {"name": "Mapped area of Lahore District"},
                       "geometry": {"type": "Polygon", "coordinates": [ring["coordinates"][0]]}}]}))

    # 3. One table with every tile: position, role, free labels and human labels
    tiles = pd.read_csv(work / "tile_index.csv")
    tiles = tiles[tiles.role != "invalid"][["tile_id", "row", "col", "x", "y", "block_id", "role"]].set_index("tile_id")
    rf = pd.read_csv(work / "reference_fractions.csv")
    tiles["osm_label"] = pd.read_csv(work / "osm_labels.csv").set_index("tile_id").osm_label
    tiles["dw_label"] = pd.read_csv(work / "gold_labels.csv").set_index("tile_id").label_final
    tiles["dw_corrected"] = pd.Series(corrected(rf).values, index=rf.tile_id)
    tiles["human_sample_1"] = human(work / "dw_check" / "returned", "*.csv")
    tiles["human_sample_2"] = human(work / "independent_check" / "returned", "labels_R*.csv")
    tiles.to_csv(DATA / "tiles.csv")

    # 4. Result tables and the final map
    shutil.copy(res / "zero_shot_predictions.csv", DATA)
    shutil.copy(res / "finetune_curves_v2.csv", DATA / "training_runs.csv")
    shutil.copy(res / "independent_check_curves_runs.csv", DATA / "training_runs_second_sample.csv")
    shutil.copy(res / "map" / "lahore_landcover.tif", DATA / "lahore_landcover_160m.tif")
    pd.Series(json.loads((res / "map" / "map_summary.json").read_text())["area_km2"], name="km2").rename_axis(
        "class").to_csv(DATA / "mapped_area.csv")

    # 5. Example tiles
    for cls, name in EUROSAT_EXAMPLES.items():
        shutil.copy(root / "data" / "Eurosat_Dataset" / f"{name}.jpg", DATA / "example_tiles" / f"eurosat_{cls}.jpg")
    for cls, tile_id in LAHORE_EXAMPLES.items():
        r, c = tiles.loc[tile_id, ["row", "col"]].astype(int)
        Image.fromarray(rgb[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]).save(
            DATA / "example_tiles" / f"lahore_{cls}.png")
    # 6. Layers of the study area map
    vector_layers(root, tiles)
    if args.natural_earth:
        locator_layers(args.natural_earth)
    print("Data ready in", DATA)


if __name__ == "__main__":
    main()
