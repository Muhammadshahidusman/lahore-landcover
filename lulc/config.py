"""Single source of truth: paths, taxonomy, thresholds and OSM tag rules.

Every decision that changes a result lives in this file, so the methods
section of the paper can be written straight from it.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EUROSAT_DIR = DATA_DIR / "Eurosat_Dataset"
LAHORE_TIF = DATA_DIR / "Lahore_Dataset" / "lahore_rgb_2023.tif"  # file name says 2023, content is Jan-Mar 2026
OSM_DIR = DATA_DIR / "osm"
OSM_GPKG = OSM_DIR / "lahore_osm.gpkg"
OSM_META_JSON = OSM_DIR / "download_meta.json"

WORK_DIR = ROOT / "work"
REVIEW_DIR = WORK_DIR / "review"
TILE_INDEX_CSV = WORK_DIR / "tile_index.csv"
TILE_META_JSON = WORK_DIR / "tile_meta.json"
OSM_LABELS_CSV = WORK_DIR / "osm_labels.csv"
GOLD_LABELS_CSV = WORK_DIR / "gold_labels.csv"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "lahore_osm"


def ensure_dirs() -> None:
    for p in (OSM_DIR, WORK_DIR, REVIEW_DIR, MODELS_DIR, RESULTS_DIR):
        p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Imagery
# ---------------------------------------------------------------------------
IMAGERY_WINDOW = ("2026-01-01", "2026-03-30")   # from lahore_data_acquisition.ipynb
OSM_SNAPSHOT = "2026-02-15T00:00:00Z"            # middle of the imagery window
REFL_MAX = 3000.0                                # reflectance mapped to 255 (same as the old patch notebook)
TILE = 64                                        # pixels, 640 m at 10 m GSD

# ---------------------------------------------------------------------------
# Spatial split
# ---------------------------------------------------------------------------
BLOCK_TILES = 8          # 8 x 8 tiles = 5.12 km blocks
BUFFER_TILES = 1         # pool tiles touching a test tile are dropped
TEST_BLOCK_FRAC = 0.30
MIN_VALID_FRAC = 0.95    # tiles with less valid imagery are excluded everywhere
SEED = 42

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
EUROSAT_TO_BIN = {
    "Residential": "Urban", "Industrial": "Urban", "Highway": "Urban",
    "AnnualCrop": "Agricultural", "PermanentCrop": "Agricultural", "Pasture": "Agricultural",
    "Forest": "Natural", "HerbaceousVegetation": "Natural",
    "River": "Water", "SeaLake": "Water",
}
BINS = ["Urban", "Agricultural", "Natural", "Water"]   # classes EuroSAT can express
TAXONOMY = BINS + ["Other"]                            # Other: bare, fallow, quarry, brownfield...
GOLD_CHOICES = TAXONOMY + ["Mixed", "Unusable"]        # hand-label options

# ---------------------------------------------------------------------------
# OSM to taxonomy rules (tag values; anything not listed is ignored)
# ---------------------------------------------------------------------------
PRIORITY = ["Water", "Urban", "Other", "Agricultural", "Natural"]   # overlap resolution
OSM_MIN_FRAC = 0.60      # a tile gets a weak label only if one class covers >= 60%
BUILDING_BUFFER_M = 12.0  # fills the gaps between houses in dense neighbourhoods

LANDUSE_RULES = {
    "Urban": {"residential", "commercial", "industrial", "retail", "institutional", "garages", "railway"},
    "Agricultural": {"farmland", "orchard", "vineyard", "meadow", "farmyard",
                     "greenhouse_horticulture", "plant_nursery", "allotments"},
    "Natural": {"forest", "grass", "village_green"},
    "Water": {"reservoir", "basin"},
    "Other": {"brownfield", "construction", "quarry", "landfill", "greenfield"},
}
NATURAL_RULES = {
    "Natural": {"wood", "scrub", "grassland", "heath", "wetland"},
    "Water": {"water", "bay"},
    "Other": {"bare_rock", "sand", "scree", "mud", "beach", "shingle"},
}
LEISURE_NATURAL = {"park", "garden", "nature_reserve"}

# Linear features are buffered to a plausible full width in metres.
ROAD_WIDTH_M = {
    "motorway": 25, "trunk": 20, "primary": 16, "secondary": 12, "tertiary": 10,
    "unclassified": 7, "residential": 6,
    "motorway_link": 10, "trunk_link": 10, "primary_link": 10,
    "secondary_link": 8, "tertiary_link": 8,
}
WATERWAY_WIDTH_M = {"river": 40, "canal": 20, "stream": 6, "drain": 6}

# Overpass queries, one GeoPackage layer each. geom: which geometry types to keep.
OSM_LAYERS = {
    "landuse":   {"tags": {"landuse": True}, "geom": "polygon", "cols": ["landuse"]},
    "natural":   {"tags": {"natural": True}, "geom": "polygon", "cols": ["natural", "water"]},
    "water":     {"tags": {"water": True}, "geom": "polygon", "cols": ["water", "natural"]},
    "leisure":   {"tags": {"leisure": sorted(LEISURE_NATURAL)}, "geom": "polygon", "cols": ["leisure"]},
    "buildings": {"tags": {"building": True}, "geom": "polygon", "cols": ["building"]},
    "roads":     {"tags": {"highway": sorted(ROAD_WIDTH_M)}, "geom": "line", "cols": ["highway"]},
    "waterways": {"tags": {"waterway": sorted(WATERWAY_WIDTH_M)}, "geom": "line", "cols": ["waterway"]},
}
