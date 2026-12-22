"""Step 2: download OpenStreetMap features over the Lahore scene into a GeoPackage.

Uses the Overpass API through osmnx. By default the query is pinned to the
OSM state on cfg.OSM_SNAPSHOT (the middle of the imagery window), so labels
describe the same months as the imagery. Needs internet access.

    uv run python scripts/02_download_osm.py
    uv run python scripts/02_download_osm.py --no-snapshot   # current OSM instead
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lulc import config as cfg  # noqa: E402

GEOM_TYPES = {"polygon": ["Polygon", "MultiPolygon"], "line": ["LineString", "MultiLineString"]}


def scene_polygon_wgs84(meta: dict):
    """Footprint of the raster as a lon/lat polygon."""
    from pyproj import Transformer
    from shapely.geometry import Polygon

    a, b, c, d, e, f = meta["transform"]
    w, h = meta["width"], meta["height"]
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    xy = [(a * px + b * py + c, d * px + e * py + f) for px, py in corners]
    tr = Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)
    return Polygon([tr.transform(x, y) for x, y in xy])


# Public Overpass servers. A connect timeout on one usually means that server
# is overloaded or unreachable from your network, so the next one is tried.
OVERPASS_URLS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.private.coffee/api",
]


def set_server(ox, url: str) -> None:
    if hasattr(ox.settings, "overpass_url"):          # osmnx 2.x
        ox.settings.overpass_url = url
    else:                                             # osmnx 1.x
        ox.settings.overpass_endpoint = url
    if hasattr(ox.settings, "overpass_rate_limit"):   # mirrors may lack the /status slot API
        ox.settings.overpass_rate_limit = url == OVERPASS_URLS[0]


def reachable(url: str) -> bool:
    """10-second check so an unreachable server costs seconds, not minutes."""
    import requests
    try:
        requests.get(url + "/status", timeout=10)
        return True
    except Exception:  # noqa: BLE001
        return False


def fetch(ox, polygon, tags, retries=3):
    """Cycle through the Overpass servers; `retries` full rounds."""
    last = RuntimeError("no Overpass server reachable")
    for attempt in range(1, retries + 1):
        for url in OVERPASS_URLS:
            if not reachable(url):
                log(f"    round {attempt} {url.split('/')[2]} unreachable, skipped")
                continue
            set_server(ox, url)
            try:
                return ox.features_from_polygon(polygon, tags)
            except Exception as exc:  # noqa: BLE001  (osmnx raises several types)
                if "InsufficientResponse" in type(exc).__name__:
                    return None
                last = exc
                log(f"    round {attempt} {url.split('/')[2]} failed: {type(exc).__name__}: {str(exc)[:200]}")
                time.sleep(5)
        if attempt < retries:
            time.sleep(30 * attempt)
    raise last


def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)


def set_snapshot(ox, snapshot) -> None:
    if snapshot:
        ox.settings.overpass_settings = '[out:json][timeout:{timeout}][date:"%s"]{maxsize}' % snapshot
    else:
        ox.settings.overpass_settings = "[out:json][timeout:{timeout}]{maxsize}"


def existing_layers() -> set:
    if not cfg.OSM_GPKG.exists():
        return set()
    import pyogrio
    return {str(row[0]) for row in pyogrio.list_layers(cfg.OSM_GPKG)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=cfg.OSM_SNAPSHOT, help="ISO date for Overpass [date:...]")
    ap.add_argument("--no-snapshot", action="store_true", help="use current OSM data for every layer")
    ap.add_argument("--no-fallback", action="store_true",
                    help="fail instead of falling back to current data when a dated query keeps failing")
    ap.add_argument("--fresh", action="store_true", help="delete the GeoPackage and download every layer again")
    ap.add_argument("--timeout", type=int, default=300, help="Overpass timeout per request, seconds")
    ap.add_argument("--layers", nargs="*", default=list(cfg.OSM_LAYERS))
    args = ap.parse_args()
    cfg.ensure_dirs()

    import osmnx as ox

    meta = json.loads(cfg.TILE_META_JSON.read_text(encoding="utf-8"))
    polygon = scene_polygon_wgs84(meta)
    snapshot = None if args.no_snapshot else args.snapshot

    ox.settings.use_cache = True
    ox.settings.log_console = True                    # show osmnx waits/retries in the log
    ox.settings.requests_timeout = args.timeout

    if args.fresh and cfg.OSM_GPKG.exists():
        cfg.OSM_GPKG.unlink()
    info = {}
    if cfg.OSM_META_JSON.exists() and not args.fresh:
        info = json.loads(cfg.OSM_META_JSON.read_text(encoding="utf-8"))
    info.update({"snapshot_requested": snapshot, "osmnx_version": ox.__version__,
                 "footprint_wkt": polygon.wkt, "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"})
    layer_info = info.setdefault("layer_info", {})
    done = existing_layers()

    for name in args.layers:
        spec = cfg.OSM_LAYERS[name]
        if name in done:
            log(f"[{name}] already in GeoPackage, skipped (use --fresh to redo)")
            continue
        log(f"[{name}] tags={spec['tags']} snapshot={snapshot}")
        used = snapshot
        set_snapshot(ox, snapshot)
        try:
            gdf = fetch(ox, polygon, spec["tags"], retries=2 if snapshot else 3)
        except Exception:  # noqa: BLE001
            if not snapshot or args.no_fallback:
                raise
            log(f"[{name}] dated query keeps failing; falling back to current OSM data")
            used = None
            set_snapshot(ox, None)
            gdf = fetch(ox, polygon, spec["tags"], retries=3)
        n = 0
        if gdf is not None and len(gdf):
            gdf = gdf[gdf.geometry.geom_type.isin(GEOM_TYPES[spec["geom"]])]
            cols = [c for c in spec["cols"] if c in gdf.columns]
            gdf = gdf[cols + ["geometry"]].reset_index(drop=True)
            for col in cols:                                  # GPKG wants plain strings
                gdf[col] = gdf[col].astype("string")
            if len(gdf):
                gdf.to_file(cfg.OSM_GPKG, layer=name, driver="GPKG")
            n = int(len(gdf))
        layer_info[name] = {"count": n, "snapshot_used": used, "tags": spec["tags"],
                            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        cfg.OSM_META_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")   # save progress per layer
        log(f"[{name}] {n:,} features (snapshot used: {used})")

    log(f"Wrote {cfg.OSM_GPKG} and {cfg.OSM_META_JSON}")


if __name__ == "__main__":
    main()
