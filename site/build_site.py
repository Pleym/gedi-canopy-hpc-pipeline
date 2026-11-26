"""Build the self-contained GEDI France page (index.html at the project root).

Inputs: site/data/{gedi_points.npz, outlines.json, stats.json}, written by pipeline/06_export_web.py and
versioned, and figs/03_zoom_fontainebleau.jpg (the step 3 check against IGN LiDAR HD). Needs only NumPy and
Pillow, so it runs on a laptop without the HPC data:
  python site/build_site.py
"""
from __future__ import annotations

import base64
import json
import math
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "site/data"
TEMPLATE = ROOT / "site/site.template.html"
OUTPUT = ROOT / "index.html"
FIGURE = ROOT / "figs/03_zoom_fontainebleau.jpg"
PLACEHOLDERS = ("/*__DATA__*/null", "/*__BLOBS__*/null", "/*__IMAGES__*/null")
LAND_WIDTH_PX = 1024
OUTLINE_PAD_DEG = 2.0  # same margin as outlines() in 06_export_web.py
KM_PER_DEG_LAT, KM_PER_DEG_LON_EQ = 110.57, 111.32
LAND_FRANCE, LAND_NEIGHBOUR = 255, 110
# Numbers quoted on the page, each from a log of this project (see PROMPT_PROJET.md steps).
FACTS = {
    "granules": 7661, "granules_leaf_on": 3373,  # 01_list_granules.py, NASA CMR, 26 Nov 2026
    "raw_shots": 387_944_291,  # job 841747 log: sum of raw shots in the download bbox, all beams
    "subset_mb": 13, "granule_gb": 1.5,  # one-granule Harmony test against the full granule
    "job": {"id": "841747", "elapsed": "6 h 04 min", "node": "romeo-c022"},  # sacct
    "mask_km2": 544_232,  # 04_static_map.py log: France mask, Natural Earth 1:10M
    "validation": [  # 03_visual_check.py log: GEDI rh98 against the LiDAR HD canopy height model
        {"site": "Fontainebleau", "kind": "oak and beech, flat", "n": 5699, "r": 0.81, "bias": 3.0, "mae": 4.0},
        {"site": "Landes", "kind": "maritime pine and clear-cuts, flat", "n": 7383, "r": 0.87, "bias": 2.2,
         "mae": 3.0},
    ],
}
PLACES = [
    *({"kind": "city", "name": n, "lon": lon, "lat": lat} for n, lon, lat in (
        ("Paris", 2.352, 48.857), ("Lyon", 4.836, 45.764), ("Marseille", 5.370, 43.297),
        ("Toulouse", 1.444, 43.605), ("Bordeaux", -0.579, 44.838), ("Nantes", -1.554, 47.218),
        ("Strasbourg", 7.752, 48.573), ("Lille", 3.057, 50.629), ("Brest", -4.486, 48.390),
        ("Clermont-Ferrand", 3.087, 45.777), ("Nice", 7.262, 43.710), ("Rennes", -1.678, 48.117))),
    *({"kind": "massif", "name": n, "lon": lon, "lat": lat} for n, lon, lat in (
        ("Vosges", 7.0, 48.15), ("Jura", 6.05, 46.75), ("Alps", 6.55, 45.15), ("Pyrenees", 0.4, 42.85),
        ("Massif Central", 2.85, 45.25), ("Landes forest", -0.85, 44.3), ("Morvan", 4.05, 47.15),
        ("Ardennes", 4.75, 49.88), ("Corsica", 9.05, 42.1))),
]


def b64_zlib(array: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(array).tobytes(), 9)).decode()


def land_mask(outlines: dict[str, list], bbox: list[float]) -> tuple[np.ndarray, list[float]]:
    """Ground texture (row 0 = north): sea 0, neighbouring land, France; linear in lon and lat like the 3D plane."""
    west, south, east, north = (bbox[0] - OUTLINE_PAD_DEG, bbox[1] - OUTLINE_PAD_DEG,
                                bbox[2] + OUTLINE_PAD_DEG, bbox[3] + OUTLINE_PAD_DEG)
    cos_lat = math.cos(math.radians((bbox[1] + bbox[3]) / 2))
    width = LAND_WIDTH_PX
    height = round(width * (north - south) * KM_PER_DEG_LAT / ((east - west) * KM_PER_DEG_LON_EQ * cos_lat))
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for key, value in (("neighbours", LAND_NEIGHBOUR), ("france", LAND_FRANCE)):
        for ring in outlines[key]:
            xy = [((lon - west) / (east - west) * width, (north - lat) / (north - south) * height) for lon, lat in ring]
            draw.polygon(xy, fill=value)
    return np.asarray(image, dtype=np.uint8), [west, south, east, north]


def image_uri(path: Path) -> str | None:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() if path.exists() else None


def check(points: dict[str, np.ndarray], stats: dict) -> None:
    starts, n = points["track_start"].astype(np.int64), points["h"].size
    assert n == stats["points"] == points["x"].size == points["y"].size, "point arrays and stats disagree"
    assert starts[0] == 0 and np.all(np.diff(starts) > 0) and starts[-1] < n, "track starts not increasing"
    assert starts.size == stats["tracks"] and np.all(np.diff(points["track_pass"].astype(int)) >= 0)
    assert set(np.unique(points["track_beam"]).tolist()) <= {0, 1, 2, 3, 5, 6, 8, 11}, "unknown GEDI beam"


def main(output: Path = OUTPUT) -> None:
    with np.load(DATA_DIR / "gedi_points.npz") as npz:
        points = {k: npz[k] for k in npz.files}
    stats = json.loads((DATA_DIR / "stats.json").read_text())
    outlines = json.loads((DATA_DIR / "outlines.json").read_text())
    check(points, stats)
    land, land_extent = land_mask(outlines, stats["bbox"])
    xy = np.column_stack([points["x"], points["y"]]).astype("<u2")
    blobs = {"xy": b64_zlib(xy), "h": b64_zlib(points["h"]), "land": b64_zlib(land)}
    data = {
        "stats": stats, "facts": FACTS, "places": PLACES, "outlines": outlines,
        "bbox": stats["bbox"], "coord_max": stats["coord_max"], "h_step_m": stats["h_step_m"],
        "land": {"width": land.shape[1], "height": land.shape[0], "extent": land_extent},
        "tracks": {"start": points["track_start"].tolist(), "day": points["track_day"].tolist(),
                   "beam": points["track_beam"].tolist(), "pass": points["track_pass"].tolist()},
    }
    images = {"figure": image_uri(FIGURE)}
    html = TEMPLATE.read_text()
    for marker, payload in zip(PLACEHOLDERS, (data, blobs, images)):
        assert html.count(marker) == 1, f"template marker {marker} missing or repeated"
        html = html.replace(marker, json.dumps(payload, separators=(",", ":")))
    output.write_text(html)
    sizes = {k: len(v) / 1e6 for k, v in blobs.items()}
    print(f"{output.name}: {output.stat().st_size / 1e6:.2f} MB ({stats['points']:,} points, {stats['tracks']:,} "
          f"tracks); blobs MB {', '.join(f'{k} {v:.2f}' for k, v in sizes.items())}")


if __name__ == "__main__":
    main()
