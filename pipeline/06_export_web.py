"""Site web : exporte un nuage de tirs GEDI léger pour la carte 3D en pics.

Job Slurm, depuis la racine du dépôt : sbatch slurm/step.sbatch pipeline/06_export_web.py
Mêmes tirs que les étapes 4–5 (filtre de 03, masque France de 04). Une « trace » = un faisceau d'un passage ;
dans chaque trace un tir sur SUBSAMPLE est gardé, pour que les traces restent des lignes régulières.
Coordonnées quantifiées sur 16 bits dans la bbox (~20 m), rh98 sur 8 bits par pas de 0,25 m.
Sorties dans site/data/ (quelques Mo, versionnées ; lues par site/build_site.py) :
  gedi_points.npz  x, y (uint16), h (uint8) triés par trace ; table des traces (début, passage, faisceau, jour)
  outlines.json    anneaux [lon, lat] de la France et des pays voisins (Natural Earth 50 m)
  stats.json       comptages de chaque étape, pour les textes de la page
Test hors données : python pipeline/06_export_web.py --selftest
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

vc = importlib.import_module("03_visual_check")  # filtre, bbox, chemins
carte = importlib.import_module("04_static_map")  # masque France 300 m
anim = importlib.import_module("05_animation")  # passages, index de pixel

OUT = vc.ROOT / "site" / "data"  # versionné : site/build_site.py le lit, sans passer par le HPC
READ_COLUMNS = ["lon", "lat", "rh98", "sensitivity", "beam", "delta_time"]
SUBSAMPLE = 50  # 37,6 M tirs en France → ~750 000 points : fluide en WebGL, ~5 Mo de page
COORD_MAX = 65535
H_STEP_M = 0.25
SECONDS_PER_DAY = 86400
OUTLINE_DECIMALS = 3  # ~100 m, largement assez pour un trait de contour

log = logging.getLogger("web")


def load_france(paths: list[Path], mask: np.ndarray, shape: tuple[int, int]) -> tuple[dict[str, np.ndarray],
                                                                                        dict[str, int]]:
    """Tirs conservés et en France (toutes colonnes utiles) + comptages cumulés de 03."""
    parts: list[dict[str, np.ndarray]] = []
    totals: dict[str, int] = {}
    flat_mask = mask.ravel()
    for path in paths:
        table = pq.read_table(path, columns=READ_COLUMNS)
        cols = {c: table[c].to_numpy() for c in READ_COLUMNS}
        if cols["lon"].size == 0:
            continue
        totals = {k: totals.get(k, 0) + v for k, v in vc.shot_stats(cols).items()}
        _, _, kept = vc.masks(cols)
        inside = np.zeros_like(kept)
        inside[kept] = flat_mask[anim.pixel_index(cols["lon"][kept], cols["lat"][kept], shape)]
        parts = parts + [{c: cols[c][inside] for c in ("lon", "lat", "rh98", "beam", "delta_time")}]
    shots = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    return shots, totals


def track_order(t: np.ndarray, beam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ordre (passage, faisceau, temps) et numéro de passage de chaque tir, dans cet ordre."""
    by_time = np.argsort(t, kind="stable")
    bounds = anim.pass_bounds(t[by_time])
    pass_of_sorted = np.repeat(np.arange(bounds.size - 1), np.diff(bounds))
    pass_id = np.empty_like(pass_of_sorted)
    pass_id[by_time] = pass_of_sorted
    order = np.lexsort((t, beam, pass_id))
    return order, pass_id[order]


def subsample(pass_id: np.ndarray, beam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masque « 1 tir sur SUBSAMPLE dans chaque trace » et débuts de trace, pour des tirs déjà triés."""
    key = pass_id.astype(np.int64) * 16 + beam
    starts = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
    group_start = np.repeat(starts, np.diff(np.append(starts, key.size)))
    keep = (np.arange(key.size) - group_start) % SUBSAMPLE == 0
    return keep, starts


def quantize(lon: np.ndarray, lat: np.ndarray, rh98: np.ndarray) -> dict[str, np.ndarray]:
    west, south, east, north = vc.FRANCE_BBOX
    return {"x": np.round((lon - west) / (east - west) * COORD_MAX).astype(np.uint16),
            "y": np.round((lat - south) / (north - south) * COORD_MAX).astype(np.uint16),
            "h": np.clip(np.round(rh98 / H_STEP_M), 0, 255).astype(np.uint8)}


def outlines() -> dict[str, list]:
    features = json.loads(vc.BORDERS.read_text())["features"]
    west, south, east, north = vc.FRANCE_BBOX
    view = (west - 2, south - 2, east + 2, north + 2)
    rings: dict[str, list] = {"france": [], "neighbours": []}
    for f in features:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0], dtype=float)
            if ring[:, 0].max() < view[0] or ring[:, 0].min() > view[2] or ring[:, 1].max() < view[1] \
                    or ring[:, 1].min() > view[3]:
                continue
            key = "france" if f["properties"].get("ADM0_A3") == carte.FRANCE_CODE else "neighbours"
            rings = {**rings, key: rings[key] + [np.round(ring, OUTLINE_DECIMALS).tolist()]}
    return rings


def selftest() -> None:
    t = np.array([0.0, 1, 2, 3, 1000, 1001])
    beam = np.array([5, 0, 5, 0, 0, 0], np.uint8)
    order, pass_id = track_order(t, beam)
    assert order.tolist() == [1, 3, 0, 2, 4, 5] and pass_id.tolist() == [0, 0, 0, 0, 1, 1]
    keep, starts = subsample(np.zeros(120, int), np.repeat(np.array([0, 3], np.uint8), 60))
    assert starts.tolist() == [0, 60] and np.flatnonzero(keep).tolist() == [0, 50, 60, 110]
    west, south, east, north = vc.FRANCE_BBOX
    q = quantize(np.array([west, east]), np.array([south, north]), np.array([10.0, 99.0]))
    assert q["x"].tolist() == [0, COORD_MAX] and q["y"].tolist() == [0, COORD_MAX] and q["h"].tolist() == [40, 255]
    log.info("selftest OK")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    selftest()
    if "--selftest" in sys.argv:
        return
    shape = carte.grid_shape(vc.FRANCE_BBOX)
    mask = carte.rasterize(carte.france_polygons(), vc.FRANCE_BBOX, shape)
    paths = sorted(p for p in vc.DATA.glob("gedi_fr_*.parquet") if "_test" not in p.stem)
    shots, totals = load_france(paths, mask, shape)
    n_france = shots["lon"].size
    log.info("%d tirs conservés en France (étape 4 : 37 551 567)", n_france)

    order, pass_id = track_order(shots["delta_time"], shots["beam"])
    ordered = {c: v[order] for c, v in shots.items()}
    keep, _ = subsample(pass_id, ordered["beam"])
    kept = {c: v[keep] for c, v in ordered.items()}
    kept_pass = pass_id[keep]
    key = kept_pass.astype(np.int64) * 16 + kept["beam"]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
    assert np.all(np.diff(kept_pass) >= 0), "traces hors ordre des passages"
    log.info("%d points affichés (1 sur %d), %d traces, %d passages", keep.sum(), SUBSAMPLE, starts.size,
             kept_pass.max() + 1)

    OUT.mkdir(exist_ok=True)
    points = quantize(kept["lon"], kept["lat"], kept["rh98"])
    np.savez_compressed(OUT / "gedi_points.npz", **points,
                        track_start=starts.astype(np.uint32), track_pass=kept_pass[starts].astype(np.uint16),
                        track_beam=kept["beam"][starts].astype(np.uint8),
                        track_day=(kept["delta_time"][starts] // SECONDS_PER_DAY).astype(np.uint16))
    (OUT / "outlines.json").write_text(json.dumps(outlines(), separators=(",", ":")))
    rh_hist = np.histogram(kept["rh98"], bins=np.arange(0, 61, 1))[0]
    stats = {**totals, "france": int(n_france), "points": int(keep.sum()), "subsample": SUBSAMPLE,
             "tracks": int(starts.size), "passes": int(kept_pass.max() + 1), "files": len(paths),
             "first_day": int(kept["delta_time"].min() // SECONDS_PER_DAY),
             "last_day": int(kept["delta_time"].max() // SECONDS_PER_DAY),
             "rh98_hist_1m": rh_hist.tolist(), "rh98_median_points": float(np.median(kept["rh98"])),
             "bbox": list(vc.FRANCE_BBOX), "coord_max": COORD_MAX, "h_step_m": H_STEP_M}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    for p in sorted(OUT.iterdir()):
        log.info("%s : %.2f Mo", p.name, p.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
