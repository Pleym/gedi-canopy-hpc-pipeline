"""Étape 4 : carte statique de la hauteur de canopée GEDI (rh98) sur la France métropolitaine.

Job Slurm, depuis la racine du dépôt : sbatch slurm/step.sbatch pipeline/04_static_map.py
Les tirs gardés par le filtre de 03_visual_check.py (même fonction masks) sont agrégés en rh98 moyen
sur une grille d'environ 300 m, puis découpés sur la France (Natural Earth 10 m rastérisé sur la même grille).
ponytail: binning numpy = ce que datashader ferait ici, sans ses ~150 Mo de dépendances.
Sorties dans figs/ :
  04_carte_controle.jpg       axes lon/lat visibles + frontières : à regarder en premier
  04_carte_finale.png         export final, axes masqués, pleine résolution (7 Mo, non versionné)
  04_carte_finale_apercu.jpg  le même en léger, pour la 4G
Test hors données : python pipeline/04_static_map.py --selftest
"""
from __future__ import annotations

import importlib
import json
import logging
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from PIL import Image, ImageDraw

vc = importlib.import_module("03_visual_check")  # ponytail: nom numéroté → importlib ; module commun si un 3e script en a besoin

FRANCE_10M = vc.REF / "ne_10m_admin_0_countries.geojson"
FRANCE_CODE = "FRA"  # champ ADM0_A3 : ISO_A3 vaut -99 pour la France dans Natural Earth
LON_STEP = 0.004
LAT_STEP = 0.00275  # ≈ LON_STEP × cos(46,5°) : pixels à peu près carrés au sol, ~300 m
SUPERSAMPLE = 4  # Pillow remplit aussi les pixels de bord : à 4× + vote majoritaire, le biais tombe à ~1/8 px
READ_COLUMNS = ["lon", "lat", "rh98", "sensitivity"]
HEIGHT_VMAX = 30
EARTH_KM_PER_DEG_LAT = 110.57
EARTH_KM_PER_DEG_LON_EQ = 111.32
FRANCE_AREA_KM2 = (530_000, 570_000)  # métropole + Corse ≈ 544 000–552 000 km² selon la source
LIGHT = {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e"}
DARK = {"surface": "#1a1a19", "text": "#f0efec", "muted": "#c3c2b7"}
# Séquentiel une teinte : clair = bas sur fond clair ; inversé sur fond sombre (bas = se fond dans le fond).
GREENS_LIGHT = ListedColormap(plt.get_cmap("Greens")(np.linspace(0.12, 1.0, 256)))
# Fond sombre : 0 m presque fondu dans la surface (les trous entre traces disparaissent dans les champs),
# luminosité croissante jusqu'au vert très clair des plus hauts arbres.
GREENS_DARK = LinearSegmentedColormap.from_list(
    "canopee_sombre", ["#232a22", "#1e5b2a", "#3f9b48", "#9fdc8c", "#e6f7d9"])

log = logging.getLogger("carte")


def grid_shape(bbox: tuple[float, float, float, float]) -> tuple[int, int]:
    west, south, east, north = bbox
    return round((east - west) / LON_STEP), round((north - south) / LAT_STEP)


def france_polygons() -> list[list[np.ndarray]]:
    """Polygones de la France qui touchent la bbox (métropole, Corse, îles ; l'outre-mer est écarté)."""
    features = json.loads(FRANCE_10M.read_text())["features"]
    france = [f for f in features if f["properties"].get("ADM0_A3") == FRANCE_CODE]
    if len(france) != 1:
        sys.exit(f"{FRANCE_10M.name} : {len(france)} entités {FRANCE_CODE}, attendu 1")
    west, south, east, north = vc.FRANCE_BBOX
    polygons = [[np.asarray(ring, dtype=float) for ring in poly] for poly in france[0]["geometry"]["coordinates"]]
    kept = [p for p in polygons if p[0][:, 0].max() >= west and p[0][:, 0].min() <= east
            and p[0][:, 1].max() >= south and p[0][:, 1].min() <= north]
    every = np.concatenate([p[0] for p in kept])
    log.info("France 10 m : %d polygones sur %d gardés, lon %.2f…%.2f lat %.2f…%.2f", len(kept), len(polygons),
             every[:, 0].min(), every[:, 0].max(), every[:, 1].min(), every[:, 1].max())
    return kept


def rasterize(polygons: list[list[np.ndarray]], bbox: tuple[float, float, float, float],
              shape: tuple[int, int]) -> np.ndarray:
    """Masque booléen (ny, nx), ligne 0 = SUD comme histogram2d(...).T affiché avec origin='lower'."""
    west, south, east, north = bbox
    nx, ny = shape
    s = SUPERSAMPLE
    image = Image.new("L", (nx * s, ny * s), 0)
    draw = ImageDraw.Draw(image)
    for poly in polygons:
        for i, ring in enumerate(poly):  # anneau 0 = extérieur, les suivants = trous
            cols = (ring[:, 0] - west) / (east - west) * nx * s
            rows = (north - ring[:, 1]) / (north - south) * ny * s
            draw.polygon(list(zip(cols.tolist(), rows.tolist())), fill=0 if i else 1)
    fine = np.asarray(image, dtype=np.uint8).reshape(ny, s, nx, s)
    return (fine.sum(axis=(1, 3), dtype=np.uint16) * 2 >= s * s)[::-1]  # vote majoritaire


def mask_area_km2(mask: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    """Contrôle approximatif sur la sphère (les vraies aires viendront en EPSG:3035, étape 6)."""
    west, south, east, north = bbox
    ny = mask.shape[0]
    lat_centers = south + (np.arange(ny) + 0.5) * (north - south) / ny
    px_km2 = ((east - west) / mask.shape[1] * EARTH_KM_PER_DEG_LON_EQ * np.cos(np.radians(lat_centers))
              * (north - south) / ny * EARTH_KM_PER_DEG_LAT)
    return float((mask.sum(axis=1) * px_km2).sum())


def accumulate(paths: list[Path], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    west, south, east, north = vc.FRANCE_BBOX
    count = total = np.zeros(shape)
    for path in paths:
        table = pq.read_table(path, columns=READ_COLUMNS)
        cols = {c: table[c].to_numpy() for c in READ_COLUMNS}
        _, _, kept = vc.masks(cols)
        lon, lat, rh98 = cols["lon"][kept], cols["lat"][kept], cols["rh98"][kept]
        grid = {"bins": shape, "range": [[west, east], [south, north]]}
        count = count + np.histogram2d(lon, lat, **grid)[0]
        total = total + np.histogram2d(lon, lat, weights=rh98, **grid)[0]
    return count.T, total.T  # (ny, nx), ligne 0 = sud


def draw_map(ax: Axes, mean: np.ndarray, cmap: ListedColormap | LinearSegmentedColormap, outline: list[list[np.ndarray]],
             outline_color: str) -> ScalarMappable:
    west, south, east, north = vc.FRANCE_BBOX
    image = ax.imshow(mean, origin="lower", extent=(west, east, south, north), aspect=vc.aspect(vc.FRANCE_BBOX),
                      cmap=cmap, vmin=0, vmax=HEIGHT_VMAX, interpolation="antialiased")
    for poly in outline:
        ax.plot(poly[0][:, 0], poly[0][:, 1], color=outline_color, lw=0.5)
    ax.set_xlim(-5.3, 9.7)
    ax.set_ylim(41.25, 51.2)
    return image


def plot_check(mean: np.ndarray, polygons: list[list[np.ndarray]], subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 10.5), facecolor=LIGHT["surface"])
    image = draw_map(ax, mean, GREENS_LIGHT, polygons, LIGHT["text"])
    for ring in vc.border_rings((-6.0, 40.5, 10.5, 52.0)):
        ax.plot(ring[:, 0], ring[:, 1], color=LIGHT["muted"], lw=0.4, ls=":")
    ax.set_xlabel("longitude (°)")
    ax.set_ylabel("latitude (°)")
    ax.set_title(f"Contrôle — rh98 moyen par pixel, découpé sur la France\n{subtitle}", fontsize=10)
    fig.colorbar(image, ax=ax, shrink=0.6, extend="max", label="rh98 moyen (m)")
    fig.savefig(vc.FIGS / "04_carte_controle.jpg", dpi=110, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)


def plot_final(mean: np.ndarray, polygons: list[list[np.ndarray]], subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 12.5), facecolor=DARK["surface"])
    image = draw_map(ax, mean, GREENS_DARK, polygons, DARK["muted"])
    ax.set_axis_off()  # axes masqués à l'export final seulement
    fig.suptitle("La hauteur de la végétation française vue depuis l'espace", color=DARK["text"], fontsize=20,
                 y=0.95)
    ax.set_title(subtitle, color=DARK["muted"], fontsize=11, pad=12)
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.45, pad=0.02, aspect=35, extend="max")
    bar.set_label("hauteur de canopée rh98 (m)\n\nDonnées : NASA GEDI L2A v003 · tirs de qualité, sensibilité ≥ 0,95,"
                  " mai–septembre", color=DARK["text"], fontsize=10)
    bar.ax.tick_params(colors=DARK["muted"])
    bar.outline.set_visible(False)
    fig.savefig(vc.FIGS / "04_carte_finale.png", dpi=300, facecolor=DARK["surface"], bbox_inches="tight",
                pad_inches=0.4)
    fig.savefig(vc.FIGS / "04_carte_finale_apercu.jpg", dpi=100, facecolor=DARK["surface"], bbox_inches="tight",
                pad_inches=0.4, pil_kwargs={"quality": 85})
    plt.close(fig)


def selftest() -> None:
    south_half = [[np.array([[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]], dtype=float)]]
    mask = rasterize(south_half, (0, 0, 4, 4), (4, 4))
    assert mask[:2].all() and not mask[2:].any(), mask.astype(int)
    holed = [[np.array([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], float),
              np.array([[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]], float)]]
    assert rasterize(holed, (0, 0, 4, 4), (4, 4)).sum() == 12  # 16 pixels − trou de 2×2
    assert grid_shape(vc.FRANCE_BBOX) == (3700, 3564)
    one_degree = mask_area_km2(np.ones((1, 1), bool), (0, 0, 1, 1))
    assert abs(one_degree - EARTH_KM_PER_DEG_LON_EQ * math.cos(math.radians(0.5)) * EARTH_KM_PER_DEG_LAT) < 1
    log.info("selftest OK")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    selftest()
    if "--selftest" in sys.argv:
        return
    bbox, shape = vc.FRANCE_BBOX, grid_shape(vc.FRANCE_BBOX)
    polygons = france_polygons()
    mask = rasterize(polygons, bbox, shape)
    area = mask_area_km2(mask, bbox)
    log.info("masque France : %d pixels, %.0f km² (attendu %d–%d)", mask.sum(), area, *FRANCE_AREA_KM2)
    if not FRANCE_AREA_KM2[0] <= area <= FRANCE_AREA_KM2[1]:
        sys.exit("aire du masque France implausible : masque retourné ou mal calé ?")

    paths = sorted(p for p in vc.DATA.glob("gedi_fr_*.parquet") if "_test" not in p.stem)
    count, total = accumulate(paths, shape)
    in_france = int(count[mask].sum())
    log.info("comptage : %d tirs conservés dans la bbox → %d en France (%.1f %%), %.0f tirs/km²",
             count.sum(), in_france, 100 * in_france / count.sum(), in_france / area)
    covered = mask & (count > 0)
    log.info("pixels France avec ≥ 1 tir : %.1f %% ; tirs par pixel couvert : médiane %.0f",
             100 * covered.sum() / mask.sum(), np.median(count[covered]))
    mean = np.where(covered, total / np.maximum(count, 1), np.nan)
    log.info("rh98 moyen par pixel en France : médiane %.1f m, p90 %.1f m, max %.1f m",
             np.nanmedian(mean), np.nanpercentile(mean, 90), np.nanmax(mean))

    millions = f"{in_france / 1e6:.1f}".replace(".", ",")
    subtitle = f"{millions} millions de tirs lidar, 2019–2026 · rh98 moyen par pixel de ~300 m"
    plot_check(mean, polygons, subtitle)
    plot_final(mean, polygons, subtitle)
    log.info("figures dans %s", vc.FIGS)


if __name__ == "__main__":
    main()
