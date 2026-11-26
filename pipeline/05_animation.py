"""Étape 5 : animation trace par trace — la carte se construit dans l'ordre des passages de l'ISS.

Job Slurm, depuis la racine du dépôt : sbatch slurm/step.sbatch pipeline/05_animation.py
Mêmes tirs que la carte de l'étape 4 (filtre de 03, masque France de 04), sur une grille d'environ 1 km
= 1 pixel vidéo. Les tirs sont triés par delta_time ; un nouveau passage commence après un trou de plus
de PASS_GAP_S secondes. Chaque image ajoute quelques passages, tracés en ambre le temps d'une image.
Sorties dans figs/ : 05_animation.mp4 (1920×1080), 05_animation_apercu.mp4 (960 px, pour une connexion
lente) et trois images fixes 05_image_*.jpg pour contrôler sans télécharger la vidéo.
Test hors données : python pipeline/05_animation.py --selftest
"""
from __future__ import annotations

import datetime as dt
import importlib
import logging
import math
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.animation import FFMpegWriter
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.text import Text

vc = importlib.import_module("03_visual_check")  # filtre des tirs, bbox, chemins
carte = importlib.import_module("04_static_map")  # masque France, palette, couleurs

READ_COLUMNS = ["lon", "lat", "rh98", "sensitivity", "delta_time"]
VIDEO_PX = (1920, 1080)
MAP_PX_H = 1000
MAP_ORIGIN_PX = (40, 40)  # coin bas-gauche de la carte dans l'image
FPS = 30
TARGET_FRAMES = 1350  # ~45 s de construction
INTRO_FRAMES, OUTRO_FRAMES = 30, 120  # 1 s de carte vide, 4 s de carte finale
PASS_GAP_S = 300  # un passage sur la France dure ~3 min ; deux passages sont espacés d'au moins ~90 min
AMBER = (0xED, 0xA1, 0x00, 255)  # passage en cours : accent distinct du vert des hauteurs
CRF, PREVIEW_CRF, PREVIEW_WIDTH = 20, 28, 960
STILL_FRACTIONS = (0.1, 0.5, 1.0)
STILL_DPI = 67  # ~1290 px de large : assez pour contrôler, léger pour la 4G
GEDI_EPOCH = dt.datetime(2018, 1, 1)
MOIS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre")
THIN_SPACE = " "  # séparateur de milliers français

log = logging.getLogger("animation")


def video_grid_shape(bbox: tuple[float, float, float, float]) -> tuple[int, int]:
    """(nx, ny) pour que 1 pixel vidéo = 1 cellule, carrée au sol à la latitude moyenne."""
    west, south, east, north = bbox
    mid = math.radians((south + north) / 2)
    return round(MAP_PX_H * (east - west) * math.cos(mid) / (north - south)), MAP_PX_H


def pixel_index(lon: np.ndarray, lat: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Index aplati iy * nx + ix, ligne 0 = sud (comme le masque de 04 et imshow origin='lower')."""
    west, south, east, north = vc.FRANCE_BBOX
    nx, ny = shape
    ix = np.clip(((lon - west) / (east - west) * nx).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - south) / (north - south) * ny).astype(np.int64), 0, ny - 1)
    return iy * nx + ix


def load_shots(paths: list[Path], mask: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """Tirs conservés et en France, triés par delta_time : (pixel, rh98, delta_time)."""
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    flat_mask = mask.ravel()
    for path in paths:
        table = pq.read_table(path, columns=READ_COLUMNS)
        cols = {c: table[c].to_numpy() for c in READ_COLUMNS}
        _, _, kept = vc.masks(cols)
        pix = pixel_index(cols["lon"][kept], cols["lat"][kept], shape)
        inside = flat_mask[pix]
        parts = parts + [(pix[inside], cols["rh98"][kept][inside], cols["delta_time"][kept][inside])]
    pix, rh98, t = (np.concatenate([p[i] for p in parts]) for i in range(3))
    order = np.argsort(t, kind="stable")
    return pix[order], rh98[order], t[order]


def pass_bounds(t: np.ndarray) -> np.ndarray:
    """Indices de début de chaque passage, suivis de len(t)."""
    return np.concatenate([[0], np.flatnonzero(np.diff(t) > PASS_GAP_S) + 1, [t.size]])


def french_date(gedi_seconds: float) -> str:
    d = GEDI_EPOCH + dt.timedelta(seconds=float(gedi_seconds))
    return f"{d.day} {MOIS[d.month - 1]} {d.year}"


def french_int(n: int) -> str:
    return f"{n:,}".replace(",", THIN_SPACE)


def mean_image(count: np.ndarray, total: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    nx, ny = shape
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).reshape(ny, nx)


def log_passes(t: np.ndarray, bounds: np.ndarray) -> None:
    sizes = np.diff(bounds)
    years = np.array([french_date(float(t[b]))[-4:] for b in bounds[:-1]])
    per_year = {y: int((years == y).sum()) for y in sorted(set(years))}
    log.info("%d passages, du %s au %s ; tirs par passage : médiane %d, min %d, max %d", sizes.size,
             french_date(float(t[0])), french_date(float(t[-1])), np.median(sizes), sizes.min(), sizes.max())
    log.info("passages par année : %s", per_year)


def make_figure(shape: tuple[int, int], polygons: list[list[np.ndarray]]
                ) -> tuple[Figure, AxesImage, AxesImage, Text, Text]:
    nx, ny = shape
    w, h = VIDEO_PX
    x0, y0 = MAP_ORIGIN_PX
    dark = carte.DARK
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=dark["surface"])
    ax = fig.add_axes((x0 / w, y0 / h, nx / w, ny / h))
    ax.set_axis_off()  # export final : la géométrie a été contrôlée axes visibles à l'étape 4
    west, south, east, north = vc.FRANCE_BBOX
    extent = (west, east, south, north)
    heights = ax.imshow(np.full((ny, nx), np.nan), origin="lower", extent=extent, aspect="auto",
                        cmap=carte.GREENS_DARK, vmin=0, vmax=carte.HEIGHT_VMAX, interpolation="nearest")
    current = ax.imshow(np.zeros((ny, nx, 4), np.uint8), origin="lower", extent=extent, aspect="auto",
                        interpolation="nearest")
    for poly in polygons:
        ax.plot(poly[0][:, 0], poly[0][:, 1], color=dark["muted"], lw=0.5)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)

    left = (x0 + nx + 70) / w
    fig.text(left, 0.88, "La France vue par\nle lidar spatial GEDI", color=dark["text"], fontsize=30,
             va="top", linespacing=1.15)
    fig.text(left, 0.72, "Chaque bande est un passage de la Station spatiale\ninternationale, de mai à septembre,"
             " 2019–2026.", color=dark["muted"], fontsize=13, va="top", linespacing=1.4)
    date_text = fig.text(left, 0.56, "", color=dark["text"], fontsize=38, va="top")
    count_text = fig.text(left, 0.47, "", color=dark["muted"], fontsize=14, va="top")
    bar_ax = fig.add_axes((left, 0.30, 560 / w, 0.022))
    bar = fig.colorbar(heights, cax=bar_ax, orientation="horizontal", extend="max")
    bar.set_label("hauteur de canopée rh98 (m)", color=dark["text"], fontsize=12)
    bar.ax.tick_params(colors=dark["muted"], labelsize=11)
    bar.outline.set_visible(False)
    amber = "#{:02x}{:02x}{:02x}".format(*AMBER[:3])
    fig.add_artist(Line2D([left, left + 0.022], [0.175, 0.175], color=amber, lw=5, transform=fig.transFigure))
    fig.text(left + 0.03, 0.175, "passage en cours", color=dark["muted"], fontsize=12, va="center")
    fig.text(left, 0.07, "Données : NASA GEDI L2A v003 · tirs de qualité, sensibilité ≥ 0,95 · rh98 moyen\n"
             "par pixel d'environ 1 km", color=dark["muted"], fontsize=10, va="bottom", linespacing=1.4)
    return fig, heights, current, date_text, count_text


def render(shots: tuple[np.ndarray, ...], bounds: np.ndarray, shape: tuple[int, int],
           polygons: list[list[np.ndarray]], out: Path) -> np.ndarray:
    pix, rh98, t = shots
    nx, ny = shape
    n_pass = bounds.size - 1
    per_frame = max(1, math.ceil(n_pass / TARGET_FRAMES))
    frames = math.ceil(n_pass / per_frame)
    stills = {max(1, round(f * frames)) for f in STILL_FRACTIONS}
    log.info("%d passages, %d par image → %d images, %.0f s de vidéo", n_pass, per_frame,
             frames + INTRO_FRAMES + OUTRO_FRAMES, (frames + INTRO_FRAMES + OUTRO_FRAMES) / FPS)
    fig, heights, current, date_text, count_text = make_figure(shape, polygons)
    no_overlay = np.zeros((ny, nx, 4), np.uint8)
    count = total = np.zeros(nx * ny)
    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-crf", str(CRF), "-preset", "medium", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out), dpi=100):
        for _ in range(INTRO_FRAMES):
            writer.grab_frame()
        for k in range(frames):
            last_pass = min((k + 1) * per_frame, n_pass)
            lo, hi = bounds[k * per_frame], bounds[last_pass]
            p = pix[lo:hi]
            count = count + np.bincount(p, minlength=count.size)
            total = total + np.bincount(p, weights=rh98[lo:hi], minlength=total.size)
            heights.set_data(mean_image(count, total, shape))
            overlay = np.zeros((nx * ny, 4), np.uint8)
            overlay[p] = AMBER
            current.set_data(overlay.reshape(ny, nx, 4))
            millions = f"{hi / 1e6:.1f}".replace(".", ",")
            date_text.set_text(french_date(float(t[hi - 1])))
            count_text.set_text(f"passage {french_int(last_pass)} sur {french_int(n_pass)} · "
                                f"{millions} millions de tirs")
            writer.grab_frame()
            if k + 1 in stills:
                fig.savefig(vc.FIGS / f"05_image_{k + 1:04d}.jpg", dpi=STILL_DPI, pil_kwargs={"quality": 85})
        current.set_data(no_overlay)
        for _ in range(OUTRO_FRAMES):
            writer.grab_frame()
    plt.close(fig)
    return count


def make_preview(src: Path, dst: Path) -> None:
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", f"scale={PREVIEW_WIDTH}:-2", "-c:v", "libx264", "-crf", str(PREVIEW_CRF),
                    "-preset", "medium", "-pix_fmt", "yuv420p", str(dst)], check=True)


def selftest() -> None:
    assert pass_bounds(np.array([0.0, 10, 20, 1000, 1010, 5000])).tolist() == [0, 3, 5, 6]
    assert french_date(0) == "1 janvier 2018" and french_date(86400 * 31) == "1 février 2018"
    assert video_grid_shape(vc.FRANCE_BBOX) == (1045, 1000)
    west, south, east, north = vc.FRANCE_BBOX
    corners = pixel_index(np.array([west, east, west]), np.array([south, north, north]), (1045, 1000))
    assert corners.tolist() == [0, 1045 * 1000 - 1, 999 * 1045], corners
    assert mean_image(np.array([0.0, 2]), np.array([0.0, 30]), (2, 1)).tolist()[0][1] == 15
    log.info("selftest OK")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    selftest()
    if "--selftest" in sys.argv:
        return
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    shape = video_grid_shape(vc.FRANCE_BBOX)
    polygons = carte.france_polygons()
    mask = carte.rasterize(polygons, vc.FRANCE_BBOX, shape)
    area = carte.mask_area_km2(mask, vc.FRANCE_BBOX)
    log.info("grille vidéo %d × %d, masque France %.0f km²", *shape, area)
    if not carte.FRANCE_AREA_KM2[0] <= area <= carte.FRANCE_AREA_KM2[1]:
        sys.exit("aire du masque France implausible")

    paths = sorted(p for p in vc.DATA.glob("gedi_fr_*.parquet") if "_test" not in p.stem)
    shots = load_shots(paths, mask, shape)
    t = shots[2]
    assert np.all(np.diff(t) >= 0), "tirs non triés par delta_time"
    log.info("%d tirs en France (étape 4 : 37 551 567 sur la grille de 300 m)", t.size)
    bounds = pass_bounds(t)
    log_passes(t, bounds)

    out = vc.FIGS / "05_animation.mp4"
    count = render(shots, bounds, shape, polygons, out)
    assert int(count.sum()) == t.size, f"{int(count.sum())} tirs dessinés pour {t.size} chargés"
    log.info("comptage : chaque tir dessiné une fois (%d)", int(count.sum()))
    preview = vc.FIGS / "05_animation_apercu.mp4"
    make_preview(out, preview)
    log.info("vidéos : %s %.1f Mo, %s %.1f Mo", out.name, out.stat().st_size / 1e6,
             preview.name, preview.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
