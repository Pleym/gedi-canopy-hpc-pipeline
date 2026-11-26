"""Étape 3 : contrôle visuel des tirs GEDI (garde-fous 1, 2, 4, 5 et 6 de PROMPT_PROJET.md).

Job Slurm, depuis la racine du dépôt : sbatch slurm/step.sbatch pipeline/03_visual_check.py
Les Parquet sont lus mois par mois (140 M tirs ne tiennent pas en mémoire d'un coup).
Sorties dans figs/, axes VISIBLES (on ne les masque qu'à l'export final) :
  01_tirs_frontieres.png  nombre de tirs par cellule de 0,02° + frontières, lon/lat bruts
  02_rh98_moyen.png       rh98 moyen par cellule après filtres, et histogramme de rh98
  03_zoom_<massif>.jpg    tirs individuels sur l'orthophoto et le MNH LiDAR HD de l'IGN (WMS)
Test hors données : python pipeline/03_visual_check.py --selftest
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = Path(os.environ.get("GEDI_DATA_DIR", ROOT / "data"))  # Parquet mensuels de l'étape 2
REF, FIGS = ROOT / "ref", ROOT / "figs"
BORDERS = REF / "ne_50m_admin_0_countries.geojson"
FRANCE_BBOX = (-5.2, 41.3, 9.6, 51.1)  # même bbox que 02_download_gedi.py (lon/lat, EPSG:4326)
PAD_DEG = 0.5
CELL_DEG = 0.02
MIN_SHOTS_PER_CELL = 3
SENSITIVITY_MIN = 0.95
RH98_RANGE = (0.0, 60.0)
RH98_SUSPECT_M = 50
FILL_BELOW = -999  # valeur de remplissage GEDI : -9999
EXPECTED_BEAMS = [0, 1, 2, 3, 5, 6, 8, 11]
GEDI_EPOCH = np.datetime64("2018-01-01T00:00:00", "s")
COLUMNS = ["lon", "lat", "rh98", "sensitivity", "beam", "delta_time"]
RH_BINS = np.arange(-20, 151, 1)
WMS = "https://data.geopf.fr/wms-r/wms"
WMS_LAYERS = {"ortho": ("ORTHOIMAGERY.ORTHOPHOTOS.BDORTHO", "image/jpeg", "jpg"),
              # MNH = hauteurs brutes float32 (le serveur refuse png/jpeg) ; BIL = float32 petit-boutiste
              "mnh": ("IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.WGS84G", "image/x-bil;bits=32", "bil")}
MNH_NODATA_BELOW = -1.0
FOOTPRINT_HALF_PX = 1  # fenêtre 3×3 ≈ 22 m à ~7,4 m/px, proche de l'empreinte GEDI de 25 m
HEIGHT_VMAX = 35
HAND_CHECKS = 3
ZOOMS = {"fontainebleau": (2.55, 48.37, 2.71, 48.45),  # lisière ouest : forêt, ville, plaine de Bière
         "landes": (-0.85, 44.26, -0.69, 44.34)}       # pins maritimes, coupes rases, pivots de maïs
ZOOM_PX = 1600

log = logging.getLogger("visual")


def aspect(bbox: tuple[float, float, float, float]) -> float:
    """Rapport d'axes pour que 1° de lon et 1° de lat aient la même longueur à l'écran."""
    return 1 / math.cos(math.radians((bbox[1] + bbox[3]) / 2))


def grid_edges() -> tuple[np.ndarray, np.ndarray]:
    west, south, east, north = FRANCE_BBOX
    return (np.linspace(west, east, round((east - west) / CELL_DEG) + 1),
            np.linspace(south, north, round((north - south) / CELL_DEG) + 1))


def masks(cols: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """valid : fini, pas de -9999, dans la bbox ; sens_ok : + sensibilité ; kept : + rh98 dans [0, 60]."""
    lon, lat, rh98, sens = cols["lon"], cols["lat"], cols["rh98"], cols["sensitivity"]
    west, south, east, north = FRANCE_BBOX
    finite = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(rh98) & np.isfinite(sens)
    fill = (rh98 < FILL_BELOW) | (lon < FILL_BELOW) | (lat < FILL_BELOW)
    in_bbox = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    valid = finite & ~fill & in_bbox
    sens_ok = valid & (sens >= SENSITIVITY_MIN)
    kept = sens_ok & (rh98 >= RH98_RANGE[0]) & (rh98 <= RH98_RANGE[1])
    return valid, sens_ok, kept


def shot_stats(cols: dict[str, np.ndarray]) -> dict[str, int]:
    valid, sens_ok, kept = masks(cols)
    lon, rh98 = cols["lon"], cols["rh98"]
    finite = np.isfinite(lon) & np.isfinite(cols["lat"]) & np.isfinite(rh98) & np.isfinite(cols["sensitivity"])
    fill = finite & ((rh98 < FILL_BELOW) | (lon < FILL_BELOW) | (cols["lat"] < FILL_BELOW))
    return {
        "total": int(lon.size), "nan": int((~finite).sum()), "fill_9999": int(fill.sum()),
        "hors_bbox": int((finite & ~fill & ~valid).sum()),
        "faisceau_inattendu": int((~np.isin(cols["beam"], EXPECTED_BEAMS)).sum()),
        "valides": int(valid.sum()), "sup60_avant_sens": int((valid & (rh98 > 60)).sum()),
        "sens_ok": int(sens_ok.sum()), "neg_apres_sens": int((sens_ok & (rh98 < 0)).sum()),
        "sup60_apres_sens": int((sens_ok & (rh98 > 60)).sum()), "conserves": int(kept.sum()),
    }


def month_of(delta_time: np.ndarray) -> set[str]:
    dates = GEDI_EPOCH + delta_time.astype(np.int64).astype("timedelta64[s]")
    return {str(d)[:7] for d in dates}


def border_rings(view: tuple[float, float, float, float]) -> list[np.ndarray]:
    features = json.loads(BORDERS.read_text())["features"]
    polygons = [poly for f in features if f["geometry"]
                for poly in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon"
                             else [f["geometry"]["coordinates"]])]
    rings = [np.asarray(ring, dtype=float) for poly in polygons for ring in poly]
    every = np.concatenate(rings)
    log.info("frontières : %d anneaux, lon %.1f…%.1f lat %.1f…%.1f (attendu : degrés, ±180/±90)",
             len(rings), every[:, 0].min(), every[:, 0].max(), every[:, 1].min(), every[:, 1].max())
    west, south, east, north = view
    return [r for r in rings if r[:, 0].max() >= west and r[:, 0].min() <= east
            and r[:, 1].max() >= south and r[:, 1].min() <= north]


def fetch_wms(key: str, bbox: tuple[float, float, float, float], size: tuple[int, int], out: Path) -> np.ndarray:
    layer, fmt, _ = WMS_LAYERS[key]
    if not out.exists():
        params = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": layer, "STYLES": "",
                  "CRS": "CRS:84", "BBOX": ",".join(map(str, bbox)),  # CRS:84 = ordre lon,lat (EPSG:4326 = lat,lon)
                  "WIDTH": size[0], "HEIGHT": size[1], "FORMAT": fmt}
        with urllib.request.urlopen(f"{WMS}?{urllib.parse.urlencode(params)}", timeout=180) as resp:
            ctype, body = resp.headers.get("Content-Type", ""), resp.read()
        if not ctype.startswith("image/"):
            sys.exit(f"WMS {layer} : {ctype!r} au lieu d'une image : {body[:300]!r}")
        out.write_bytes(body)
    if fmt != "image/x-bil;bits=32":
        image = plt.imread(out)
        log.info("WMS %s %s : %s px", key, out.name, image.shape[:2])
        return image
    raw = np.fromfile(out, dtype="<f4")
    if raw.size != size[0] * size[1]:
        sys.exit(f"MNH {out.name} : {raw.size} valeurs, attendu {size[0]} × {size[1]}")
    mnh = np.where(raw < MNH_NODATA_BELOW, np.nan, raw).reshape(size[1], size[0])
    log.info("MNH %s : %s px, %.0f %% couvert, médiane %.1f m, max %.1f m", out.name, mnh.shape,
             100 * np.isfinite(mnh).mean(), np.nanmedian(mnh), np.nanmax(mnh))
    return mnh


def mnh_under_shots(mnh: np.ndarray, bbox: tuple[float, float, float, float], pts: np.ndarray) -> np.ndarray:
    """MNH max dans une fenêtre ~empreinte GEDI autour de chaque tir (ligne 0 de l'image = nord)."""
    west, south, east, north = bbox
    h, w = mnh.shape
    cols = np.clip(((pts[:, 0] - west) / (east - west) * w).astype(int), 0, w - 1)
    rows = np.clip(((north - pts[:, 1]) / (north - south) * h).astype(int), 0, h - 1)
    side = 2 * FOOTPRINT_HALF_PX + 1
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(mnh, FOOTPRINT_HALF_PX, constant_values=np.nan),
                                                       (side, side))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fenêtre entièrement hors couverture → NaN
        return np.nanmax(windows[rows, cols], axis=(-1, -2))


def log_mnh_comparison(name: str, pts: np.ndarray, under: np.ndarray) -> str:
    ok = np.isfinite(under)
    if not ok.any():
        log.warning("zoom %s : aucun tir sur le MNH LiDAR HD", name)
        return "pas de MNH"
    rh98, ref = pts[ok, 2], under[ok]
    diff = rh98 - ref
    summary = (f"vs MNH : {ok.sum()} tirs, biais médian {np.median(diff):+.1f} m, MAE {np.abs(diff).mean():.1f} m,"
               f" r = {np.corrcoef(rh98, ref)[0, 1]:.2f}")
    log.info("zoom %s %s", name, summary)
    for i in np.random.default_rng(0).choice(ok.sum(), size=min(HAND_CHECKS, int(ok.sum())), replace=False):
        log.info("  à vérifier à la main : lon %.5f lat %.5f → rh98 %.1f m, MNH max 3×3 %.1f m",
                 pts[ok][i, 0], pts[ok][i, 1], rh98[i], ref[i])
    return summary


def accumulate(paths: list[Path]) -> dict:
    lon_e, lat_e = grid_edges()
    h_all = h_kept = h_sum = np.zeros((lon_e.size - 1, lat_e.size - 1))
    rh_hist = np.zeros(RH_BINS.size - 1)
    totals: dict[str, int] = {}
    zoom_parts: dict[str, list[np.ndarray]] = {name: [] for name in ZOOMS}
    for path in paths:
        table = pq.read_table(path, columns=COLUMNS)
        cols = {c: table[c].to_numpy() for c in COLUMNS}
        if cols["lon"].size == 0:
            continue
        label = path.stem.removeprefix("gedi_fr_")
        months = month_of(np.array([cols["delta_time"].min(), cols["delta_time"].max()]))
        if months != {label}:
            log.warning("%s : delta_time couvre %s, pas seulement %s", path.name, sorted(months), label)
        stats = shot_stats(cols)
        totals = {k: totals.get(k, 0) + v for k, v in stats.items()}
        valid, _, kept = masks(cols)
        lon, lat, rh98 = cols["lon"], cols["lat"], cols["rh98"]
        h_all = h_all + np.histogram2d(lon[valid], lat[valid], bins=(lon_e, lat_e))[0]
        h_kept = h_kept + np.histogram2d(lon[kept], lat[kept], bins=(lon_e, lat_e))[0]
        h_sum = h_sum + np.histogram2d(lon[kept], lat[kept], bins=(lon_e, lat_e), weights=rh98[kept])[0]
        rh_hist = rh_hist + np.histogram(rh98[valid], bins=RH_BINS)[0]
        for name, (w, s, e, n) in ZOOMS.items():
            inside = kept & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
            zoom_parts = {**zoom_parts, name: zoom_parts[name] + [np.column_stack([lon[inside], lat[inside],
                                                                                    rh98[inside]])]}
        log.info("%s : %s", path.name, stats)
    zooms = {name: np.concatenate(parts) if parts else np.empty((0, 3)) for name, parts in zoom_parts.items()}
    return {"h_all": h_all, "h_kept": h_kept, "h_sum": h_sum, "rh_hist": rh_hist, "totals": totals, "zooms": zooms}


def log_accounting(t: dict[str, int]) -> None:
    pct = {k: 100 * v / max(t["total"], 1) for k, v in t.items()}
    log.info("comptage : total %d → valides %d (%.2f %%) → sensibilité ≥ %.2f %d (%.2f %%) → rh98 dans %s %d (%.2f %%)",
             t["total"], t["valides"], pct["valides"], SENSITIVITY_MIN, t["sens_ok"], pct["sens_ok"],
             RH98_RANGE, t["conserves"], pct["conserves"])
    log.info("rejets : NaN %d, -9999 %d, hors bbox %d, faisceau inattendu %d", t["nan"], t["fill_9999"],
             t["hors_bbox"], t["faisceau_inattendu"])
    log.info("rh98 > 60 m : %d avant le filtre sensibilité, %d après ; rh98 < 0 après : %d",
             t["sup60_avant_sens"], t["sup60_apres_sens"], t["neg_apres_sens"])


def draw_borders(ax: Axes, rings: list[np.ndarray], color: str) -> None:
    for ring in rings:
        ax.plot(ring[:, 0], ring[:, 1], color=color, lw=0.6)
    west, south, east, north = FRANCE_BBOX
    ax.plot([west, east, east, west, west], [south, south, north, north, south], "--", color="tab:red", lw=1,
            label="bbox de téléchargement")
    ax.set_xlim(west - PAD_DEG, east + PAD_DEG)
    ax.set_ylim(south - PAD_DEG, north + PAD_DEG)
    ax.set_xlabel("longitude (°)")
    ax.set_ylabel("latitude (°)")
    ax.legend(loc="lower left")


def plot_national(acc: dict, rings: list[np.ndarray]) -> None:
    west, south, east, north = FRANCE_BBOX
    extent, asp = (west, east, south, north), aspect(FRANCE_BBOX)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.log10(np.where(acc["h_all"] > 0, acc["h_all"], np.nan)).T, origin="lower",
                   extent=extent, aspect=asp, cmap="magma")
    draw_borders(ax, rings, "white")
    ax.set_facecolor("0.3")
    fig.colorbar(im, ax=ax, shrink=0.7, label=f"log10(tirs valides par cellule de {CELL_DEG}°)")
    ax.set_title(f"Tirs GEDI L2A v003 valides, mai–sept. 2019–2026 ({acc['totals']['valides']:,} tirs)")
    fig.savefig(FIGS / "01_tirs_frontieres.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    h_kept = acc["h_kept"]
    mean = np.where(h_kept >= MIN_SHOTS_PER_CELL, acc["h_sum"] / np.maximum(h_kept, 1), np.nan)
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [2.2, 1]})
    im = ax.imshow(mean.T, origin="lower", extent=extent, aspect=asp, cmap="viridis", vmin=0, vmax=30)
    draw_borders(ax, rings, "black")
    fig.colorbar(im, ax=ax, shrink=0.7, label="rh98 moyen (m)")
    ax.set_title(f"rh98 moyen par cellule de {CELL_DEG}° (sensibilité ≥ {SENSITIVITY_MIN}, rh98 dans {RH98_RANGE} m,"
                 f" ≥ {MIN_SHOTS_PER_CELL} tirs)", fontsize=10)
    axh.stairs(acc["rh_hist"], RH_BINS)
    axh.set_yscale("log")
    for x in RH98_RANGE:
        axh.axvline(x, color="tab:red", ls="--", lw=1)
    axh.set_xlabel("rh98 (m)")
    axh.set_ylabel("tirs valides (échelle log)")
    axh.set_title("Distribution de rh98, avant filtres sensibilité et plage")
    fig.savefig(FIGS / "02_rh98_moyen.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_zoom(name: str, bbox: tuple[float, float, float, float], pts: np.ndarray) -> None:
    west, south, east, north = bbox
    size = (ZOOM_PX, round(ZOOM_PX * (north - south) / ((east - west) * math.cos(math.radians((south + north) / 2)))))
    images = {key: fetch_wms(key, bbox, size, REF / f"{name}_{key}.{WMS_LAYERS[key][2]}") for key in WMS_LAYERS}
    rh98 = pts[:, 2]
    if rh98.size:
        log.info("zoom %s : %d tirs conservés, rh98 médiane %.1f m, p90 %.1f m, > %d m : %d", name, rh98.size,
                 np.median(rh98), np.percentile(rh98, 90), RH98_SUSPECT_M, int((rh98 > RH98_SUSPECT_M).sum()))
    summary = log_mnh_comparison(name, pts, mnh_under_shots(images["mnh"], bbox, pts))
    heights = {"cmap": "viridis", "vmin": 0, "vmax": HEIGHT_VMAX}
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharex=True, sharey=True)
    for col, key in enumerate(WMS_LAYERS):
        for row in range(2):
            ax = axes[row, col]
            ax.imshow(images[key], extent=(west, east, south, north), aspect=aspect(bbox),
                      **(heights if key == "mnh" else {}))
            if row == 1:
                ax.scatter(pts[:, 0], pts[:, 1], c=rh98, s=8, edgecolors="k", linewidths=0.25, **heights)
            ax.set_title(f"{name} — {'orthophoto' if key == 'ortho' else 'MNH LiDAR HD'}"
                         f"{' + tirs GEDI' if row == 1 else ''}", fontsize=10)
            ax.set_xlabel("longitude (°)")
            ax.set_ylabel("latitude (°)")
    fig.suptitle(f"{name} : {rh98.size} tirs GEDI conservés ; {summary}", fontsize=11)
    fig.colorbar(axes[1, 0].collections[0], ax=axes, shrink=0.5, label="hauteur (m) : rh98 GEDI et MNH")
    fig.savefig(FIGS / f"03_zoom_{name}.jpg", dpi=110, bbox_inches="tight", pil_kwargs={"quality": 80})
    plt.close(fig)


def selftest() -> None:
    cols = {"lon": np.array([1.0, 1.0, np.nan, 1.0, 20.0, 1.0]), "lat": np.full(6, 45.0),
            "rh98": np.array([20, 70, 5, -9999, 10, -2], np.float32),
            "sensitivity": np.array([0.97, 0.97, 0.97, 0.97, 0.97, 0.5], np.float32),
            "beam": np.array([0, 1, 2, 3, 4, 5], np.uint8), "delta_time": np.zeros(6)}
    stats = shot_stats(cols)
    assert stats == {"total": 6, "nan": 1, "fill_9999": 1, "hors_bbox": 1, "faisceau_inattendu": 1,
                     "valides": 3, "sup60_avant_sens": 1, "sens_ok": 2, "neg_apres_sens": 0,
                     "sup60_apres_sens": 1, "conserves": 1}, stats
    assert month_of(np.array([0.0, 86400.0 * 31])) == {"2018-01", "2018-02"}
    assert [e.size for e in grid_edges()] == [741, 491]
    mnh = np.arange(16, dtype=float).reshape(4, 4)  # ligne 0 = nord
    shots = np.array([[0.5, 3.5, 0], [3.5, 0.5, 0], [2.5, 2.5, 0]])  # coin NO, coin SE, centre-nord-est
    assert mnh_under_shots(mnh, (0, 0, 4, 4), shots).tolist() == [5, 15, 11]
    log.info("selftest OK")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if "--selftest" in sys.argv:
        selftest()
        return
    selftest()
    paths = sorted(p for p in DATA.glob("gedi_fr_*.parquet") if "_test" not in p.stem)
    log.info("%d fichiers mensuels", len(paths))
    FIGS.mkdir(exist_ok=True)
    acc = accumulate(paths)
    log_accounting(acc["totals"])
    plot_national(acc, border_rings((FRANCE_BBOX[0] - PAD_DEG, FRANCE_BBOX[1] - PAD_DEG,
                                     FRANCE_BBOX[2] + PAD_DEG, FRANCE_BBOX[3] + PAD_DEG)))
    for name, bbox in ZOOMS.items():
        plot_zoom(name, bbox, acc["zooms"][name])
    log.info("figures dans %s", FIGS)


if __name__ == "__main__":
    main()
