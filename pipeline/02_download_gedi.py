"""Étape 2 : télécharge GEDI L2A v003 découpé sur la France (Harmony) → un Parquet compact par mois.

Job Slurm, depuis la racine du dépôt : sbatch slurm/download.sbatch [--month YYYY-MM] [--max-results N]
Reprise automatique : un mois dont le Parquet existe est sauté. Chaque fichier Harmony va dans le /tmp
local du nœud, est extrait, puis effacé. Avant chaque mois, la place libre est relue (quota GPFS soft si
mmlsquota existe, comme sur ROMEO, sinon espace disque) : arrêt propre à QUOTA_MARGIN_MB de la limite.

Identifiants Earthdata : jeton dans ~/.edl_token (chmod 600) ou ~/.netrc, lus par harmony-py. Jamais ici.
Données dans $GEDI_DATA_DIR (défaut : data/ à la racine du dépôt).
Test hors réseau : python pipeline/02_download_gedi.py --selftest
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLLECTION_ID = "C3974616071-LPCLOUD"  # GEDI02_A v003, trouvé à l'étape 1
FRANCE_BBOX = (-5.2, 41.3, 9.6, 51.1)  # lon_min, lat_min, lon_max, lat_max (EPSG:4326)
YEARS = range(2019, 2027)
LEAF_ON_MONTHS = range(5, 10)  # mai–septembre
BEAMS = ("BEAM0000", "BEAM0001", "BEAM0010", "BEAM0011", "BEAM0101", "BEAM0110", "BEAM1000", "BEAM1011")
QUALITY_FIELD = "l2a_quality_flag_rel3"  # v003 : remplace quality_flag de la v002 (cf. catalogue CMR)
H5_FIELDS = ("shot_number", "lat_lowestmode", "lon_lowestmode", "delta_time",
             QUALITY_FIELD, "degrade_flag", "sensitivity", "rh")
RH_PERCENTILES = 101
COLUMNS = {"shot_number": np.uint64, "lon": np.float64, "lat": np.float64, "delta_time": np.float64,
           "beam": np.uint8, "sensitivity": np.float32, "rh50": np.float32, "rh98": np.float32}
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get("GEDI_DATA_DIR", ROOT / "data"))  # même règle que 03_visual_check.DATA
QUOTA_MARGIN_MB = 1024
TOKEN_FILE = Path.home() / ".edl_token"
POLL_S = 30  # ponytail: polling poli, Harmony n'a pas besoin d'être interrogé toutes les 3 s
RH98_SUSPECT_M = 60

log = logging.getLogger("gedi")


def scratch_headroom_mb() -> float:
    """Place libre en Mo : quota soft GPFS du fileset scratch (ROMEO, la vraie limite), sinon espace disque."""
    if not shutil.which("mmlsquota"):
        probe = OUT_DIR if OUT_DIR.exists() else ROOT
        return shutil.disk_usage(probe).free / 2**20
    out = subprocess.run(["mmlsquota", "--block-size", "1M", "gpfs"],
                         capture_output=True, text=True, check=True).stdout
    fields = next(line.split() for line in out.splitlines() if line.split()[1:2] == ["scratch"])
    used, soft = (float(x.rstrip("KMGTP")) for x in fields[3:5])
    return soft - used


def read_token() -> str | None:
    """Jeton Earthdata (révocable, expire en 60 j) préféré au mot de passe sur une machine partagée."""
    if not TOKEN_FILE.exists():
        return None
    if TOKEN_FILE.stat().st_mode & 0o077:
        sys.exit(f"{TOKEN_FILE} est lisible par d'autres utilisateurs : chmod 600 {TOKEN_FILE}")
    return TOKEN_FILE.read_text().strip()


def empty_arrays() -> dict[str, np.ndarray]:
    return {name: np.array([], dtype=dtype) for name, dtype in COLUMNS.items()}


def extract_beam(group: h5py.Group, beam: str) -> tuple[dict[str, np.ndarray], tuple[int, int, int]]:
    missing = [v for v in H5_FIELDS if v not in group]
    if missing:
        sys.exit(f"{beam} : variables absentes {missing} (nom changé en v003 ?)")
    if group["rh"].shape[1] != RH_PERCENTILES:
        sys.exit(f"{beam} : rh a la forme {group['rh'].shape}, attendu (n, {RH_PERCENTILES})")
    lat, lon = group["lat_lowestmode"][:], group["lon_lowestmode"][:]
    ok_quality = (group[QUALITY_FIELD][:] == 1) & (group["degrade_flag"][:] == 0)
    west, south, east, north = FRANCE_BBOX
    keep = ok_quality & (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)  # NaN → exclu
    arrays = {
        "shot_number": group["shot_number"][:][keep], "lon": lon[keep], "lat": lat[keep],
        "delta_time": group["delta_time"][:][keep],
        "beam": np.full(int(keep.sum()), int(beam[4:], 2)),
        "sensitivity": group["sensitivity"][:][keep],
        "rh50": group["rh"][:, 50][keep], "rh98": group["rh"][:, 98][keep],
    }
    typed = {name: arrays[name].astype(dtype) for name, dtype in COLUMNS.items()}
    return typed, (lat.size, int(ok_quality.sum()), int(keep.sum()))


def extract_file(path: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Tirs de qualité (l2a_quality_flag_rel3=1, degrade_flag=0) dans la bbox France, tous faisceaux."""
    with h5py.File(path, "r") as f:
        results = [extract_beam(f[b], b) for b in BEAMS if b in f]
    parts = [arrays for arrays, _ in results]
    counts = np.array([c for _, c in results]).reshape(-1, 3).sum(axis=0)
    stats: dict[str, int] = dict(zip(("raw", "quality", "kept"), map(int, counts)))
    if not parts:
        return empty_arrays(), stats
    return {name: np.concatenate([p[name] for p in parts]) for name in COLUMNS}, stats


def month_window(year: int, month: int) -> tuple[dt.datetime, dt.datetime]:
    start = dt.datetime(year, month, 1, tzinfo=dt.timezone.utc)
    stop = dt.datetime(year + month // 12, month % 12 + 1, 1, tzinfo=dt.timezone.utc)
    return start, stop


def write_parquet(table: pa.Table, out: Path) -> None:
    partial = out.with_suffix(".partial")
    pq.write_table(table, partial, compression="zstd")
    partial.rename(out)  # atomique : une reprise ne voit jamais un fichier à moitié écrit


def log_plausibility(label: str, table: pa.Table) -> None:
    if table.num_rows == 0:
        log.warning("%s : 0 tir conservé", label)
        return
    lon, lat, rh98 = (table[c].to_numpy() for c in ("lon", "lat", "rh98"))
    log.info("%s : %d tirs | lon %.2f…%.2f lat %.2f…%.2f | rh98 médiane %.1f m, max %.1f, >%d m : %d",
             label, table.num_rows, lon.min(), lon.max(), lat.min(), lat.max(),
             np.median(rh98), rh98.max(), RH98_SUSPECT_M, int((rh98 > RH98_SUSPECT_M).sum()))


def download_month(client, job_id: str) -> tuple[pa.Table, dict[str, int]]:
    tables, totals = [], {"raw": 0, "quality": 0, "kept": 0}
    with tempfile.TemporaryDirectory() as tmp:  # /tmp local du nœud, pas GPFS
        for url in client.result_urls(job_id):
            path = Path(client.download(url, directory=tmp, overwrite=True).result())
            arrays, stats = extract_file(path)
            log.info("  %s %.0f Mo : %s", path.name, path.stat().st_size / 1e6, stats)
            path.unlink()
            tables = tables + [pa.table(arrays)]
            totals = {k: totals[k] + stats[k] for k in totals}
    table = pa.concat_tables(tables) if tables else pa.table(empty_arrays())
    return table, totals


def process_month(client, year: int, month: int, max_results: int | None, all_variables: bool) -> bool:
    from harmony import BBox, Collection, Request

    label = f"{year}-{month:02d}"
    out = OUT_DIR / f"gedi_fr_{label}{'_test' if max_results else ''}.parquet"
    if out.exists():
        log.info("%s déjà fait, sauté", out.name)
        return True
    start, stop = month_window(year, month)
    variables = ["all"] if all_variables else [f"/{b}/{v}" for b in BEAMS for v in H5_FIELDS]
    request = Request(collection=Collection(id=COLLECTION_ID), spatial=BBox(*FRANCE_BBOX),
                      temporal={"start": start, "stop": stop}, variables=variables, max_results=max_results)
    try:
        job_id = client.submit(request)
        log.info("%s : job Harmony %s", label, job_id)
        client.wait_for_processing(job_id)
        table, totals = download_month(client, job_id)
    except Exception as e:  # erreur réseau/Harmony : on journalise et on passe, la reprise refera ce mois
        if "no matching granules" in str(e).lower():
            log.info("%s : aucun granule (ex. 2023, GEDI en veille)", label)
            write_parquet(pa.table(empty_arrays()), out)
            return True
        log.error("%s : échec %s: %s", label, type(e).__name__, e)
        return False
    log.info("%s : comptage %s", label, totals)
    log_plausibility(label, table)
    write_parquet(table, out)
    return True


def selftest() -> None:
    beams = (("BEAM0000", [45, 45, 45, 60], [2, 2, 2, 2], [1, 0, 1, 1], [0, 0, 3, 0]),
             ("BEAM0101", [48], [1], [1], [0]))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fake.h5"
        with h5py.File(path, "w") as f:
            for beam, lat, lon, qf, df in beams:
                g, n = f.create_group(beam), len(lat)
                g["lat_lowestmode"], g["lon_lowestmode"] = np.array(lat, float), np.array(lon, float)
                g[QUALITY_FIELD], g["degrade_flag"] = np.array(qf, np.uint8), np.array(df, np.uint8)
                g["sensitivity"], g["delta_time"] = np.full(n, 0.97, np.float32), np.arange(n, dtype=float)
                g["shot_number"] = np.arange(n, dtype=np.uint64)
                g["rh"] = np.tile(np.arange(RH_PERCENTILES, dtype=np.float32), (n, 1))
        arrays, stats = extract_file(path)
    assert stats == {"raw": 5, "quality": 3, "kept": 2}, stats
    assert arrays["beam"].tolist() == [0, 5], arrays["beam"]
    assert arrays["rh98"].tolist() == [98.0, 98.0] and arrays["lat"].tolist() == [45.0, 48.0]
    assert month_window(2021, 12)[1] == dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc)
    log.info("selftest OK, marge quota scratch : %.0f Mo", scratch_headroom_mb())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--month", help="YYYY-MM : un seul mois")
    parser.add_argument("--max-results", type=int, help="granules max par mois (test, sortie *_test)")
    parser.add_argument("--all-variables", action="store_true", help="si le découpage par variables échoue")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return

    from harmony import Client

    months = ([tuple(int(x) for x in args.month.split("-"))] if args.month
              else [(y, m) for y in YEARS for m in LEAF_ON_MONTHS])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = Client(token=read_token(), check_interval=POLL_S)  # jeton si présent, sinon ~/.netrc
    failed = []
    for year, month in months:
        headroom = scratch_headroom_mb()
        if headroom < QUOTA_MARGIN_MB:
            log.error("arrêt : plus que %.0f Mo avant le quota soft scratch", headroom)
            sys.exit(2)
        if not process_month(client, year, month, args.max_results, args.all_variables):
            failed = failed + [f"{year}-{month:02d}"]
    if failed:
        log.error("mois en échec (relancer le job pour reprendre) : %s", failed)
        sys.exit(1)
    log.info("terminé : %d mois", len(months))


if __name__ == "__main__":
    main()
